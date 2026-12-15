"""Geometry-only inspection of a single triangular STL shell."""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np

from .._util.arrays import readonly_array
from .._util.hashing import canonical_json_digest


@dataclass(frozen=True, slots=True, eq=False)
class STLMesh:
    """Experimental STL snapshot with read-only arrays and no material assignment.

    ``vertices_mm`` contains xyz rows in file coordinates scaled to mm.
    ``faces`` contains triplets of zero-based vertex indices in file order.
    ``bounds_mm`` contains the minimum then maximum xyz rows.
    """

    vertices_mm: np.ndarray
    faces: np.ndarray
    bounds_mm: np.ndarray
    source_sha256: str
    mm_per_unit: float

    def digest(self) -> str:
        """Fingerprint the exact source bytes and explicit scale, independent of path."""
        return canonical_json_digest(
            {
                "schema": "pyrite.stl.v1",
                "source_sha256": self.source_sha256,
                "mm_per_unit": self.mm_per_unit,
            }
        )


def _ascii(raw: bytes) -> np.ndarray:
    """Read one ASCII solid. Facet normals are advisory, including zero normals."""
    lines = (line.lower().split() for line in raw.splitlines() if line.strip())
    if next(lines, [])[:1] != [b"solid"]:
        raise ValueError("invalid STL header")
    facets = []
    for line in lines:
        if line[0] == b"endsolid":
            if not facets or next(lines, None) is not None:
                raise ValueError("expected one nonempty ASCII STL solid")
            return np.asarray(facets)
        if (
            len(line) != 5
            or line[:2] != [b"facet", b"normal"]
            or next(lines, None) != [b"outer", b"loop"]
        ):
            raise ValueError("expected STL facet normal and outer loop")
        numbers = line[2:]
        for _ in range(3):
            row = next(lines, [])
            if len(row) != 4 or row[0] != b"vertex":
                raise ValueError("expected STL vertex and xyz coordinates")
            numbers.extend(row[1:])
        if next(lines, None) != [b"endloop"] or next(lines, None) != [b"endfacet"]:
            raise ValueError("expected STL endloop and endfacet")
        try:
            facets.append([float(value) for value in numbers])
        except ValueError as exc:
            raise ValueError("invalid STL number") from exc
    raise ValueError("missing STL endsolid")


def _read_triangles(raw: bytes) -> np.ndarray:
    # The binary header is arbitrary. Recognize the full 50-byte record
    # layout before trying ASCII (Library of Congress FDD 000505).
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) == 84 + count * 50:
        if not count:
            raise ValueError("empty binary STL")
        dtype = np.dtype([("facet", "<f4", (12,)), ("attribute", "<u2")])
        facets = np.frombuffer(raw, dtype=dtype, offset=84)["facet"].astype(float)
    elif b"\x00" in raw:
        raise ValueError(
            f"invalid binary STL length: expected {84 + count * 50} bytes, got {len(raw)}"
        )
    else:
        facets = _ascii(raw)
    if not np.isfinite(facets).all():
        raise ValueError("STL normals and vertices must be finite")
    return facets[:, 3:].reshape(-1, 3, 3)


def _check_topology(faces: np.ndarray, count: int) -> None:
    """Require one directed cycle of incident neighbors around every vertex."""
    links: list[dict[int, int]] = [{} for _ in range(count)]
    for face in faces:
        a, b, c = face.tolist()
        for center, start, end in ((a, b, c), (b, c, a), (c, a, b)):
            if start in links[center]:
                raise ValueError(
                    f"nonmanifold STL edge or inconsistent winding at edge {center}, {start}"
                )
            links[center][start] = end
    for index, link in enumerate(links):
        # Each neighbor must occur once on either side of the incident faces.
        if set(link) != set(link.values()):
            raise ValueError(f"STL shell is not closed at vertex {index}")
        neighbor = next(iter(link))
        visited = set()
        while neighbor not in visited:
            visited.add(neighbor)
            neighbor = link[neighbor]
        if len(visited) != len(link):
            raise ValueError(f"nonmanifold STL vertex {index} joins multiple fans")

    reached = {0}
    pending = [0]
    while pending:
        for other in links[pending.pop()]:
            if other not in reached:
                reached.add(other)
                pending.append(other)
    if len(reached) != count:
        raise ValueError("expected a single connected STL shell")


def _check_shell(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Check face area and the sign of oriented enclosed volume after recentering."""
    points = vertices[faces]
    a, b, c = points.transpose(1, 0, 2)
    with np.errstate(over="ignore", invalid="ignore"):
        normals = np.cross(b - a, c - a)
        signs = np.einsum("ij,ij->i", a - vertices[0], normals)
    if not np.isfinite(signs).all() or np.any(~np.any(normals, axis=1)):
        raise ValueError("STL contains a degenerate or unrepresentable triangle")
    _check_topology(faces, len(vertices))
    if math.fsum(signs) <= 0:
        raise ValueError("expected positive volume and outward STL winding")


def inspect_stl(path: str | os.PathLike[str], *, mm_per_unit: float) -> STLMesh:
    """Inspect one binary or ASCII STL shell at an explicit positive scale.

    Pass millimeters per file unit, e.g. 25.4 for inches. Merge exactly equal
    vertices only. Check nonzero triangles, closed manifold vertices and
    edges, connectedness, consistent winding and positive signed volume.
    Vertex order determines orientation. No resampling or repair is applied.

    This in-memory preview does not check self-intersections, resolve materials
    or admit the shell to transport.
    """
    if isinstance(mm_per_unit, bool) or not isinstance(mm_per_unit, Real):
        raise TypeError("mm_per_unit must be a real scalar")
    scale = float(mm_per_unit)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("mm_per_unit must be finite and positive")
    raw = Path(path).read_bytes()
    points = _read_triangles(raw).reshape(-1, 3)
    vertices, inverse = np.unique(points, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int64, copy=False)
    with np.errstate(over="ignore", invalid="ignore"):
        vertices = vertices * scale
    if not np.isfinite(vertices).all():
        raise ValueError("scaled STL coordinates must be finite")
    _check_shell(vertices, faces)
    bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0)))
    return STLMesh(
        readonly_array(vertices),
        readonly_array(faces),
        readonly_array(bounds),
        hashlib.sha256(raw).hexdigest(),
        scale,
    )
