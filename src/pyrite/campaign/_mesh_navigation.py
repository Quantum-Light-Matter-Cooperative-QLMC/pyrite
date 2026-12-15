"""Slow exact line predicates for small inspection meshes.

Validation: general-mesh-navigation
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from ._assembly_preview import _ray
from .assembly import RaySpan

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .assembly import Assembly
    from .cad import Record

type Vector = tuple[Fraction, Fraction, Fraction]


def _vector(row) -> Vector:
    return Fraction(float(row[0])), Fraction(float(row[1])), Fraction(float(row[2]))


def _sub(a: Vector, b: Vector) -> Vector:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _dot(a: Vector, b: Vector) -> Fraction:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vector, b: Vector) -> Vector:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _intersection(a: Vector, b: Vector, c: Vector, o: Vector, d: Vector):
    """Intersect the whole line using exact signed volumes.

    For n=(b-a)×(c-a), t=n·(a-o)/(n·d). The three edge determinants
    have a common weak sign precisely inside the closed triangle.
    A transverse hit on a diagonal has one zero edge determinant.
    A parallel line outside the plane misses. See the signed-volume
    derivation in beam-transport/general-mesh-navigation.md.
    Validation: general-mesh-navigation
    """
    n = _cross(_sub(b, a), _sub(c, a))
    det = _dot(n, d)
    u, v, w = _sub(a, o), _sub(b, o), _sub(c, o)
    if not det:
        if not _dot(n, u):
            # A coplanar line meets the triangle iff its vertices straddle it.
            sides = [_dot(n, _cross(d, q)) for q in (u, v, w)]
            if min(sides) <= 0 <= max(sides):
                raise ValueError("coplanar mesh contact: change probe direction")
        return None
    edges = (_dot(d, _cross(u, v)), _dot(d, _cross(v, w)), _dot(d, _cross(w, u)))
    if min(edges) < 0 < max(edges):
        return None
    return _dot(n, u) / det, det < 0


def _chords(triangles, pose, origin: Vector, direction: Vector):
    """Group exact face ties and require alternating outward crossings.

    On an oriented closed shell, n·d < 0 enters and n·d > 0 exits.
    Starting inside clips the first surviving pair at zero (ADR-0025).
    Validation: general-mesh-navigation
    """
    rows = [_vector(row) for row in pose]
    offset = _vector([row[3] for row in pose])
    vertices = {}

    def place(point):
        key = tuple(point)
        if key not in vertices:
            p = _vector(point)
            vertices[key] = tuple(_dot(row, p) + x for row, x in zip(rows, offset, strict=True))
        return vertices[key]

    hits = {}
    for triangle in triangles:
        a, b, c = map(place, triangle)
        hit = _intersection(a, b, c, origin, direction)
        if hit is None:
            continue
        distance, entering = hit
        if hits.setdefault(distance, entering) != entering:
            raise ValueError("ambiguous mesh edge or vertex: change probe direction")
    start = None
    for distance, entering in sorted(hits.items()):
        if entering != (start is None):
            raise ValueError("mesh crossings do not alternate: check winding and intersections")
        if entering:
            start = distance
        else:
            assert start is not None
            if distance > 0:
                yield max(Fraction(0), start), distance
            start = None
    if start is not None:
        raise ValueError("unpaired mesh entry")


def _distance(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("unresolved mesh distance") from exc


def _spans(intervals, origin: np.ndarray, unit: np.ndarray) -> tuple[RaySpan, ...]:
    """Refuse a lost chord or gap when rounding exact endpoints into mm.

    ADR-0025 requires positive lengths hi - lo and disjoint ownership.
    A touching pair has no intervening vacuum interval.
    Validation: general-mesh-navigation
    """
    result = []
    previous = Fraction(0)
    for start, end, path in sorted(intervals):
        if start < previous:
            raise ValueError(
                f"overlap between {result[-1].paths[0]} and {path} at {_distance(start)} mm"
            )
        for lo, hi, paths in ((previous, start, ()), (start, end, (path,))):
            if lo == hi:
                continue
            a, b = _distance(lo), _distance(hi)
            if not b > a:
                raise ValueError(f"unresolved distance at {path}: move the origin closer")
            points = origin + np.asarray([a, b])[:, None] * unit
            if not np.isfinite(points).all() or np.array_equal(*points):
                raise ValueError(f"unresolved lab points at {path}")
            result.append(
                RaySpan(a, b, tuple(points[0].tolist()), tuple(points[1].tolist()), paths)
            )
        previous = end
    return tuple(result)


def trace(
    snapshot: Record,
    origin_mm: Sequence[float],
    direction: Sequence[float],
    reference: Assembly | None,
) -> tuple[RaySpan, ...]:
    """Trace checked display triangles and analytic preview spans in lab mm.

    Merge ordered disjoint intervals per ADR-0025. An empty set of
    intersections returns no spans. This is a single unit-ray query.
    Validation: general-mesh-navigation
    """
    origin, unit = _ray(origin_mm, direction)
    o, d = _vector(origin), _vector(unit)
    data = snapshot["geometry"]
    intervals = []
    paths = set()
    for key, row in snapshot["bindings"]["assignments"].items():
        if "exclude" in row:
            continue
        path = row["path"]
        paths.add(path)
        node = data["nodes"][key]
        triangles = data["definitions"][node["definition"]]
        try:
            intervals.extend((a, b, path) for a, b in _chords(triangles, node["lab_mm"], o, d))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    if reference is not None:
        if shared := paths.intersection(reference.occurrences()):
            raise ValueError(f"duplicate mesh and analytic paths: {sorted(shared)}")
        for span in reference.trace(origin_mm, direction):
            if len(span.paths) > 1:
                raise ValueError(f"analytic overlap between {span.paths}")
            if span.paths:
                intervals.append((Fraction(span.entry_mm), Fraction(span.exit_mm), span.paths[0]))
    return _spans(intervals, origin, unit)
