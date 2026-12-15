"""Experimental CAD inspection and reviewed analytical STEP filter boxes."""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .._util.hashing import canonical_json_digest, file_sha256
from ..bodies import SubstanceRef
from ._assembly_manifest import _fields
from .stl import _check_shell, inspect_stl

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..materials.catalog import MaterialCatalog
    from .assembly import Assembly, RaySpan

type Record = dict[str, Any]


def inspect_step(
    path: Path | str, *, converter: Path | str, chord_mm: float, angle_rad: float
) -> Record:
    """Convert one trusted, self-contained STEP file with the optional XDE tool.

    Request absolute linear deflection in mm and angular deflection in radians.
    These are tessellator inputs, not certified error bounds.
    """
    if not (_positive(chord_mm) and _positive(angle_rad) and angle_rad < math.pi):
        raise ValueError("expected positive finite chord_mm and 0 < angle_rad < pi")
    source = Path(path)
    if source.suffix.lower() not in (".stp", ".step"):
        raise ValueError("expected .step or .stp")
    digest = file_sha256(source)
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "inspection.json"
        try:
            result = subprocess.run(
                [converter, source, str(chord_mm), str(angle_rad), output],
                capture_output=True,
                text=True,
            )
            if result.returncode:
                raise ValueError(f"STEP conversion failed: {result.stderr.strip()}")
            data = json.loads(output.read_text(encoding="utf8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"STEP conversion failed: {error}") from error
        if not isinstance(data, dict):
            raise ValueError("STEP conversion failed: expected a JSON object")
    if file_sha256(source) != digest:
        raise ValueError("STEP source changed during conversion")
    data.update(
        schema="pyrite.cad.v1",
        format="step",
        source_sha256=digest,
        chord_mm=chord_mm,
        angle_rad=angle_rad,
    )
    _validate(data)
    return data


def inspect_stl_part(path: Path | str, *, mm_per_unit: float) -> Record:
    """Wrap a single closed STL in the same portable lab-mm inspection schema."""
    mesh = inspect_stl(path, mm_per_unit=mm_per_unit)
    return dict(
        schema="pyrite.cad.v1",
        format="stl",
        source_sha256=mesh.source_sha256,
        mm_per_unit=mesh.mm_per_unit,
        definitions={"part": mesh.vertices_mm[mesh.faces].tolist()},
        nodes={
            "/1": dict(
                definition="part",
                label=Path(path).stem,
                definition_label="",
                assembly=False,
                lab_mm=np.eye(3, 4).tolist(),
            )
        },
    )


def _positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < value < math.inf


def _validate(data: Record) -> None:
    common = {"schema", "format", "source_sha256", "nodes", "definitions"}
    _fields(
        data,
        common,
        ("source_unit", "occt", "chord_mm", "angle_rad", "mm_per_unit", "box_bounds_mm"),
    )
    if not isinstance(data["nodes"], dict) or not isinstance(data["definitions"], dict):
        raise ValueError("expected CAD occurrence and definition mappings")
    digest = data.get("source_sha256")
    if (
        data.get("schema") != "pyrite.cad.v1"
        or not isinstance(digest, str)
        or not re.fullmatch("[a-f0-9]{64}", digest)
    ):
        raise ValueError("invalid CAD schema or source hash")
    if data.get("format") == "step":
        if not data.get("source_unit") or not data.get("occt"):
            raise ValueError("missing STEP source units or converter version")
        if not (
            _positive(data.get("chord_mm"))
            and _positive(data.get("angle_rad"))
            and data["angle_rad"] < math.pi
        ):
            raise ValueError("invalid STEP tolerances")
    elif data.get("format") != "stl" or not _positive(data.get("mm_per_unit")):
        raise ValueError("expected STEP or explicit-scale STL")
    for key, triangles in data["definitions"].items():
        points = np.asarray(triangles, dtype=float)
        if (
            points.ndim != 3
            or points.shape[1:] != (3, 3)
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError(f"{key}: invalid triangles")
        vertices, indices = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
        try:
            _check_shell(vertices, indices.reshape(-1, 3))
        except ValueError as error:
            raise ValueError(f"CAD definition {key}: {error}") from error
    _validate_nodes(data)
    _validate_boxes(data)


def _validate_nodes(data: Record) -> None:
    used = set()
    nodes = data["nodes"]
    for path, node in nodes.items():
        parent = path.rpartition("/")[0]
        if not re.fullmatch(r"(/[1-9][0-9]*)+", path) or (
            parent and not nodes.get(parent, {}).get("assembly")
        ):
            raise ValueError(f"{path}: invalid occurrence hierarchy")
        _fields(node, {"definition", "label", "definition_label", "assembly", "lab_mm"})
        if not isinstance(node["assembly"], bool) or not all(
            isinstance(node[k], str) for k in ("label", "definition_label", "definition")
        ):
            raise ValueError(f"{path}: invalid occurrence metadata")
        pose = np.asarray(node["lab_mm"], dtype=float)
        if pose.shape != (3, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{path}: invalid placement")
        axes = pose[:, :3]
        if not np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1e-12) or np.linalg.det(axes) < 0:
            raise ValueError(f"{path}: expected a rigid right-handed placement")
        if not node["assembly"]:
            used.add(node["definition"])
    if not used or used != set(data["definitions"]):
        raise ValueError("missing or unused CAD definitions")


def _leaves(data: Record) -> Record:
    return {key: node for key, node in data["nodes"].items() if not node["assembly"]}


def binding_template(data: Record) -> Record:
    """Return explicit unassigned occurrence slots scoped to this conversion."""
    _validate(data)
    return dict(
        schema="pyrite.cad-bindings.v1",
        geometry_sha256=canonical_json_digest(data),
        assignments=dict.fromkeys(_leaves(data)),
    )


def inspection_report(data: Record) -> Record:
    """Describe lab bounds, source label collisions and local shell volumes."""
    _validate(data)
    leaves = _leaves(data)
    labels = Counter(node["label"] for node in leaves.values())
    report = {}
    for path, node in leaves.items():
        tri = np.asarray(data["definitions"][node["definition"]], dtype=float)
        pose = np.asarray(node["lab_mm"])
        points = tri.reshape(-1, 3) @ pose[:, :3].T + pose[:, 3]
        a, b, c = (tri - tri[0, 0]).transpose(1, 0, 2)
        volume = math.fsum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6
        report[path] = dict(
            label=node["label"],
            definition=node["definition"],
            bounds_mm=[points.min(0).tolist(), points.max(0).tolist()],
            volume_mm3=volume,
            triangles=len(tri),
        )
    return dict(
        occurrences=report, duplicate_labels=sorted(k for k, v in labels.items() if k and v > 1)
    )


def changed_occurrences(before: Record, after: Record) -> list[str]:
    """List new, removed, moved, renamed or retessellated leaf paths."""

    def signatures(data):
        _validate(data)
        hashes = {
            key: canonical_json_digest([tri, data.get("box_bounds_mm", {}).get(key)])
            for key, tri in data["definitions"].items()
        }
        return {path: (node, hashes[node["definition"]]) for path, node in _leaves(data).items()}

    old, new = signatures(before), signatures(after)
    return sorted(key for key in old.keys() | new.keys() if old.get(key) != new.get(key))


def freeze_inspection(data: Record, bindings: Record, *, catalog: MaterialCatalog) -> Record:
    """Validate reviewed assignments and return a portable inspection snapshot."""
    template = binding_template(data)
    _fields(bindings, set(template))
    if (
        bindings["schema"] != template["schema"]
        or bindings["geometry_sha256"] != template["geometry_sha256"]
    ):
        raise ValueError("stale CAD bindings: review source, geometry and tolerances")
    rows = bindings["assignments"]
    if not isinstance(rows, dict) or set(rows) != set(template["assignments"]):
        raise ValueError("missing or unmatched occurrence paths")
    paths = set()
    for key, row in rows.items():
        if not isinstance(row, dict):
            raise ValueError(f"{key}: unassigned occurrence")
        if "exclude" in row:
            _fields(row, {"exclude"})
            if not isinstance(row["exclude"], str) or not row["exclude"].strip():
                raise ValueError(f"{key}: exclusion requires a reason")
            continue
        _fields(row, {"path", "role", "substance"})
        path = row["path"]
        if (
            not isinstance(path, str)
            or not re.fullmatch(r"(/[A-Za-z0-9_][A-Za-z0-9_.-]*)+", path)
            or path in paths
        ):
            raise ValueError(f"{key}: invalid or duplicate user path {path}")
        paths.add(path)
        if row["role"] not in ("filter", "transport"):
            raise ValueError(f"{key}: expected filter or transport role")
        _fields(row["substance"], {"kind", "key"})
        SubstanceRef(**row["substance"]).composition(catalog=catalog)
    return dict(
        schema="pyrite.cad-inspection.v1", geometry=deepcopy(data), bindings=deepcopy(bindings)
    )


def trace_inspection(
    snapshot: Record,
    origin_mm: Sequence[float],
    direction: Sequence[float],
    *,
    catalog: MaterialCatalog,
    reference: Assembly | None = None,
) -> tuple[RaySpan, ...]:
    """Probe a reviewed CAD snapshot with one unit lab ray (experimental).

    Return forward spans in mm through the last exit. An empty paths tuple
    denotes vacuum. Excluded occurrences are ignored. The optional analytic
    assembly shares the lab frame and must have distinct paths. Refuse
    ambiguous mesh contacts, overlaps and lost gaps. For small inspections
    only, without any transport admission. Validation: general-mesh-navigation
    """
    from ._mesh_navigation import trace

    if snapshot.get("schema") != "pyrite.cad-inspection.v1":
        raise ValueError("expected a CAD inspection snapshot")
    checked = freeze_inspection(snapshot["geometry"], snapshot["bindings"], catalog=catalog)
    return trace(checked, origin_mm, direction, reference)


def step_filter_assembly(snapshot: Record, *, catalog: MaterialCatalog) -> Assembly:
    """Lower reviewed STEP filter boxes to a lab-frame assembly in mm.

    ADR-0025 rigid placements. Use only exact local rectangular definitions
    recognized by the trusted XDE converter. Identity placement preserves
    the local centre. Refuse unreviewed or unsupported occurrences.
    Validation: step-box-lowering
    """
    from .._planar_geometry import PlanarPose
    from .assembly import Assembly, Box, Placement

    if snapshot.get("schema") != "pyrite.cad-inspection.v1":
        raise ValueError("expected a CAD inspection snapshot")
    checked = freeze_inspection(snapshot["geometry"], snapshot["bindings"], catalog=catalog)
    data = checked["geometry"]
    if data["format"] != "step":
        raise ValueError("requires STEP with analytic box records")
    tree: Record = {}
    for source, node in sorted(_leaves(data).items()):
        row = checked["bindings"]["assignments"][source]
        if "exclude" in row:
            continue
        bounds = data.get("box_bounds_mm", {}).get(node["definition"])
        if row["role"] != "filter" or bounds is None:
            raise ValueError(f"{source}: requires analytic STEP box with filter role")
        lower, upper = np.asarray(bounds, dtype=float)
        transform = np.asarray(node["lab_mm"])
        axes = transform[:, :3]
        size = upper - lower
        center = axes @ (lower + size / 2) + transform[:, 3]
        pose = PlanarPose(tuple(center), tuple(axes[:, 2]), tuple(axes[:, 0]))
        *groups, key = row["path"][1:].split("/")
        parent = tree
        for group in groups:
            parent = parent.setdefault(group, {})
            if not isinstance(parent, dict):
                raise ValueError("a filter path cannot also name a group")
        if key in parent:
            raise ValueError("a filter path cannot also name a group")
        parent[key] = Placement(
            key, Box(tuple(size)), pose, SubstanceRef(**row["substance"]), "filter"
        )

    def assemble(items):
        return Assembly(
            tuple(
                Placement(key, assemble(item)) if isinstance(item, dict) else item
                for key, item in items.items()
            )
        )

    return assemble(tree)


def _validate_boxes(data):
    """Cross-check converter records against the display mesh, never infer from it."""
    if "box_bounds_mm" not in data:
        return
    boxes = data["box_bounds_mm"]
    if (
        data["format"] != "step"
        or not isinstance(boxes, dict)
        or boxes.keys() - data["definitions"].keys()
    ):
        raise ValueError("invalid STEP box definitions")
    for key, bounds in boxes.items():
        pair = np.asarray(bounds, dtype=float)
        if pair.shape != (2, 3) or not np.isfinite(pair).all() or not np.all(pair[0] < pair[1]):
            raise ValueError(f"{key}: invalid box bounds")
        points = np.asarray(data["definitions"][key])
        corners = np.unique(points.reshape(-1, 3), axis=0)
        if (
            len(corners) != 8
            or not np.all((corners == pair[0]) | (corners == pair[1]))
            or not np.all(np.any(np.ptp(points, axis=1) == 0, axis=1))
        ):
            raise ValueError(f"{key}: display geometry conflicts with analytic box")
