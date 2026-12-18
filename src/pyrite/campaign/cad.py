"""Experimental CAD inspection and reviewed STEP and STL filter lowering."""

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
from ._polyhedral_stl import _ContactBudget, _plane, _PlaneBudget, _reduced, polyhedral_solid
from .stl import _check_shell, inspect_stl

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..materials.catalog import MaterialCatalog
    from .assembly import Assembly, RaySpan

type Record = dict[str, Any]


def inspect_step(
    path: Path | str,
    *,
    converter: Path | str,
    chord_mm: float,
    angle_rad: float,
    timeout_s: float | None = None,
) -> Record:
    """Convert one trusted, self-contained STEP file with the optional XDE tool.

    Request absolute linear deflection in mm and angular deflection in radians.
    These are tessellator inputs, not certified error bounds.
    Set timeout_s to a positive finite number of seconds to limit conversion.
    The default (None) waits indefinitely. On timeout the converter is killed,
    temporary output is removed and ValueError is raised.
    """
    if not (_positive(chord_mm) and _positive(angle_rad) and angle_rad < math.pi):
        raise ValueError("expected positive finite chord_mm and 0 < angle_rad < pi")
    if timeout_s is not None and not _positive(timeout_s):
        raise ValueError("expected positive finite timeout_s or None")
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
                timeout=timeout_s,
                text=True,
            )
            if result.returncode:
                raise ValueError(f"STEP conversion failed: {result.stderr.strip()}")
            data = json.loads(output.read_text(encoding="utf8"))
        except (
            subprocess.TimeoutExpired,
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as error:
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
    from .assembly import Box

    def lower(data, source, node, row):
        bounds = data.get("box_bounds_mm", {}).get(node["definition"])
        if row["role"] != "filter" or bounds is None:
            raise ValueError(f"{source}: requires analytic STEP box with filter role")
        lower, upper = np.asarray(bounds, dtype=float)
        transform = np.asarray(node["lab_mm"])
        axes = transform[:, :3]
        size = upper - lower
        center = axes @ (lower + size / 2) + transform[:, 3]
        pose = PlanarPose(tuple(center), tuple(axes[:, 2]), tuple(axes[:, 0]))
        return Box(tuple(size)), pose

    return _filter_assembly(snapshot, catalog, "step", lower)


def stl_filter_assembly(
    snapshot: Record, *, catalog: MaterialCatalog, as_boxes: bool = False
) -> Assembly:
    """Compile reviewed STL filters for CPU photon flights.

    Apply the reviewed rigid lab placement in mm. Each convex shell
    may use up to 64 distinct oriented supporting planes.
    Coefficients must be exactly representable. Coplanar rays
    are excluded. Rectangular tiles allow up to one million grid points
    and ten occupied half-open blocks. Above 64 triangles the compiler
    removes subdivision planes, merges cells and can factor repeated
    material or void sections within 64 plane uses. Other concave shells allow
    up to 4096 triangles, 4096 overlapping pairs of closed triangle bounds,
    64 distinct oriented planes and 64 plane uses after sharing prefixes.
    At equality a cell owns a plane if the first nonzero component of
    its outward local normal is negative.
    If the plane representation or its work budget is exceeded, the
    assembly retains the original local triangles and checks all candidate
    contacts. Exact triangle flights reject ambiguous contacts and scan
    the entire shell per ray. Keep the source
    snapshot separately for CAD provenance.

    Set as_boxes=True to require local axis-aligned cuboids and store
    ordinary Box placements for charged feedback. This preserves the
    analytic box boundary convention and identity.
    Validation: assembly-photon-flights, general-csg-navigation
    """

    def lower(data, source, node, row):
        if row["role"] != "filter":
            raise ValueError(f"{source}: requires STL filter role")
        triangles = data["definitions"][node["definition"]]
        if as_boxes:
            return _stl_box(triangles, node["lab_mm"])
        try:
            return _stl_solid(triangles, node["lab_mm"])
        except (_ContactBudget, _PlaneBudget):
            from .assembly import TriangleShell

            return TriangleShell(triangles), _stl_pose(node["lab_mm"], np.zeros(3))

    return _filter_assembly(snapshot, catalog, "stl", lower)


def _separated(first, second, normal):
    """A separating edge permits boundary contact but no shared interior.

    Both triangles wind with the same outward normal. Its cross product
    with a directed edge points inward. Validation: general-csg-navigation, assembly-photon-flights
    """
    from . import _mesh_navigation as mesh

    for a, b in zip(first, first[1:] + first[:1], strict=True):
        inward = mesh._cross(normal, mesh._sub(b, a))
        if all(mesh._dot(inward, mesh._sub(p, a)) <= 0 for p in second):
            return True
    return False


class _NonConvex(ValueError):
    """A vertex lies outside an oriented facet."""


def _supporting_planes(triangles, origin, *, max_planes=None):
    """Group exact local planes, retaining only convex triangulations.

    Every vertex must lie on or behind every outward plane. Disjoint
    interiors on a shared support exclude multiple coverage.
    Validation: assembly-photon-flights, general-csg-navigation
    """
    from . import _mesh_navigation as mesh

    faces = [tuple(map(mesh._vector, tri)) for tri in triangles]
    vertices = {v for face in faces for v in face}
    groups = {}
    for face in faces:
        a, b, c = face
        normal = mesh._cross(mesh._sub(b, a), mesh._sub(c, a))
        if not any(normal):
            raise _NonConvex("STL requires nondegenerate supporting faces")
        reduced = _reduced(normal, origin, a)
        # Equal primitive integer tuples differ only by positive scaling
        # before reduction. Every vertex sign is shared within the group.
        if reduced not in groups:
            if max_planes is not None and len(groups) >= max_planes:
                raise _PlaneBudget(f"STL filter exceeds {max_planes} distinct supporting planes")
            signs = [mesh._dot(normal, mesh._sub(v, a)) for v in vertices]
            if max(signs) > 0 or min(signs) == 0:
                raise _NonConvex("STL requires a convex shell with supporting faces")
            groups[reduced] = []
        group = groups[reduced]
        for other in group:
            if not (_separated(face, other, normal) or _separated(other, face, normal)):
                raise ValueError("STL filter has overlapping coplanar triangles")
        group.append(face)
    return groups


def _mesh_box(triangles, planes):
    """Six distinct axial supports of a closed convex shell define a box.

    Derive local limits before placement. Only reuse the charged core if
    both local faces reconstruct exactly from centre and half width.
    Validation: photon-charged-reentry, photon-charged-coupling, assembly-photon-flights
    """
    from . import _mesh_navigation as mesh

    if len(planes) != 6 or any(sum(n != 0 for n in plane[:3]) != 1 for plane in planes):
        return None
    points = np.asarray(triangles).reshape(-1, 3)
    low, high = mesh._vector(points.min(axis=0)), mesh._vector(points.max(axis=0))
    center = tuple((a + b) / 2 for a, b in zip(low, high, strict=True))
    half = tuple((b - a) / 2 for a, b in zip(low, high, strict=True))
    if any(float(x) != x for x in (*center, *half)):
        return None
    return np.asarray(center, dtype=float), np.asarray(half, dtype=float)


def _stl_box(triangles, lab_mm):
    """Lower only a verified cuboid. Validation: photon-charged-reentry"""
    from . import _mesh_navigation as mesh
    from .assembly import Box

    box = _mesh_box(triangles, _supporting_planes(triangles, mesh._vector((0, 0, 0))))
    if box is None:
        raise ValueError("STL filter requires an exactly representable local cuboid")
    center, half = box
    return Box(tuple(2 * half)), _stl_pose(lab_mm, center)


def _stl_solid(triangles, lab_mm):
    """Compile facet interiors or convex cells in a shared clip box.

    For x measured from the box centre c, retain n·x + n·(c-a) < 0.
    All convex combinations of vertices fit inside the clip bounds.
    Validation: assembly-photon-flights, general-csg-navigation
    """
    from . import _mesh_navigation as mesh
    from .assembly import CSG

    points = np.asarray(triangles, dtype=float).reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    center = low / 2 + high / 2
    size = tuple(2 * np.nextafter(np.maximum(center - low, high - center), np.inf))
    origin = mesh._vector(center)
    planes = []
    try:
        supports = _supporting_planes(triangles, origin, max_planes=64)
    except _NonConvex:
        from ._rectilinear_stl import rectilinear_solid

        try:
            solid = rectilinear_solid(triangles, origin, size)
        except ValueError:
            solid = polyhedral_solid(triangles, origin, size)
        return solid, _stl_pose(lab_mm, center)
    for plane in supports:
        planes.append(_plane(size, plane))
    solid = planes[0]
    for plane in planes[1:]:
        solid = CSG("intersection", solid, plane)
    return solid, _stl_pose(lab_mm, center)


def _stl_pose(lab_mm, center):
    from .._planar_geometry import PlanarPose

    transform = np.asarray(lab_mm, dtype=float)
    axes = transform[:, :3]
    lab_center = axes @ center + transform[:, 3]
    return PlanarPose(tuple(lab_center), tuple(axes[:, 2]), tuple(axes[:, 0]))


def _filter_assembly(snapshot, catalog, kind, lower):
    from .assembly import Assembly, Placement

    if snapshot.get("schema") != "pyrite.cad-inspection.v1":
        raise ValueError("expected a CAD inspection snapshot")
    checked = freeze_inspection(snapshot["geometry"], snapshot["bindings"], catalog=catalog)
    data = checked["geometry"]
    if data["format"] != kind:
        raise ValueError(f"requires {kind.upper()} geometry")
    tree: Record = {}
    for source, node in sorted(_leaves(data).items()):
        row = checked["bindings"]["assignments"][source]
        if "exclude" in row:
            continue
        solid, pose = lower(data, source, node, row)
        *groups, key = row["path"][1:].split("/")
        parent = tree
        for group in groups:
            parent = parent.setdefault(group, {})
            if not isinstance(parent, dict):
                raise ValueError("a filter path cannot also name a group")
        if key in parent:
            raise ValueError("a filter path cannot also name a group")
        parent[key] = Placement(key, solid, pose, SubstanceRef(**row["substance"]), "filter")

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
