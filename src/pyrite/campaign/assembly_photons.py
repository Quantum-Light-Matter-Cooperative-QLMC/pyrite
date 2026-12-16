"""Prepare bounded analytic and reviewed STL occurrences for CPU photon tracks."""

import json
from dataclasses import asdict
from functools import partial
from itertools import combinations
from typing import Any

import numpy as np
from numba import njit

from .._util.hashing import canonical_json_bytes, canonical_json_digest
from ..bodies import SubstanceRef
from ..materials.catalog import MaterialCatalog
from ..montecarlo.transport._boolean import _UNION
from ..montecarlo.transport._mesh_predicates import prepare_mesh, prepared_chords
from ..montecarlo.transport._photon_geometry import PhotonGeometry, _Facets, _Shell, _Volume
from ..montecarlo.transport.photon_navigation import (
    PhotonBox,
    PhotonCylinder,
    _cylinder_gap,
    _OrientedCylinder,
)
from . import _mesh_navigation as mesh
from ._assembly_csg import (
    _bounds,
    _single_cylinder,
    compile_solid,
    local_boxes,
    primitive_kind,
    rectangular_placement,
    separated_boxes,
)
from ._assembly_preview import _chords
from .assembly import CSG, Assembly, Box, Cylinder, ProfileSlab, TriangleShell
from .cad import _mesh_box, _NonConvex, _supporting_planes, freeze_inspection


def _volume(
    path, low, high, substance, catalog, visits, analytic=None, *, facets=None, mesh_box=None
):
    """Retain exact box faces separately from the conservative overlap envelope.

    Rigid placement in mm gives center × 1e7 and full lengths × 5e6 for
    half sizes in Å. Identity axes recover the unrotated box. Defer the
    stricter frame validation until charged feedback is requested.
    Validation: photon-charged-reentry
    """
    bounds_mm = (low, high)
    low, high = low * 1e7, high * 1e7
    if not np.all(high > low):
        raise ValueError(f"{path}: empty or unresolved bounds")
    center = low / 2 + high / 2
    half = np.maximum(center - low, high - center)
    box = PhotonBox(
        tuple(center.tolist()),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        tuple(half.tolist()),
        substance.composition(catalog=catalog),
    )
    body = expression = cylinder = None
    if analytic is not None and all(isinstance(leaf.item, Box) for leaf in analytic[1].leaves):
        part, program = analytic
        body = partial(_placed_box, part, box.composition)
        if len(program.leaves) > 1:
            expression = partial(_box_expression, program, box.composition)
    elif analytic is not None:
        rod = _single_cylinder(analytic[1])
        if rod is not None:
            cylinder = partial(_placed_cylinder, rod, box.composition)
    components = ()
    if analytic is not None:
        components = _disjoint_components(*analytic, box.composition)
    elif mesh_box is not None:
        components = (partial(PhotonBox, *mesh_box, box.composition),)
    else:
        components = (_ray_body(box, visits, path),)
    if (
        analytic is not None
        and not components
        and cylinder is None
        and body is None
        and (
            any(not isinstance(leaf.item, (Box, Cylinder)) for leaf in analytic[1].leaves)
            or any(op < 0 and op != _UNION for op in analytic[1].code)
        )
    ):
        components = (_ray_body(box, visits, path),)
    return bounds_mm, _Volume(
        path,
        box,
        visits,
        substance.key,
        body,
        expression,
        substance.key if substance.kind == "crystal" else None,
        facets,
        cylinder,
        components,
    )


def _ray_body(box, visits, path):
    from ..montecarlo.transport._cell_boundary import RayBody

    return partial(
        RayBody, box.center_ang, box.axes, box.half_extent_ang, box.composition, path, visits
    )


def _projection_gap(first, second):
    """Certify a strict gap using circular supports or enclosing boxes.

    Eberly, stationary support projection (1). Contact fails this test.
    Project the two supports in mm. Include frame error and cancellation
    at the full scene scale. Each rod uses its circular support.
    Validation: photon-charged-reentry, photon-scene-navigation
    """

    def frame(leaf):
        item, pose = leaf.item, leaf.pose
        size = (
            item.size_mm
            if isinstance(item, Box)
            else (2 * item.radius_mm, 2 * item.radius_mm, item.length_mm)
        )
        return (
            np.asarray(pose.center_mm),
            np.array((pose.x_axis, pose.y_axis, pose.normal)),
            np.asarray(size) / 2,
        )

    a, axes, half = frame(first)
    b, other, extent = frame(second)
    cylinders = isinstance(first.item, Cylinder), isinstance(second.item, Cylinder)
    if any(cylinders) and _cylinder_gap((a, axes, half), (b, other, extent), cylinders=cylinders):
        return True
    # Tiny cross products need no normalization. Dropping one may
    # refuse a gap but cannot falsely certify separation.
    cross = np.cross(axes[:, None, :], other).reshape(-1, 3)
    length = np.linalg.norm(cross, axis=1)
    keep = length > 64 * np.finfo(float).eps
    normals = np.vstack((axes, other, cross[keep] / length[keep, None]))
    distance = abs(normals @ (a - b))
    radii = abs(normals @ axes.T) @ half + abs(normals @ other.T) @ extent
    scale = sum(np.linalg.norm(v) for v in (a, b, half, extent))
    return bool(np.any(distance - radii > 1e-10 * scale))


def _disjoint_components(part, program, composition):
    """Prove separate convex visits for a Boolean solid in the assembly frame.

    A strictly positive resolved gap on any tested axis suffices per pair.
    Reject ambiguous separation here and defer to the single-body reducer.
    Never split touching material into artificial scattering visits.
    Validation: photon-charged-reentry, photon-charged-coupling
    """
    if len(program.leaves) == 1:
        return ()
    if all(op >= 0 or op == _UNION for op in program.code):
        components = _separated_components(program.leaves, composition)
        if components:
            return components
    grid = separated_boxes(program)
    components = _separated_components(grid, composition)
    if components:
        return components
    if len(grid) > 1 and (body := _cell_body(grid, composition)) is not None:
        return (partial(_return_body, body),)
    blocks = local_boxes(part, program)
    if len(blocks) == 1:
        return (partial(_placed_box, blocks[0], composition),)
    return _separated_components(blocks, composition)


def _return_body(body):
    return body


def _cell_body(grid, composition):
    """Represent shared exact cuts once in a front-centred local Å frame.

    ADR-0025. Refuse unresolved distinct faces before clipping. Touching
    blocks become a single material stage. Validation: photon-charged-reentry
    """
    from fractions import Fraction

    from ..montecarlo.transport._cell_grid import cell_body

    bounds = [
        [
            [
                Fraction(x) + sign * Fraction(w) / 2
                for x, w in zip(b.pose.center_mm, b.item.size_mm, strict=True)
            ]
            for sign in (-1, 1)
        ]
        for b in grid
    ]
    return cell_body(bounds, composition)


def _separated_components(leaves, composition):
    """Require strict pairwise clearance. Validation: photon-charged-reentry, photon-charged-coupling"""
    if len(leaves) < 2:
        return ()
    if not all(isinstance(leaf.item, (Box, Cylinder)) for leaf in leaves):
        return ()
    bounds = [_bounds(leaf.item, leaf.pose) for leaf in leaves]
    for i, j in combinations(range(len(leaves)), 2):
        (a, b), (c, d) = bounds[i], bounds[j]
        scale = np.maximum.reduce([abs(a), abs(b), abs(c), abs(d)])
        if np.any(np.maximum(a - d, c - b) > 64 * np.finfo(float).eps * scale):
            continue
        if not _projection_gap(leaves[i], leaves[j]):
            return ()
    return tuple(
        partial(_placed_box if isinstance(leaf.item, Box) else _placed_cylinder, leaf, composition)
        for leaf in leaves
    )


def _placed_cylinder(part, composition):
    """Convert one finite cylinder to the shared CPU queue frame in Å.

    Preserve the existing +z roll convention. Otherwise the rigid frame
    maps local cap order and side distances into assembly coordinates.
    Validation: cylinder-scene-boundary, photon-charged-reentry
    """
    pose = part.pose
    args = (
        tuple(coord * 1e7 for coord in pose.center_mm),
        part.item.radius_mm * 1e7,
        part.item.length_mm * 5e6,
        composition,
    )
    if pose.normal == (0, 0, 1) and pose.x_axis[2] == 0:
        return PhotonCylinder(*args)
    return _OrientedCylinder(*args, (pose.x_axis, pose.y_axis, pose.normal))


def _placed_box(part, composition):
    """Map local half sizes and rigid frame into Å. Validation: photon-charged-reentry"""
    item, pose = rectangular_placement(part)
    x, y, z = pose.center_mm
    width, height, depth = item.size_mm
    return PhotonBox(
        (x * 1e7, y * 1e7, z * 1e7),
        (pose.x_axis, pose.y_axis, pose.normal),
        (width * 5e6, height * 5e6, depth * 5e6),
        composition,
    )


def _box_expression(program, composition):
    return tuple(_placed_box(leaf, composition) for leaf in program.leaves), program.evaluate


def _analytic_visits(program, p, d):
    return program.intervals(lambda leaf: _chords(leaf, p, d))


def _boolean_filter_recipe(part):
    if not isinstance(part.item, (CSG, TriangleShell)) or part.role != "filter":
        raise ValueError("expected one bounded Boolean filter occurrence")
    program = compile_solid(part)
    leaves = [
        dict(kind=primitive_kind(leaf.item), shape=asdict(leaf.item), pose=asdict(leaf.pose))
        for leaf in program.leaves
    ]
    return json.loads(
        canonical_json_bytes(
            dict(schema="pyrite.boolean-filter.v1", leaves=leaves, code=program.code)
        )
    )


@njit(cache=True)
def _aligned_box_interval(bounds, p, d):
    """Clip a forward ray against the original assembly planes in mm.

    ADR-0025. Both sides of a contact use (face - p) / d, avoiding
    independent rounding of two local origins. Parallel rays retain
    lower-inclusive, upper-exclusive ownership. One box gives one chord.
    Validation: assembly-photon-flights, general-scene-coupling
    """
    start, end = 0.0, np.inf
    for axis, lower, upper in bounds:
        x, v = p[axis], d[axis]
        if v == 0:
            if not lower <= x < upper:
                return 0.0, 0.0
            continue
        a, b = (lower - x) / v, (upper - x) / v
        start = max(start, min(a, b))
        end = min(end, max(a, b))
        if end <= start:
            return 0.0, 0.0
    return start, end


def _aligned_box_visits(bounds, p, d):
    start, end = _aligned_box_interval(bounds, p, d)
    if end > start:
        yield start, end


def _analytic(assembly, catalog):

    for path, part in assembly.occurrences().items():
        if isinstance(part.item, ProfileSlab) or part.role != "transport":
            raise ValueError(f"{path}: expected bounded solids with transport role")
        program = compile_solid(part)
        low, high = _bounds(part.item, part.pose)
        if (
            isinstance(part.item, Box)
            and part.pose.normal == (0, 0, 1)
            and part.pose.x_axis == (1, 0, 0)
        ):
            bounds = tuple((i, low[i], high[i]) for i in range(3))
            visits = partial(_aligned_box_visits, bounds)
        else:
            visits = partial(_analytic_visits, program)
        yield _volume(
            path,
            low,
            high,
            part.substance,
            catalog,
            visits,
            (part, program),
        )


def _facets(triangles, pose):
    """Transform edges before crossing to preserve local resolution.

    The outward plane through a has normal (b-a) × (c-a).
    Validation: segment-escape-average
    """
    a, b, c = np.asarray(triangles, dtype=np.longdouble).transpose(1, 0, 2)
    rotation = pose[:, :3].T
    normals = np.cross((b - a) @ rotation, (c - a) @ rotation)
    anchors = (a @ rotation + pose[:, 3]) * 1e7
    return _Facets(anchors, normals)


def _cell_faces(cells, pose):
    """Union convex cells within one optical column, preserving face signs.

    Opposite sides of a cut use the same anchor. The union cancels
    artificial crossings before computing the Snell gradient.
    Validation: segment-escape-average, xray-layered-escape-phase, xray-in-medium-resonance
    """
    rotation = np.asarray(pose[:, :3].T, dtype=np.longdouble)
    leaves = []
    for cell in cells:
        normals, anchors = zip(*cell, strict=True)
        leaves.append(
            _Facets(
                (np.asarray(anchors, dtype=np.longdouble) @ rotation + pose[:, 3]) * 1e7,
                np.asarray(normals, dtype=np.longdouble) @ rotation,
            )
        )
    return tuple(leaves), any


def _shell_geometry(triangles, pose):
    """Keep one occurrence even for repeated visits to a concave shell.

    Validation: assembly-photon-flights, segment-escape-average
    Validation: xray-in-medium-resonance, xray-layered-escape-phase
    """
    try:
        planes = _supporting_planes(triangles, mesh._vector((0, 0, 0)))
    except _NonConvex:
        from ._polyhedral_stl import _ContactBudget, _PlaneBudget, checked_cells, checked_faces

        try:
            cells = checked_cells(triangles)
        except _ContactBudget:
            checked_faces(triangles, bounded=False)
        except _PlaneBudget:
            # Embeddedness was already proven before partitioning.
            pass
        else:
            return None, _cell_faces(cells, pose)
        return None, _Shell(np.asarray(triangles), pose)
    facets = _facets([faces[0] for faces in planes.values()], pose)
    box = _mesh_box(triangles, planes)
    if box is None:
        return None, facets
    center, half = box
    frame = (
        tuple((pose[:, :3] @ center + pose[:, 3]) * 1e7),
        tuple(map(tuple, pose[:, :3].T)),
        tuple(half * 1e7),
    )
    return frame, facets


def _shells(snapshot, catalog):
    data = snapshot["geometry"]
    for key, row in sorted(snapshot["bindings"]["assignments"].items()):
        if "exclude" in row:
            continue
        if row["role"] != "transport":
            raise ValueError(f"{key}: expected transport role")
        node = data["nodes"][key]
        triangles = data["definitions"][node["definition"]]
        pose = np.asarray(node["lab_mm"], dtype=float)
        points = np.asarray(triangles, dtype=float).reshape(-1, 3) @ pose[:, :3].T + pose[:, 3]
        frame, facets = _shell_geometry(triangles, pose)
        yield _volume(
            row["path"],
            points.min(axis=0),
            points.max(axis=0),
            SubstanceRef(**row["substance"]),
            catalog,
            partial(prepared_chords, prepare_mesh(triangles, pose)),
            mesh_box=frame,
            facets=facets,
        )


def prepare_photon_geometry(
    assembly: Assembly | None = None, *, catalog: MaterialCatalog, stl: dict[str, Any] | None = None
) -> PhotonGeometry:
    """Compile a CPU photon geometry from an assembly and/or reviewed STL snapshot.

    Use transport roles in one common frame (mm). STL shells must be
    closed and embedded. Beyond the contact or partition budgets,
    preparation completes the full contact scan and line escape uses
    individual triangles. Ambiguous contacts raise during tracing.
    Conservative bounding boxes must be disjoint.
    Reject STEP display triangles and profile windows.
    Pass the result as layers to track_photon_histories with rays in Å.
    Validation: assembly-photon-flights
    """
    candidates = [] if assembly is None else list(_analytic(assembly, catalog))
    checked = None
    if stl is not None:
        if stl.get("schema") != "pyrite.cad-inspection.v1" or stl["geometry"]["format"] != "stl":
            raise ValueError("expected a reviewed STL snapshot")
        checked = freeze_inspection(stl["geometry"], stl["bindings"], catalog=catalog)
        candidates.extend(_shells(checked, catalog))
    # Compare original endpoints before reconstructing center and half sizes
    # in Å. The legacy box contact tolerance can erase a resolved overlap.
    volumes = []
    for (low, high), volume in candidates:
        for (a, b), other in candidates[: len(volumes)]:
            if np.all((low < b) & (a < high)):
                raise ValueError(f"overlapping bounds for {volume.path} and {other.path}")
        volumes.append(volume)
    digest = canonical_json_digest(
        dict(
            model="cpu-assembly-photons-v1",
            assembly=None if assembly is None else assembly.digest(),
            stl=checked,
            regions=[(v.path, v.bounds.composition) for v in volumes],
        )
    )
    prepared = PhotonGeometry(tuple(volumes), digest)
    prepared._validate()
    return prepared
