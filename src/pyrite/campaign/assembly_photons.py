"""Prepare bounded analytic and reviewed STL occurrences for CPU photon tracks."""

import json
from dataclasses import asdict
from functools import partial
from typing import Any

import numpy as np

from .._util.hashing import canonical_json_bytes, canonical_json_digest
from ..bodies import SubstanceRef
from ..materials.catalog import MaterialCatalog
from ..montecarlo.transport._photon_geometry import PhotonGeometry, _Facets, _Volume
from ..montecarlo.transport.photon_navigation import (
    PhotonBox,
    PhotonCylinder,
    _OrientedCylinder,
)
from . import _mesh_navigation as mesh
from ._assembly_csg import (
    _bounds,
    _single_cylinder,
    compile_solid,
    primitive_kind,
    rectangular_placement,
)
from ._assembly_preview import _chords
from .assembly import CSG, Assembly, Box, ProfileSlab
from .cad import freeze_inspection


def _volume(path, low, high, substance, catalog, visits, analytic=None, *, facets=None):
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
    if not isinstance(part.item, CSG) or part.role != "filter":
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


def _analytic(assembly, catalog):

    for path, part in assembly.occurrences().items():
        if isinstance(part.item, ProfileSlab) or part.role != "transport":
            raise ValueError(f"{path}: expected bounded solids with transport role")
        program = compile_solid(part)
        low, high = _bounds(part.item, part.pose)
        yield _volume(
            path,
            low,
            high,
            part.substance,
            catalog,
            partial(_analytic_visits, program),
            (part, program),
        )


def _check_convex(triangles):
    """Require each outward triangle to be an exposed facet of the convex hull.

    The checked closed manifold has each edge paired. With all other
    vertices strictly inside each oriented supporting half-space, every
    triangle is a hull facet. A tetrahedron needs one sign per facet.
    Validation: assembly-photon-flights
    """
    vertices = {mesh._vector(p) for tri in triangles for p in tri}
    for tri in triangles:
        a, b, c = map(mesh._vector, tri)
        n = mesh._cross(mesh._sub(b, a), mesh._sub(c, a))
        if any(mesh._dot(n, mesh._sub(p, a)) >= 0 for p in vertices - {a, b, c}):
            raise ValueError("STL must be convex with triangular facets and no coplanar neighbors")


def _mesh_visits(triangles, pose, p, d):
    return mesh._chords(triangles, pose, mesh._vector(p), mesh._vector(d))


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


def _shells(snapshot, catalog):
    data = snapshot["geometry"]
    for key, row in sorted(snapshot["bindings"]["assignments"].items()):
        if "exclude" in row:
            continue
        if row["role"] != "transport":
            raise ValueError(f"{key}: expected transport role")
        node = data["nodes"][key]
        triangles = data["definitions"][node["definition"]]
        _check_convex(triangles)
        pose = np.asarray(node["lab_mm"], dtype=float)
        points = np.asarray(triangles, dtype=float).reshape(-1, 3) @ pose[:, :3].T + pose[:, 3]
        yield _volume(
            row["path"],
            points.min(axis=0),
            points.max(axis=0),
            SubstanceRef(**row["substance"]),
            catalog,
            partial(_mesh_visits, triangles, pose),
            facets=_facets(triangles, pose),
        )


def prepare_photon_geometry(
    assembly: Assembly | None = None, *, catalog: MaterialCatalog, stl: dict[str, Any] | None = None
) -> PhotonGeometry:
    """Compile a CPU photon geometry from an assembly and/or reviewed STL snapshot.

    Use transport roles in one common frame (mm). Each STL facet must be
    triangular and strictly support the convex hull. Conservative bounding
    boxes must be disjoint. Reject STEP display triangles and profile windows.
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
