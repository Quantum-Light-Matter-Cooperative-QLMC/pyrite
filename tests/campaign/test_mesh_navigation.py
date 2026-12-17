"""Exact reference chords in inspected triangle shells and analytic foils."""

import json
from copy import deepcopy

import numpy as np
import pytest

from pyrite.campaign.cad import (
    binding_template,
    freeze_inspection,
    inspect_stl_part,
    trace_inspection,
)
from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, Box, Placement, SubstanceRef
from pyrite.materials.catalog import load_material_catalog
from tests.campaign.test_stl import _binary


def _ring(n):
    # Extrude an annulus between unit and double radius over z in [-1,1].
    theta = np.arange(n) * 2 * np.pi / n
    xy = np.column_stack((np.cos(theta), np.sin(theta)))
    loops = [
        np.column_stack((r * xy, np.full(n, z))) for r, z in ((1, -1), (2, -1), (2, 1), (1, 1))
    ]
    return _join_loops(loops)


def _sheared_frame():
    # Four loops through a square annulus, with x shifted by y/2.
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    loops = []
    for radius, z in ((1, -1), (3, -1), (3, 1), (1, 1)):
        x, y = radius * corners.T
        loops.append(np.column_stack((x + y / 2, y, np.full(4, z))))
    return _join_loops(loops)


def _join_loops(loops):
    triangles = []
    for bottom, top in zip(loops, loops[1:] + loops[:1], strict=True):
        for i in range(len(bottom)):
            a, b, c, d = bottom[i - 1], bottom[i], top[i], top[i - 1]
            triangles.extend(((a, b, c), (a, c, d)))
    return np.asarray(triangles)


def _cube():
    v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])
    faces = []
    for a, b, c, d in (
        (0, 2, 3, 1),
        (4, 5, 7, 6),
        (0, 1, 5, 4),
        (2, 6, 7, 3),
        (0, 4, 6, 2),
        (1, 3, 7, 5),
    ):
        faces.extend(((a, b, c), (a, c, d)))
    return v[faces]


def test_prepared_exact_chords_match_fraction_inspection():
    from pyrite.montecarlo.transport import _mesh_predicates as mesh

    pose = np.array([[0.6, -0.8, 0, 0.1], [0.8, 0.6, 0, -0.2], [0, 0, 1, 0.3]])
    triangles = _sheared_frame()
    prepared = mesh.prepare_mesh(triangles, pose)
    rng = np.random.default_rng(2112)
    for _ in range(32):
        p = rng.uniform(-2, 2, 3)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        expected = mesh._chords(triangles, pose, mesh._vector(p), mesh._vector(d))
        assert list(mesh.prepared_chords(prepared, p, d)) == list(expected)


def test_prepared_mesh_preserves_edge_ownership():
    from pyrite.montecarlo.transport import _mesh_predicates as mesh

    prepared = mesh.prepare_mesh(_cube(), np.eye(3, 4))
    # The axial ray crosses both face diagonals. The smallest positive
    # binary64 component breaks the tie without changing the x distances.
    for dy in (0.0, np.nextafter(0.0, 1.0)):
        assert list(mesh.prepared_chords(prepared, (-2, 0, 0), (1, dy, 0))) == [(1, 3)]
    with pytest.raises(ValueError, match="coplanar"):
        list(mesh.prepared_chords(prepared, (-2, 1, 0), (1, 0, 0)))


def _snapshot(tmp_path, triangles, offset=None, *, mm_per_unit=1, substance=("medium", "aluminum")):
    path = tmp_path / "body.stl"
    path.write_bytes(_binary(triangles))
    data = inspect_stl_part(path, mm_per_unit=mm_per_unit)
    if offset is not None:
        data["nodes"]["/2"] = deepcopy(data["nodes"]["/1"])
        data["nodes"]["/2"]["lab_mm"][0][3] = offset
    bindings = binding_template(data)
    for key in bindings["assignments"]:
        bindings["assignments"][key] = dict(
            path="/part" + key,
            role="transport",
            substance=dict(kind=substance[0], key=substance[1]),
        )
    return json.loads(
        json.dumps(freeze_inspection(data, bindings, catalog=load_material_catalog()))
    )


def _trace(snapshot, origin, direction=(1, 0, 0), **kwargs):
    return trace_inspection(snapshot, origin, direction, catalog=load_material_catalog(), **kwargs)


def test_diagonal_ties_and_shared_face(tmp_path):
    scene = _snapshot(tmp_path, _cube(), 2)
    spans = _trace(scene, (-2, 0, 0))
    assert [(s.paths, s.length_mm) for s in spans] == [
        ((), 1),
        (("/part/1",), 2),
        (("/part/2",), 2),
    ]
    for sign, owner in ((1, "/part/2"), (-1, "/part/1")):
        spans = _trace(scene, (1, 0, 0), (sign, 0, 0))
        assert [(s.paths, s.length_mm) for s in spans] == [((owner,), 2)]
    assert _trace(scene, (3, 0, 0)) == ()
    assert _trace(scene, (0, 0, 0))[0].length_mm == 1
    assert _trace(scene, (-3, 2, 0)) == ()


def test_repeated_bore_chords_converge(tmp_path):
    # x chord at y=0.5 on the corresponding analytic circle pair.
    expected = np.sqrt(4 - 0.25) - np.sqrt(1 - 0.25)
    errors = []
    for n in (12, 24, 48, 96):
        scene = _snapshot(tmp_path, _ring(n))
        spans = _trace(scene, (-3, 0.5, 0.125))
        assert [s.paths for s in spans] == [(), ("/part/1",), (), ("/part/1",)]
        errors.append(max(abs(spans[i].length_mm - expected) for i in (1, 3)))
        assert _trace(scene, (0, 0, -2), (0, 0, 1)) == ()
        # The polygon lies between the inscribed and circumscribed disks,
        # padded by two binary32 epsilons per radius for STL vertex rounding.
        r = np.array([1.0, 2.0])
        pad = 2 * np.finfo(np.float32).eps
        inner = r * (np.cos(np.pi / n) - pad)
        outer = r * (1 + pad)
        bound = np.sum(np.sqrt(outer**2 - 0.25) - np.sqrt(inner**2 - 0.25))
        assert errors[-1] <= bound
    assert all(a > b for a, b in zip(errors, errors[1:], strict=False))


def test_thin_analytic_foil_and_gap(tmp_path):
    scene = _snapshot(tmp_path, _cube())
    gap = 2**-32
    thickness = 2**-30
    foil = Placement(
        "foil",
        Box((thickness, 2, 2)),
        PlanarPose((1 + gap + thickness / 2, 0, 0)),
        substance=SubstanceRef("medium", "aluminum"),
        role="transport",
    )
    spans = _trace(scene, (-2, 0, 0), reference=Assembly((foil,)))
    assert [(s.paths, s.length_mm) for s in spans] == [
        ((), 1),
        (("/part/1",), 2),
        ((), gap),
        (("/foil",), thickness),
    ]


def test_refuse_ambiguous_ownership(tmp_path):
    scene = _snapshot(tmp_path, _cube(), 1.5)
    with pytest.raises(ValueError, match="overlap"):
        _trace(scene, (-2, 0, 0))
    with pytest.raises(ValueError, match="coplanar"):
        _trace(scene, (-2, 1, 0))
    with pytest.raises(ValueError, match="unresolved"):
        _trace(_snapshot(tmp_path, _cube()), (-(2**55), 0, 0))
    scene["geometry"]["definitions"]["part"].pop()
    with pytest.raises(ValueError, match="closed"):
        _trace(scene, (-2, 0, 0))


def test_reject_tangent_edge_and_accept_transverse_vertex(tmp_path):
    scene = _snapshot(tmp_path, _cube())
    u = 1 / np.sqrt(2)
    with pytest.raises(ValueError, match="ambiguous"):
        _trace(scene, (-2, 0, 0), (u, u, 0))
    v = 1 / np.sqrt(3)
    spans = _trace(scene, (-2, -2, -2), (v, v, v))
    np.testing.assert_allclose(
        [s.length_mm for s in spans], np.sqrt(3) * np.array([1, 2]), rtol=4 * np.finfo(float).eps
    )


def test_exclusion_and_stale_bindings(tmp_path):
    scene = _snapshot(tmp_path, _cube(), 2)
    scene["bindings"]["assignments"]["/1"] = {"exclude": "removed insert"}
    spans = _trace(scene, (-2, 0, 0))
    assert [(s.paths, s.length_mm) for s in spans] == [((), 3), (("/part/2",), 2)]
    scene["geometry"]["nodes"]["/2"]["lab_mm"][0][3] = 3
    with pytest.raises(ValueError, match="stale"):
        _trace(scene, (-2, 0, 0))


def test_two_coaxial_rings_then_vacuum_and_foil(tmp_path):
    # Stack annular shells in z. Their shared face exchanges owners while
    # an axial ray in the bore reaches only the foil.
    gap, thickness = 2**-32, 2**-30
    reference = Assembly(
        (
            Placement(
                "foil",
                Box((5, 5, thickness)),
                PlanarPose((0, 0, 3 + gap + thickness / 2)),
                substance=SubstanceRef("medium", "aluminum"),
                role="transport",
            ),
        )
    )
    for n in (12, 48):
        scene = _snapshot(tmp_path, _ring(n), 0)
        geometry = scene["geometry"]
        geometry["nodes"]["/2"]["lab_mm"][2][3] = 2
        bindings = binding_template(geometry)
        bindings["assignments"] = scene["bindings"]["assignments"]
        scene = freeze_inspection(geometry, bindings, catalog=load_material_catalog())
        forward = _trace(scene, (1.5, 0.125, -2), (0, 0, 1), reference=reference)
        assert [(s.paths, s.length_mm) for s in forward] == [
            ((), 1),
            (("/part/1",), 2),
            (("/part/2",), 2),
            ((), gap),
            (("/foil",), thickness),
        ]
        bore = _trace(scene, (0, 0, -2), (0, 0, 1), reference=reference)
        assert [(s.paths, s.length_mm) for s in bore] == [((), 5 + gap), (("/foil",), thickness)]
        reverse = _trace(scene, (1.5, 0.125, 4), (0, 0, -1), reference=reference)
        assert [(s.paths, s.length_mm) for s in reverse[1:]] == [
            (s.paths, s.length_mm) for s in reversed(forward[1:])
        ]
