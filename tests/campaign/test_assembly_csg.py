"""Analytic Boolean geometry witnesses in local and lab millimetres."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import CSG, Assembly, Box, Cylinder, Placement, Sphere, SubstanceRef

_AL = SubstanceRef("medium", "aluminum")
_ZERO = PlanarPose((0, 0, 0))


def _assembly(solid, pose=_ZERO):
    return Assembly((Placement("part", solid, pose, substance=_AL, role="transport"),))


def _visits(assembly, origin, direction):
    spans = assembly.trace(origin, direction)
    assert all(span.length_mm > 0 for span in spans)
    return [(span.entry_mm, span.exit_mm) for span in spans if span.paths]


@pytest.mark.parametrize("sign", [-1, 1])
def test_hollow_tube_visits_and_tangencies(sign):
    tube = CSG("difference", Cylinder(3, 4), Cylinder(1, 6))
    mount = _assembly(tube)
    direction = (sign, 0, 0)
    assert _visits(mount, (-5 * sign, 0, 0), direction) == [(2, 4), (6, 8)]
    assert _visits(mount, (0, 0, 0), direction) == [(1, 3)]
    assert _visits(mount, (sign, 0, 0), direction) == [(0, 2)]
    assert _visits(mount, (3 * sign, 0, 0), direction) == []
    assert _visits(mount, (-5 * sign, 3, 0), direction) == []
    assert _visits(mount, (0, 0, -5 * sign), (0, 0, sign)) == []
    np.testing.assert_array_equal(
        mount.section(_ZERO, x_mm=[-4, -2, 0, 2, 4], y_mm=[0]), [[-1, 0, -1, 0, -1]]
    )


@pytest.mark.parametrize("sign", [-1, 1])
def test_clipped_sphere_and_nested_cavity(sign):
    # Sphere chord at y = 3 has half-length 4. The clipping slab removes x > 2.
    cut = CSG("intersection", Sphere(5), Box((8, 10, 10)), right_pose=PlanarPose((-2, 0, 0)))
    cavity = CSG("difference", cut, Box((2, 10, 10)))
    expected = [(2, 5), (7, 8)] if sign > 0 else [(4, 5), (7, 10)]
    assert _visits(_assembly(cavity), (-6 * sign, 3, 0), (sign, 0, 0)) == expected
    assert _visits(_assembly(cavity), (-6 * sign, 5, 0), (sign, 0, 0)) == []
    assert _visits(_assembly(CSG("difference", cut, cut)), (-6 * sign, 0, 0), (sign, 0, 0)) == []


def test_transformed_cross_bore_and_large_translation():
    pose = PlanarPose((0, 1, 0), normal=(1, 0, 0), x_axis=(0, 1, 0))
    drilled = CSG("difference", Box((6, 6, 6)), Cylinder(0.5, 8), right_pose=pose)
    shift = 2**30
    group = _assembly(drilled, PlanarPose((shift, 0, 0), x_axis=(0, 1, 0)))
    assert _visits(group, (shift - 1, -5, 0), (0, 1, 0)) == []
    assert _visits(group, (shift - 1, 0, -5), (0, 0, 1)) == [(2, 4.5), (5.5, 8)]
    np.testing.assert_array_equal(
        group.section(PlanarPose((shift, 0, 0)), x_mm=[-2, -1, 0], y_mm=[0, 1]),
        [[0, -1, 0], [0, -1, 0]],
    )


def test_union_coalesces_internal_faces_and_keeps_true_adjacency():
    box = Box((2, 2, 2))
    joined = CSG("union", box, box, right_pose=PlanarPose((2, 0, 0)))
    left = _assembly(joined).placements[0]
    right = replace(left, key="next", item=box, pose=PlanarPose((4, 0, 0)))
    scene = Assembly((left, right))
    assert [(s.paths, s.length_mm) for s in scene.trace((-1, 0, 0), (1, 0, 0))] == [
        (("/part",), 4),
        (("/next",), 2),
    ]
    separated = replace(joined, right_pose=PlanarPose((2 + 2**-40, 0, 0)))
    spans = _assembly(separated).trace((-1, 0, 0), (1, 0, 0))
    assert spans[1].paths == () and spans[1].length_mm == 2**-40
    assert (
        _visits(_assembly(replace(joined, operation="intersection")), (-1, 0, 0), (1, 0, 0)) == []
    )


def test_manifest_and_refusal():
    box = Box((2, 2, 2))
    solid = CSG("difference", box, box, left_pose=PlanarPose((0, 0, 1)))
    scene = _assembly(solid)
    saved = json.loads(json.dumps(scene.to_manifest()))
    restored = Assembly.from_manifest(saved)
    result = restored.placements[0].item
    assert result.left is result.right
    assert restored.digest() == scene.digest()
    assert scene.digest() != _assembly(replace(solid, operation="union")).digest()
    assert scene.digest() != _assembly(replace(solid, left_pose=_ZERO)).digest()
    part = replace(restored.placements[0], role="filter")
    expected = replace(part, item=Box((2, 2, 1)), pose=PlanarPose((0, 0, 1.5)))
    assert Assembly((part,)).to_filters() == Assembly((expected,)).to_filters()
    notch = replace(solid, left_pose=PlanarPose((1, 0, 1)))
    with pytest.raises(ValueError, match="CSG"):
        Assembly((replace(part, item=notch),)).to_filters()
    definition = next(d for d in saved["definitions"].values() if d["kind"] == "csg")
    definition["right"] = "root"
    with pytest.raises(ValueError, match="cycle"):
        Assembly.from_manifest(saved)


def test_bounded_expansion_and_invalid_operands():
    ball = Sphere(1)
    with pytest.raises(ValueError, match="operation"):
        CSG("xor", ball, ball)
    with pytest.raises(TypeError, match="operand"):
        CSG("union", ball, _assembly(ball))
    with pytest.raises(TypeError, match="pose"):
        CSG("union", ball, ball, right_pose="origin")
    solid = ball
    for _ in range(6):
        solid = CSG("union", solid, solid)
    assert _visits(_assembly(solid), (-2, 0, 0), (1, 0, 0)) == [(1, 3)]
    with pytest.raises(ValueError, match="64"):
        CSG("union", solid, solid)


@pytest.mark.parametrize("radius", [1e-200, 1e200])
def test_representable_chords_outside_squared_range(radius):
    for leaf in (Sphere(radius), Cylinder(radius, 2 * radius)):
        mount = _assembly(CSG("union", leaf, leaf))
        crossings = _visits(mount, (-2 * radius, 0, 0), (1, 0, 0))
        np.testing.assert_allclose(
            crossings, [(radius, 3 * radius)], rtol=4 * np.finfo(float).eps, atol=0.0
        )


def test_boolean_intersection_agrees_with_specialized_layer_and_cylinder():
    """At ordinary scales the native [Å] routes and a clipped cylinder coincide."""
    from pyrite.montecarlo.transport.photon_navigation import (
        PhotonCylinder,
        ray_box_intervals,
        ray_layer_intervals,
    )

    unit = 1e7
    mount = _assembly(CSG("intersection", Cylinder(2, 6), Box((6, 6, 2))))
    origins = np.array([[0, 0, -5], [0, 0, 5], [-3, 1, 0], [5, 0, 0], [0, 0, 0]], dtype=float)
    directions = np.array([[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0.6, 0, 0.8]])
    axial = ray_layer_intervals(
        origins * unit, directions, [(-unit, unit, ())], width_ang=6 * unit, height_ang=6 * unit
    )
    side = ray_box_intervals(
        origins * unit, directions, [PhotonCylinder((0.0, 0.0, 0.0), 2 * unit, 3 * unit, ())]
    )
    expected = (
        np.column_stack((np.maximum(axial[0], side[0]), np.minimum(axial[1], side[1]))) / unit
    )
    actual = [_visits(mount, p, d)[0] for p, d in zip(origins, directions, strict=True)]
    np.testing.assert_allclose(actual, expected, rtol=8 * np.finfo(float).eps, atol=0.0)


@pytest.mark.parametrize("rotated", [False, True])
def test_offset_plates_after_manifest_reload(rotated):
    plate = CSG("difference", Box((20, 12, 1)), Cylinder(0.5, 2))
    plates = Assembly(
        (
            Placement("front", plate, PlanarPose((0, 0, 3)), substance=_AL, role="transport"),
            Placement("rear", plate, PlanarPose((1, 0, 6)), substance=_AL, role="transport"),
        )
    )
    if rotated:
        pose = PlanarPose((0, 0, 0), normal=(1, 0, 0), x_axis=(0, 1, 0))
        plates = Assembly((Placement("pair", plates, pose),))
    restored = Assembly.from_manifest(json.loads(json.dumps(plates.to_manifest())))
    for x, path, entry in [(0, "/rear", 3.5), (1, "/front", 0.5)]:
        ray = ((2, x, 0), (1, 0, 0)) if rotated else ((x, 0, 2), (0, 0, 1))
        hits = [s for s in restored.trace(*ray) if s.paths]
        expected = "/pair" + path if rotated else path
        assert [(s.paths, s.entry_mm, s.exit_mm) for s in hits] == [((expected,), entry, entry + 1)]
