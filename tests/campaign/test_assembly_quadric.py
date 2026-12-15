"""Bounded implicit solids in local mm. Validation: bounded-quadric-navigation."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import CSG, Assembly, Box, Cylinder, Placement, Quadric, Sphere, SubstanceRef

_ORIGIN = PlanarPose((0, 0, 0))
_PLANE = (0, 0, 0, 0, 0, 0, 1, 0, 0, 0)
_OUTSIDE = Quadric((6, 4, 4), (-1, -1, 0, 0, 0, 0, 0, 0, 0, 1))


def _scene(item):
    return Assembly(
        (Placement("part", item, substance=SubstanceRef("medium", "aluminum"), role="transport"),)
    )


@pytest.mark.parametrize("s", [-1, 1])
def test_clipped_exterior_and_nested_visits(s):
    ray = ((-4 * s, 0, 0), (s, 0, 0))
    scene = _scene(_OUTSIDE)
    hits = scene.crossings(*ray)
    assert [h.distance_mm for h in hits] == [1, 3, 5, 7]
    assert [h.after for h in hits] == ["/part", None, "/part", None]
    assert all(h.normal == ray[1] for h in hits)
    assert hits[1].faces == hits[2].faces == (("/part", 0, "quadric"),)
    assert [h.distance_mm for h in scene.crossings((-s, 0, 0), ray[1])] == [2, 4]
    # A negative leading coefficient and double root leave both sides inside.
    assert [h.distance_mm for h in scene.crossings((-4 * s, 1, 0), ray[1])] == [1, 7]
    pair = CSG("intersection", _OUTSIDE, Box((4, 4, 4)))
    cut = CSG("difference", Box((6, 4, 4)), pair)
    assert [h.distance_mm for h in _scene(cut).crossings(*ray)] == [1, 2, 3, 5, 6, 7]
    joined = CSG("union", _OUTSIDE, Cylinder(1, 4))
    assert [h.distance_mm for h in _scene(joined).crossings(*ray)] == [1, 7]


def test_transformed_plane_contact_parallel_ray_and_reload():
    left = Quadric((4, 4, 4), _PLANE)
    right = Quadric((4, 4, 4), tuple(-v for v in _PLANE), include_surface=True)
    pose = PlanarPose((5, 6, 7), x_axis=(0, 1, 0))
    part = replace(_scene(left).placements[0], pose=pose)
    scene = Assembly((part, replace(part, key="other", item=right)))
    copy = Assembly.from_manifest(json.loads(json.dumps(scene.to_manifest())))
    assert copy.digest() == scene.digest()
    assert _scene(replace(right, include_surface=False)).digest() != _scene(right).digest()
    hits = copy.crossings((5, 2, 7), (0, 1, 0))
    assert [h.distance_mm for h in hits] == [2, 4, 6]
    assert hits[1].faces == (("/other", 0, "quadric"), ("/part", 0, "quadric"))
    assert hits[1].normal == (0, 1, 0)
    assert copy.trace((5, 6, 7), (1, 0, 0))[0].paths == ("/other",)
    np.testing.assert_array_equal(
        copy.section(pose, x_mm=[-2, -1, 0, 1, 2], y_mm=[0]), [[0, 0, 1, 1, -1]]
    )
    with pytest.raises(ValueError, match="/part"):
        copy.to_filters()


def test_mixed_terms_and_operand_frame():
    # F = (x+y+z)^2 + y - 4 along (x,1,-1) gives x² - 3.
    shape = Quadric((8, 8, 8), (1, 1, 1, 2, 2, 2, 0, 1, 0, -4))
    pose = PlanarPose((1, 0, 0), x_axis=(0, 1, 0))
    scene = _scene(CSG("intersection", Box((10, 10, 10)), shape, right_pose=pose))
    enter, leave = scene.crossings((0, -4, -1), (0, 1, 0))
    r = np.sqrt(3)
    assert [enter.distance_mm, leave.distance_mm] == pytest.approx([4 - r, 4 + r], rel=1e-14)
    for hit, x in ((enter, -r), (leave, r)):
        g = np.array([-(2 * x + 1), 2 * x, 2 * x])
        np.testing.assert_allclose(hit.normal, np.sign(x) * g / np.linalg.norm(g), rtol=1e-14)
    np.testing.assert_array_equal(
        scene.section(PlanarPose((0, 0, -1)), x_mm=[0], y_mm=[-2, 0, 2]), [[-1], [0], [-1]]
    )


@pytest.mark.parametrize(("solid", "z2"), [(Sphere(2), 1), (Cylinder(2, 6), 0)])
def test_specialized_chords_and_tangencies(solid, z2):
    scene = _scene(Quadric((6, 6, 6), (1, 1, z2, 0, 0, 0, 0, 0, 0, -4)))
    baseline = _scene(solid)
    rng = np.random.default_rng(2108)
    for v in rng.normal(size=(64, 3)):
        direction = v / np.linalg.norm(v)
        origin = rng.uniform(-1, 1, size=3) - 5 * direction
        actual = scene.crossings(origin, direction)
        expected = baseline.crossings(origin, direction)
        # Different projections and quadratic formulas on well-separated roots.
        np.testing.assert_allclose(
            [h.distance_mm for h in actual], [h.distance_mm for h in expected], rtol=1e-13
        )
        np.testing.assert_allclose(
            [h.normal for h in actual], [h.normal for h in expected], atol=1e-13, rtol=1e-13
        )
    assert scene.trace((-4, 2, 0), (1, 0, 0)) == ()
    assert scene.trace((-(2**32), 0, 0), (1, 0, 0))[-1].length_mm == 4


def test_near_linear_root_and_unresolved_gap():
    shape = Quadric((4, 4, 4), (1e-24, 0, 0, 0, 0, 0, -1, 0, 0, 1))
    assert _scene(shape).trace((0, 0, 0), (1, 0, 0))[-1].entry_mm == 1
    tiny = replace(_OUTSIDE, coefficients=(-1, 0, 0, 0, 0, 0, 0, 0, 0, 1e-40))
    with pytest.raises(ValueError, match="unresolved quadric"):
        _scene(tiny).trace((-4, 0, 0), (1, 0, 0))


@pytest.mark.parametrize(
    "values", [(0,) * 10, (1,) * 9, (*_PLANE[:-1], np.inf), (*_PLANE[:-1], False)]
)
def test_invalid_polynomial(values):
    with pytest.raises(ValueError, match=r"quadric|nonconstant"):
        Quadric((1, 1, 1), values)


def test_exact_plane_sign_and_coincident_clip_face():
    plane = Quadric((4, 4, 4), (0, 0, 0, 0, 0, 0, 1, 1, 0, -1))
    scene = _scene(plane)
    tiny = -(2**-54)
    assert scene.section(_ORIGIN, x_mm=[1], y_mm=[tiny])[0, 0] == 0
    assert scene.trace((1, tiny, 0), (0, 0, 1))[0].paths == ("/part",)
    empty = Quadric((0.2, 4, 4), (*_PLANE[:-1], 0.1))
    assert _scene(empty).trace((-3.1, 0, 0), (1, 0, 0)) == ()
    exterior = Quadric((2, 20, 20), (-1, 0, 0, 0, 0, 0, 0, 0, 0, 1))
    assert _scene(exterior).trace((-2, 0, 0), (0.8, 0.6, 0)) == ()
    exact = Quadric((4, 4, 4), (0, 0, 0, 0, 0, 0, 1, 1, 1, -1))
    plane_z = PlanarPose((0, 0, -(2**-53)))
    assert _scene(exact).section(plane_z, x_mm=[1], y_mm=[2**-53])[0, 0] == -1


def test_sampled_quadric_mesh_uses_physical_bounds():
    pytest.importorskip("skimage.measure")
    from pyrite.plots._assembly_mesh import assembly_meshes

    half = Quadric((4, 4, 4), _PLANE)
    for shape in (half, CSG("intersection", half, Box((6, 6, 6)))):
        ((_, _, points, _),) = assembly_meshes(_scene(shape), resolution=8)
        np.testing.assert_allclose(points.min(axis=0), [-2, -2, -2])
        np.testing.assert_allclose(points.max(axis=0), [0, 2, 2])


def test_nearly_parallel_clip_face_does_not_own_finite_crossing():
    scene = _scene(Quadric((4, 4, 4), (0, 0, 0, 0, 0, 0, 0, 0, 1, 0)))
    hits = scene.crossings((0, 0, -3), (1e-310, 0, 1))
    assert [h.distance_mm for h in hits] == [1, 3]
    assert [h.faces[0][2] for h in hits] == ["-z", "quadric"]


def test_section_sign_after_underflow_in_mixed_term():
    shape = Quadric((4e100, 4, 4), (0, 0, 0, 1e-300, 0, 0, 0, 0, 0, -1e-226))
    scene = _scene(shape)
    assert scene.section(_ORIGIN, x_mm=[1e100], y_mm=[1e-25])[0, 0] == -1
    assert scene.trace((1e100, 1e-25, 0), (0, 0, 1)) == ()
