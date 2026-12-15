"""Directional adjacency at positive crossings of bounded placement trees."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import (
    CSG,
    Assembly,
    Box,
    Cylinder,
    Placement,
    ProfileSlab,
    Sphere,
    SubstanceRef,
)


def _part(key, item, x=0):
    return Placement(
        key,
        item,
        PlanarPose((x, 0, 0)),
        substance=SubstanceRef("medium", "aluminum"),
        role="transport",
    )


def test_shared_face_has_stable_identity_and_directional_owners():
    cube = Box((2, 2, 2))
    pair = Assembly((_part("a", cube, -1), _part("b", cube, 1)))
    pose = PlanarPose((10, 20, 30), normal=(0, 0, 1), x_axis=(0, 1, 0))
    scene = Assembly((Placement("pair", pair, pose),))
    restored = Assembly.from_manifest(json.loads(json.dumps(scene.to_manifest())))
    forward = scene.crossings((10, 17, 30), (0, 1, 0))
    reverse = restored.crossings((10, 23, 30), (0, -1, 0))
    assert [(hit.distance_mm, hit.before, hit.after) for hit in forward] == [
        (1, None, "/pair/a"),
        (3, "/pair/a", "/pair/b"),
        (5, "/pair/b", None),
    ]
    assert forward[1].faces == (("/pair/a", 0, "+x"), ("/pair/b", 0, "-x"))
    for a, b in zip(forward, reversed(reverse), strict=True):
        assert a.faces == b.faces
        assert (a.before, a.after) == (b.after, b.before)
        assert a.point_mm == b.point_mm
        assert a.normal == (0, 1, 0) and b.normal == (0, -1, 0)
    assert scene.crossings((10, 20, 30), (0, 1, 0)) == (replace(forward[-1], distance_mm=2),)


def test_boolean_bore_and_fitted_insert():
    ring = CSG("difference", Cylinder(3, 4), Cylinder(1, 6))
    scene = Assembly((_part("ring", ring), _part("pin", Cylinder(1, 4))))
    hits = scene.crossings((-5, 0, 0), (1, 0, 0))
    assert [h.distance_mm for h in hits] == [2, 4, 6, 8]
    assert [h.after for h in hits] == ["/ring", "/pin", "/ring", None]
    assert hits[1].faces == hits[2].faces == (("/pin", 0, "side"), ("/ring", 1, "side"))
    assert all(h.normal == (1, 0, 0) for h in hits)
    assert scene.crossings((-5, 3, 0), (1, 0, 0)) == ()
    caps = scene.crossings((2, 0, -5), (0, 0, 1))
    assert [h.faces for h in caps] == [(("/ring", 0, "-z"),), (("/ring", 0, "+z"),)]


def test_ignore_cancelled_subtrees_and_internal_seams():
    sphere = Sphere(5)
    void = CSG("difference", sphere, sphere)
    solid = CSG("union", void, sphere)
    scene = Assembly((_part("ball", solid),))
    hits = scene.crossings((-6, 3, 0), (1, 0, 0))
    assert [h.faces for h in hits] == [(("/ball", 2, "sphere"),)] * 2
    np.testing.assert_allclose([h.normal for h in hits], [[0.8, -0.6, 0], [0.8, 0.6, 0]])
    cube = Box((2, 2, 2))
    joined = CSG("union", cube, cube, right_pose=PlanarPose((2, 0, 0)))
    hits = Assembly((_part("pair", joined),)).crossings((-2, 0, 0), (1, 0, 0))
    assert [h.distance_mm for h in hits] == [1, 5]


def test_resolved_gap_and_overlap():
    box = Box((2, 2, 2))

    def pair(offset):
        return Assembly((_part("a", box), _part("b", box, 2 + offset)))

    gap = 2**-40
    hits = pair(gap).crossings((-2, 0, 0), (1, 0, 0))
    assert hits[2].distance_mm - hits[1].distance_mm == gap
    assert hits[1].after is hits[2].before is None
    with pytest.raises(ValueError, match=r"overlap.*\/a.*\/b"):
        pair(-gap).crossings((-2, 0, 0), (1, 0, 0))
    assert len(pair(-gap).trace((-2, 0, 0), (1, 0, 0))[2].paths) == 2
    with pytest.raises(ValueError, match="unit"):
        pair(0).crossings((0, 0, 0), (0, 0, 2))
    with pytest.raises(ValueError, match="ProfileSlab"):
        Assembly((_part("profile", ProfileSlab(((0, 0), (1, 0)), 1, 2)),)).crossings(
            (0, 0, 0), (0, 0, 1)
        )


def test_oblique_cylinder_caps_use_the_clippers_rebased_origin():
    scene = Assembly((_part("c", Cylinder(0.5, 1.3)),))
    # Fixed seed, off-axis rays aimed at the center. Both caps are reached
    # inside a 0.19 mm radius. Recomputing roots before rebasing loses a bit.
    rng = np.random.default_rng(2108)
    for _ in range(16):
        d = rng.uniform(-0.2, 0.2, 3)
        d[2] = 1
        d /= np.linalg.norm(d)
        origin = -d * rng.uniform(1, 100)
        hits = scene.crossings(origin, d)
        assert [h.faces[0][2] for h in hits] == ["-z", "+z"]
        assert [h.distance_mm for h in hits] == [s.exit_mm for s in scene.trace(origin, d)]
        np.testing.assert_allclose(
            [h.point_mm[2] for h in hits], [-0.65, 0.65], rtol=0, atol=4 * np.spacing(100.0)
        )


def test_exact_corner_ties_and_intersection():
    cube = Box((2, 2, 2))
    shape = CSG("intersection", cube, Sphere(2))
    scene = Assembly((_part("corner", shape),))
    hits = scene.crossings((-2, -2, 0), np.array([1, 1, 0]) / np.sqrt(2))
    assert [h.faces for h in hits] == [(("/corner", 0, "-x"),), (("/corner", 0, "+x"),)]
    assert all(h.normal == (1, 0, 0) for h in hits)


def test_rotated_clipped_cylinder_against_photon_routes():
    """Compare lab mm against photon intervals in the rotated sample frame in Å."""
    from pyrite.montecarlo.transport.photon_navigation import (
        PhotonCylinder,
        ray_box_intervals,
        ray_layer_intervals,
    )

    solid = CSG("intersection", Cylinder(2, 6), Box((6, 6, 2)))
    pose = PlanarPose((3, -2, 1), normal=(1, 0, 0), x_axis=(0, 1, 0))
    scene = Assembly((replace(_part("sample", solid), pose=pose),))
    # Directions enter the side, the clipping plane and the opposite plane.
    origins = np.array([[-4, 1, 0], [0, 0, -3], [0, 0, 3]], dtype=float)
    directions = np.array([[1, 0, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    scale = 1e7
    slab = ray_layer_intervals(origins * scale, directions, [(-scale, scale, ())])
    tube = ray_box_intervals(
        origins * scale, directions, [PhotonCylinder((0.0, 0.0, 0.0), 2 * scale, 3 * scale, ())]
    )
    expected = np.column_stack((np.maximum(slab[0], tube[0]), np.minimum(slab[1], tube[1]))) / scale
    for i, (p, d) in enumerate(zip(origins, directions, strict=True)):
        hits = scene.crossings(p[[2, 0, 1]] + pose.center_mm, d[[2, 0, 1]])
        np.testing.assert_allclose(
            [h.distance_mm for h in hits], expected[i], rtol=8 * np.finfo(float).eps, atol=0
        )
        assert [h.faces[0][1] for h in hits] == [0 if i == 0 else 1] * 2
        assert all(np.dot(h.normal, d[[2, 0, 1]]) > 0 for h in hits)
    np.testing.assert_allclose(
        scene.crossings((3, -6, 2), (0, 1, 0))[0].normal, [0, np.sqrt(3) / 2, -0.5]
    )


def test_distant_unresolved_normal_fails_without_moving_the_surface():
    scene = Assembly((_part("ball", Sphere(1)),))
    ray = ((-(2**40), 0.5, 0), (1, 0, 0))
    assert len(scene.trace(*ray)) == 2
    with pytest.raises(ValueError, match="unresolved radial normal"):
        scene.crossings(*ray)
