"""Profile interval regression and legacy entrance/escape equivalence."""

import json

import numpy as np
import pytest

from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, BlazedGrooves, Placement, ProfileSlab, Slab, SubstanceRef
from pyrite.montecarlo.groove import blazed_groove_spec, entry_points, escape_distance_ang


def _scene(profile):
    return Assembly(
        (Placement("p", profile, substance=SubstanceRef("crystal", "mose2"), role="transport"),)
    )


@pytest.mark.parametrize("degrees", [25, 45, 65])
def test_legacy_entry_escape_and_manifest(degrees):
    from pyrite.campaign.geometry import crystal_params

    slab = Slab(
        "mose2",
        width=None,
        height=None,
        thickness_ang=40_000,
        tilt_deg=degrees,
        tilt_azim_deg=180,
        entrance_face=BlazedGrooves(20_000),
    )
    cp = crystal_params("mose2")
    (point,) = slab.lower(cp, name_stem="mose2", beam_uvw=cp["beam_uvw"])
    case = dict(point.case_keys(), theta_obs_rad=np.pi / 2)
    scene = Assembly.from_slab(slab, periods=12, height_mm=0.003)
    restored = Assembly.from_manifest(json.loads(json.dumps(scene.to_manifest())))
    assert scene.digest() == restored.digest()
    target = restored.occurrences()["/target"]
    assert target.substance == SubstanceRef("crystal", "mose2")
    assert target.item == ProfileSlab.from_case(case, periods=12, height_mm=0.003)
    angle = np.deg2rad(degrees)
    spec = blazed_groove_spec(20_000, np.pi / 2, angle, np.pi)
    s, c = np.sin(angle), np.cos(angle)
    for x in (-14321.0, -123.0, 456.0, 18300.0):
        entry = entry_points(x, spec)
        visits = [span for span in restored.trace((x / 1e7, 0, 0), (s, 0, c)) if span.paths]
        assert len(visits) == 1
        np.testing.assert_allclose(
            np.array(visits[0].start_mm)[[0, 2]] * 1e7, entry, atol=1e-9, rtol=1e-13
        )
        spans = restored.trace((x / 1e7, 0, 0.002), (c, 0, -s))
        assert len(spans) == 1 and spans[0].paths == ("/target",)
        assert spans[0].length_mm * 1e7 == pytest.approx(
            escape_distance_ang(x, 20000, spec), rel=1e-13
        )


@pytest.mark.parametrize("x,z,knots", [(2, 3, ((0, 1), (5, 6))), (7, 29, ((0, 0), (14, 58)))])
def test_parallel_on_face(x, z, knots):
    scene = _scene(ProfileSlab(knots, 4, 60))
    assert scene.section(PlanarPose((0, 0, z)), x_mm=[x], y_mm=[0])[0, 0] == 0
    assert scene.trace((x, 0, z), (0, 1, 0))[0].length_mm == 2


def test_irregular_seams_and_signed_coordinates():
    scene = _scene(ProfileSlab(((-2, -3), (0, -1), (1, -3), (4, -2)), 2, 0))
    for sign in (1, -1):
        spans = scene.trace((-5 * sign, 0, -0.5), (sign, 0, 0))
        assert [(s.paths, s.length_mm) for s in spans if s.paths] == [(("/p",), 6)]
    assert not scene.trace((0, 1, -1), (0, 0, 1))
    assert not scene.trace((4, 0, -1), (0, 0, 1))
    assert not scene.trace((0, 0, 0), (1, 0, 0))
    assert scene.trace((0, -1, -1), (0, 0, 1))[0].length_mm == 1


@pytest.mark.parametrize(
    "knots", [(), ((0, 0),), ((1, 0), (1, 2)), ((0, 0), (2, 3)), ((0, 0), (2, np.nan))]
)
def test_reject_invalid_profile(knots):
    with pytest.raises(ValueError, match=r"knots_mm|back_mm"):
        ProfileSlab(knots, 1, 3)


def test_legacy_refusals():
    with pytest.raises(ValueError, match="BlazedGrooves"):
        Assembly.from_slab(Slab("mose2", width=None, height=None), periods=2, height_mm=1)
    with pytest.raises(ValueError, match="single"):
        Assembly.from_slab(
            Slab(
                "mose2",
                width=None,
                height=None,
                tilt_deg=[30, 40],
                tilt_azim_deg=180,
                entrance_face=BlazedGrooves(20_000),
            ),
            periods=2,
            height_mm=1,
        )
    with pytest.raises(ValueError, match="periods"):
        ProfileSlab.from_case({}, periods=0, height_mm=1)
