"""Analytic scene queries share the first-flight region ordering."""

import numpy as np
import pytest

from pyrite.montecarlo.transport import photon_navigation as nav


@pytest.fixture(params=["cpu", "cuda"])
def backend(request):
    if request.param == "cpu":
        return np, np.asarray
    from pyrite._backend import BackendUnavailableError, select_cupy_backend

    try:
        cp = select_cupy_backend().xp
    except BackendUnavailableError as error:
        pytest.skip(str(error))
    return cp, cp.asnumpy


def test_transitions_and_escape(backend):
    xp, host = backend
    # Box local x points down the beam, so the box spans z = [4, 6].
    box = nav.PhotonBox((0, 0, 5), ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), (1, 2, 2), ())
    layers = [(0, 1, ()), (1, 2, ())]
    nav.validate_photon_regions(layers, [box])
    origins = xp.asarray([[0.0, 0.0, z] for z in (-1, 0, 1, 2, 4, 6, 6, 1, 3, 5)])
    directions = xp.asarray([[0.0, 0.0, 1.0]] * 6 + [[0.0, 0.0, -1.0]] * 4)
    rays = nav._scene_intervals(origins, directions, layers, [box], None, None, xp=xp)
    np.testing.assert_array_equal(host(rays.locate()), [-1, 0, 1, -1, 2, -1, 2, 0, -1, 2])
    distance, following = rays.distance_to_boundary()
    np.testing.assert_array_equal(host(distance), [1, 1, 1, 2, 2, np.inf, 2, 1, 1, 1])
    np.testing.assert_array_equal(host(following), [0, 1, -1, 2, -1, -1, -1, -1, 1, -1])
    np.testing.assert_array_equal(
        host(rays.escape_path())[[0, 6, 9]], [[1, 1, 2], [1, 1, 2], [1, 1, 1]]
    )


@pytest.mark.parametrize("count", [0, 2])
def test_empty_scene(backend, count):
    xp, host = backend
    origins = xp.zeros((count, 3))
    directions = xp.zeros_like(origins)
    directions[:, 2] = 1.0
    rays = nav._scene_intervals(origins, directions, (), (), None, None, xp=xp)
    assert rays.escape_path().shape == (count, 0)
    distance, following = rays.distance_to_boundary()
    np.testing.assert_array_equal(host(distance), np.full(count, np.inf))
    np.testing.assert_array_equal(host(following), np.full(count, -1))
    np.testing.assert_array_equal(host(rays.locate()), np.full(count, -1))


def test_grazing_and_unbounded(backend):
    xp, host = backend
    origins = xp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    directions = xp.asarray([[1.0, 0.0, 0.0]] * 2)
    rays = nav._scene_intervals(origins, directions, [(0, 1, ())], (), None, None, xp=xp)
    np.testing.assert_array_equal(host(rays.locate()), [0, -1])
    np.testing.assert_array_equal(host(rays.escape_path()), [[np.inf], [0.0]])
    distance, following = rays.distance_to_boundary()
    np.testing.assert_array_equal(host(distance), [np.inf, np.inf])
    np.testing.assert_array_equal(host(following), [-1, -1])


def test_host_cylinder_and_thin_gap():
    gap = np.spacing(1.0)
    body = nav.PhotonCylinder((0, 0, 2 + 2 * gap), 1, 1, ())
    rays = nav._scene_intervals(
        np.array([[0.0, 0.0, 1.0]]),
        np.array([[0.0, 0.0, 1.0]]),
        [(0.0, 1.0, ())],
        [body],
        None,
        None,
    )
    distance, following = rays.distance_to_boundary()
    assert distance[0] == 2 * gap
    assert following[0] == 1


def test_material_entry_skips_void_and_previous_stage(backend):
    xp, host = backend
    layers = [(0, 1, (("C", 1.0),)), (1, 2, ()), (2, 3, (("Si", 1.0),))]
    rays = nav._scene_intervals(
        xp.asarray([[0.0, 0.0, 0.0]] * 3),
        xp.asarray([[0.0, 0.0, 1.0]] * 3),
        layers,
        (),
        None,
        None,
        xp=xp,
    )
    stage, distance = rays.next_material([0, 2], [-1, 0, 1])
    np.testing.assert_array_equal(host(stage), [0, 1, 0])
    np.testing.assert_array_equal(host(distance), [0, 2, 0])


def test_profile_visits_and_boundary_ties(backend):
    from pyrite.montecarlo.transport.profile_navigation import profile_contains, profile_visits

    xp, host = backend
    knots = xp.asarray([(0.0, 0.0), (1.0, 1.0), (2.0, 0.0), (3.0, 1.0), (4.0, 0.0)])
    p = xp.asarray(
        [[-1.0, 0.0, 0.5], [5.0, 0.0, 0.5], [-1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
    )
    d = xp.asarray(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    )
    lo, hi = profile_visits(p, d, knots, 2.0, 2.0, xp=xp)
    np.testing.assert_array_equal(
        host(lo), [[1, 2.5, 4.5, 0]] * 2 + [[1, 0, 0, 0], [1, 0, 0, 0], [0] * 4]
    )
    np.testing.assert_array_equal(
        host(hi), [[1.5, 3.5, 5, 0]] * 2 + [[5, 0, 0, 0], [2, 0, 0, 0], [0] * 4]
    )
    x = xp.asarray([0.0, 0.5, 1.0, 1.5, 4.0])
    np.testing.assert_array_equal(
        host(profile_contains(x, 0.0, 0.5, knots, 2.0, 2.0, xp=xp)),
        [True, True, False, True, False],
    )


def test_legacy_batched_beam_and_escape(backend):
    from pyrite.geometry import ProfileSlab
    from pyrite.montecarlo.groove import blazed_groove_spec, entry_points, escape_distance_ang
    from pyrite.montecarlo.transport.profile_navigation import profile_visits

    xp, host = backend
    case = dict(
        tilt_deg=35,
        tilt_azim_deg=180,
        theta_obs_rad=np.pi / 2,
        thickness_ang=40000,
        groove_spacing_ang=20000,
    )
    profile = ProfileSlab.from_case(case, periods=12, height_mm=0.004)
    angle = np.deg2rad(case["tilt_deg"])
    spec = blazed_groove_spec(20000, np.pi / 2, angle, np.pi)
    x = np.linspace(-37923, 41721, 127)
    s, c = np.sin(angle), np.cos(angle)
    beam = np.tile([s, 0, c], (len(x), 1))
    escape = np.tile([c, 0, -s], (len(x), 1))
    origins = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    directions = np.vstack((beam, escape))
    starts = np.vstack((origins, origins + [0, 0, 20000])) / 1e7
    lo, hi = profile_visits(
        xp.asarray(starts),
        xp.asarray(directions),
        xp.asarray(profile.knots_mm),
        profile.height_mm,
        profile.back_mm,
        xp=xp,
    )
    lo, hi = host(lo) * 1e7, host(hi) * 1e7
    assert np.all(hi[:, 1:] == 0)
    np.testing.assert_allclose(lo[: len(x), 0], entry_points(x, spec)[1] / c, atol=1e-9, rtol=1e-13)
    np.testing.assert_allclose(
        hi[len(x) :, 0], escape_distance_ang(x, 20000, spec), atol=1e-9, rtol=1e-13
    )


def test_periodic_phase_and_footprint(backend):
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    xp, host = backend
    cell = ((0, 0), (1, 1), (2, 0))
    profile = PeriodicProfile(cell, 3, phase_ang=0.25)
    p = xp.asarray([[20000.25, 123, 0.5], [-19999.75, 0, 0.5], [0.25, 0, 1]])
    d = xp.asarray([[1.0, 0, 0], [-1.0, 0, 0], [1.0, 0, 0]])
    lo, hi = profile.visits(p, d, 5, xp=xp)
    np.testing.assert_array_equal(host(lo)[:, :3], [[0, 1.5, 3.5]] * 2 + [[0, 0, 0]])
    np.testing.assert_array_equal(host(hi)[:, :3], [[0.5, 2.5, 4.5]] * 2 + [[5, 0, 0]])
    assert not host(hi)[:, 3:].any()
    bounded = PeriodicProfile(cell, 3, phase_ang=0.25, width_ang=5, height_ang=2)
    p = xp.asarray([[-3.0, 0, 0.5], [0.25, 0, 2], [0.25, 3, 2]])
    d = xp.asarray([[1.0, 0, 0], [0.0, 1, 0], [1.0, 0, 0]])
    lo, hi = bounded.visits(p, d, 8, xp=xp)
    np.testing.assert_array_equal(host(lo)[0, :3], [0.75, 2.75, 4.75])
    np.testing.assert_array_equal(host(hi)[0, :3], [1.75, 3.75, 5.5])
    np.testing.assert_array_equal(host(hi)[1:, 0], [1, 0])


def test_periodic_legacy_flights(backend):
    from pyrite.montecarlo.groove import (
        blazed_groove_spec,
        entry_points,
        escape_distance_ang,
        first_surface_event,
    )
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    xp, host = backend
    case = dict(
        tilt_deg=35,
        tilt_azim_deg=180,
        theta_obs_rad=np.pi / 2,
        thickness_ang=40000,
        groove_spacing_ang=20000,
    )
    profile = PeriodicProfile.from_case(case)
    angle = np.deg2rad(35)
    spec = blazed_groove_spec(20000, np.pi / 2, angle, np.pi)
    s, c = np.sin(angle), np.cos(angle)
    x = np.linspace(-37923, 41721, 127)
    origins = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    for direction, z, expected in [
        ([s, 0, c], 0, entry_points(x, spec)[1] / c),
        ([c, 0, -s], 20000, escape_distance_ang(x, 20000, spec)),
    ]:
        lo, hi = profile.visits(
            xp.asarray(origins + [0, 0, z]),
            xp.asarray(np.tile(direction, (len(x), 1))),
            60000,
            xp=xp,
        )
        assert not host(hi)[:, 1:].any()
        np.testing.assert_allclose(
            host(lo if z == 0 else hi)[:, 0], expected, atol=1e-9, rtol=1e-13
        )
    for sign in (-1, 1):
        p, d = [0.0, 0, 3000], [float(sign), 0, 0]
        lo, hi = profile.visits(xp.asarray([p]), xp.asarray([d]), 50000, xp=xp)
        for transition, value in [("exit", host(hi)[0, 0]), ("entry", host(lo)[0, 1])]:
            assert value == pytest.approx(
                first_surface_event(p, d, spec, transition), abs=1e-9, rel=1e-13
            )


def test_periodic_flat_limit_and_refusals():
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    cell = ((0, 0), (1, 0))
    flat = PeriodicProfile(cell, 3)
    p = np.array([[0.0, 0, 1], [0.0, 0, 0], [0.0, 0, 3]])
    d = np.array([[1.0, 0, 0], [0.0, 0, 1], [0.0, 0, -1]])
    lo, hi = flat.visits(p, d, 40)
    np.testing.assert_array_equal((hi - lo).sum(axis=1), [40, 3, 3])
    assert not hi[:, 1:].any()
    with pytest.raises(ValueError, match="period"):
        PeriodicProfile(((0, 0), (1, 1)), 3)
    with pytest.raises(ValueError, match="footprint"):
        PeriodicProfile(cell, 3, width_ang=1)
    with pytest.raises(ValueError, match="flight"):
        flat.visits(p, d, np.inf)
    with pytest.raises(ValueError, match="batch"):
        flat.visits(p, d, 1e9)


@pytest.mark.parametrize("irregular", [False, True], ids=["periodic", "irregular"])
def test_periodic_seeded_chunk_replay(backend, monkeypatch, irregular):
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile, profile_visits

    xp, host = backend

    def rates(composition, energies):
        return np.tile([0.25, 0.75, 0.0, 0.0, 0.0], (len(energies), 1))

    monkeypatch.setattr(nav, "_coefficients", rates)
    profile = PeriodicProfile(((0, 0), (1, 1), (2, 0)), 3)
    draws = np.random.default_rng(2111).random((31, 2))

    # Exercise the final short visit and a miss even if the random batch misses them.
    draws[:2, 0] = -np.expm1([-2.375, -3.0])

    def replay(u):
        p = xp.tile(xp.asarray([0.0, 0.0, 0.5]), (len(u), 1))
        d = xp.tile(xp.asarray([1.0, 0.0, 0.0]), (len(u), 1))
        if irregular:
            knots = ((0, 0), (1, 1), (3, 0), (6, 2), (7, 0))
            lo, hi = profile_visits(p, d, knots, 2, 3, xp=xp)
        else:
            lo, hi = profile.visits(p, d, 4, xp=xp)
        return nav._interval_first_interactions(
            lo, hi, [[("C", 1.0)]], np.full(len(u), 1e5), u, xp=xp, visit_regions=[0] * lo.shape[1]
        )

    whole = replay(draws)
    parts = [replay(draws[i : i + 7]) for i in range(0, len(draws), 7)]
    for name, result in whole.items():
        np.testing.assert_array_equal(
            host(result), np.concatenate([host(part[name]) for part in parts])
        )
    tau = -np.log1p(-draws[:, 0])
    # At z=0.5 the irregular chords are [0,.5], [2,3.75], [6.75,7].
    if irregular:
        depth = 2.5
        gaps = 1.5 * (tau >= 0.5) + 3.0 * (tau >= 2.25)
    else:
        depth = 2.0
        gaps = (tau >= 0.5).astype(float) + (tau >= 1.5)
    expected = np.where(tau < depth, tau + gaps, np.inf)
    np.testing.assert_allclose(host(whole["distance_ang"]), expected, rtol=1e-14)
    np.testing.assert_array_equal(
        host(whole["channel"]), np.where(tau < depth, draws[:, 1] >= 0.25, -1)
    )


def test_periodic_apex_parallel_beam():
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    for degrees in range(5, 86):
        angle = np.deg2rad(degrees)
        profile = PeriodicProfile.from_case(
            dict(
                tilt_deg=degrees,
                tilt_azim_deg=180,
                theta_obs_rad=np.pi / 2,
                thickness_ang=40000,
                groove_spacing_ang=20000,
            )
        )
        # entry_points(0) is the apex. A resolved shallower ray starts in vacuum.
        angles = np.array([angle, angle + 1e-9])
        directions = np.column_stack((np.sin(angles), np.zeros(2), np.cos(angles)))
        lo, hi = profile.visits(np.zeros((2, 3)), directions, 100000)
        assert lo[0, 0] == 0 and hi[0, 0] > 0
        assert lo[1, 0] > 0


def test_periodic_collinear_entry_after_vacuum(backend):
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    xp, host = backend
    profile = PeriodicProfile(((0, 0), (1, 1), (2, 0)), 2)
    # The ray reaches the repeated apex after 7√2 Å. Clipping horizontal
    # and vertical coordinates separately can round one below the apex.
    # A parallel ray displaced into vacuum must stay outside the facet.
    for sign in (-1, 1):
        p = xp.asarray([[-7 * sign, 0, -7.0], [-7 * sign, 0, -7.0 - 2**-36]])
        d = xp.asarray([[sign, 0.0, 1.0]] * 2) / np.sqrt(2)
        lo, hi = profile.visits(p, d, 8 * np.sqrt(2), xp=xp)
        np.testing.assert_allclose(
            [host(lo)[0, 0], host(hi)[0, 0]],
            np.array([7, 8]) * np.sqrt(2),
            rtol=4 * np.finfo(float).eps,
            atol=0,
        )
        assert not host(hi)[0, 1:].any()
        assert not host(hi)[1].any()
