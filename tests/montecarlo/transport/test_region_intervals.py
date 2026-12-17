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
                first_surface_event(np.asarray(p), np.asarray(d), spec, transition),
                abs=1e-9,
                rel=1e-13,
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


@pytest.mark.parametrize("pitch", [None, 2000.0])
def test_resolved_slab_visits_and_kernel_arguments(backend, pitch):
    from pyrite.montecarlo.groove import SlabGeometry, blazed_groove_spec

    xp, host = backend
    case = dict(
        theta_obs_rad=np.pi / 2,
        tilt_deg=35.0,
        tilt_azim_deg=180.0,
        thickness_ang=40000.0,
        groove_spacing_ang=pitch,
        crystal_width_mm=2.0,
        crystal_height_mm=1.0,
    )
    slab = SlabGeometry.from_case(case)
    angles = np.pi / 2, np.deg2rad(35.0), np.pi
    expected = None if pitch is None else blazed_groove_spec(pitch, *angles)
    assert slab.transport_kwargs() == dict(
        crystal_width_mm=2.0,
        crystal_height_mm=1.0,
        tilt_polar_rad=angles[1],
        tilt_azim_rad=angles[2],
        groove=expected,
    )
    # Far outside a preview. Work below the relief and limit a flight
    # before an entrance, through a side, along a face and at the back.
    p = xp.asarray(
        [
            [1e7 - 25, 0.0, 20000.0],
            [0.0, -5e6, 20000.0],
            [0.0, 5e6, 20000.0],
            [1e7 + 100, 0.0, 20000.0],
            [0.0, 0.0, 40000.0],
        ]
    )
    d = xp.asarray([[1.0, 0.0, 0.0]] * 3 + [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    lo, hi = slab.visits(p, d, 100.0, xp=xp)
    np.testing.assert_array_equal(host(lo), np.zeros(lo.shape))
    np.testing.assert_array_equal(host(hi).sum(axis=1), [25.0, 100.0, 0.0, 0.0, 100.0])
    if pitch is None:
        case.update(crystal_width_mm=None, crystal_height_mm=None)
        infinite = SlabGeometry.from_case(case)
        lo, hi = infinite.visits(p, d, 1e9, xp=xp)
        np.testing.assert_array_equal(host(hi - lo).ravel(), [1e9] * 4 + [40000.0])


@pytest.mark.parametrize("sign", [-1, 1])
def test_slab_reentry_before_budget(backend, sign):
    from pyrite.montecarlo.groove import SlabGeometry

    xp, host = backend
    case = dict(
        theta_obs_rad=np.pi / 2,
        tilt_deg=45.0,
        tilt_azim_deg=180.0,
        thickness_ang=10.0,
        crystal_width_mm=2e-6,
        crystal_height_mm=1e-6,
    )
    origin = xp.asarray([[-12.0 * sign, 0.0, 2.0]])
    direction = xp.asarray([[float(sign), 0.0, 0.0]])
    for pitch, expected in [(None, [[2, 19]]), (8.0, [[2, 6], [10, 14], [18, 19]])]:
        slab = SlabGeometry.from_case(dict(case, groove_spacing_ang=pitch))
        lo, hi = slab.visits(origin, direction, 19.0, xp=xp)
        pairs = np.column_stack((host(lo)[0], host(hi)[0]))
        np.testing.assert_allclose(
            pairs[pairs[:, 1] > 0], expected, rtol=0, atol=32 * np.finfo(float).eps * 19
        )


@pytest.mark.slow
@pytest.mark.parametrize("pitch", [None, 2000.0])
@pytest.mark.parametrize("finite", [False, True])
def test_slab_visits_replay_production_flights(backend, pitch, finite):
    """Replay real seed-23 material steps and repeated vacuum legs in Å."""
    from pyrite.campaign.geometry import crystal_params
    from pyrite.geometry import BlazedGrooves, Slab
    from pyrite.montecarlo.runner._case_geometry import _case_slab
    from pyrite.montecarlo.transport import _simulate_trajectories
    from pyrite.units import ureg
    from tests.montecarlo.runner.test_block_transport import _grooved_kw

    xp, host = backend
    options = _grooved_kw() | {"seed": 23, "radiative_model": "uncoupled"}
    footprint = dict(crystal_width_mm=0.002, crystal_height_mm=0.001) if finite else {}
    options.update(footprint)
    if pitch is None:
        options["groove"] = None
    rows = _simulate_trajectories(Ne=40, **options)
    # Replay independent legacy kernel inputs through the authored target and runner.
    target = Slab(
        "silicon",
        thickness_ang=50000,
        tilt_deg=45,
        tilt_azim_deg=180,
        entrance_face=None if pitch is None else BlazedGrooves(pitch),
        width=2 * ureg.um if finite else None,
        height=1 * ureg.um if finite else None,
    )
    cp = crystal_params("silicon")
    (point,) = target.lower(cp, name_stem="silicon", beam_uvw=cp["beam_uvw"])
    case = dict(point.case_keys(), theta_obs_rad=np.pi / 2, E_grid=(500.0, 2000.0, 10.0))
    _, _, slab = _case_slab(case)
    assert slab.thickness_ang == options["thickness_ang"]
    assert all(options.get(k) == v for k, v in slab.transport_kwargs().items())
    np.testing.assert_array_equal(slab.directions()[0], options["beam_dir"])

    def material(start, direction, length):
        lo, hi = slab.visits(
            xp.asarray(start), xp.asarray(direction), float(length.max()) + 1, xp=xp
        )
        return np.maximum(0, np.minimum(host(hi), length[:, None]) - host(lo)).sum(axis=1)

    # Reconstructing a boundary from the midpoint involves subtraction
    # at the scale of the entire trajectory. Allow 128 binary64 epsilons.
    length = rows["L_ang"]
    direction = rows["v_hat"]
    start = rows["r_mid"] - 0.5 * length[:, None] * direction
    atol = 128 * np.finfo(float).eps * max(abs(start).max(), slab.thickness_ang)
    np.testing.assert_allclose(material(start, direction, length), length, rtol=0, atol=atol)
    if finite:
        end = rows["r_mid"] + 0.5 * length[:, None] * direction
        sides = abs(abs(end[:, :2]) - [1e4, 5e3]) <= atol
        assert sides.any(axis=0).all()
        hit = sides.any(axis=1)
        # An outward ray cannot return through a convex lateral boundary.
        np.testing.assert_allclose(
            material(end[hit], direction[hit], np.ones(hit.sum())), 0, rtol=0, atol=atol
        )
    if pitch is not None:
        assert np.bincount(rows["vacuum_elec_id"]).max(initial=0) >= (1 if finite else 2)
        start = rows["vacuum_start_ang"]
        step = rows["vacuum_end_ang"] - start
        length = np.linalg.norm(step, axis=1)
        direction = step / length[:, None]
        np.testing.assert_allclose(material(start, direction, length), 0, rtol=0, atol=atol)
        # A miss would also give zero. Require the first Å after re-entry.
        np.testing.assert_allclose(material(start, direction, length + 1), 1, rtol=0, atol=atol)


def test_common_first_flight_across_geometry_routes(backend, tmp_path):
    """One aluminum chord through five distinct shapes, sharing draws and rates."""
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.groove import SlabGeometry
    from pyrite.montecarlo.transport.profile_navigation import profile_visits
    from tests.campaign.test_mesh_navigation import _cube, _snapshot

    xp, host = backend
    plate = Placement(
        "plate",
        CSG("intersection", Box((1, 4, 2)), Box((3, 2, 2))),
        PlanarPose((0, 0, 1)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    boolean = prepare_photon_geometry(Assembly((plate,)), catalog=CATALOG)
    mesh = _snapshot(tmp_path, _cube() * [0.5, 1, 1] + [0, 0, 1])
    imported = prepare_photon_geometry(stl=mesh, catalog=CATALOG)
    # At z=0.5 mm both entrance profiles cut x at ±0.5 mm. A ray
    # from either side sees [0.5,1.5] mm or misses outside the y band.
    sign = np.tile([1.0, -1.0, 1.0, -1.0], 12)
    y = np.tile([0.125, -0.125, 1.25, 0.25], 12)
    p = np.column_stack((-sign, y, np.full_like(y, 0.5))) * 1e7
    d = np.column_stack((sign, np.zeros((len(y), 2))))
    u = np.random.default_rng(2111).random((len(y), 2))
    energy = np.full(len(y), 30000.0)
    ref = imported.first_interactions(p, d, energy, u)
    hit = np.isfinite(ref["distance_ang"])
    assert hit.any() and not hit[y > 1].any() and not hit[y < 1].all()

    def compare(actual):
        for key, expected in ref.items():
            if key == "distance_ang":
                np.testing.assert_allclose(actual[key], expected, rtol=64 * np.finfo(float).eps)
            else:
                np.testing.assert_array_equal(actual[key], expected)

    compare(boolean.first_interactions(p, d, energy, u))
    p, d = xp.asarray(p), xp.asarray(d)

    def score(lo, hi):
        assert isinstance(lo, xp.ndarray) and isinstance(hi, xp.ndarray)
        # Each hit is a single coalesced visit. Allow roundoff in the
        # trigonometric blaze construction and the facet interpolation.
        for ends, distance in ((lo, 0.5e7), (hi, 1.5e7)):
            np.testing.assert_allclose(
                host(ends.sum(axis=1)), np.where(y < 1, distance, 0), rtol=64 * np.finfo(float).eps
            )
        actual = nav._interval_first_interactions(
            lo, hi, imported._validate(), energy, u, xp=xp, visit_regions=[0] * lo.shape[1]
        )
        compare({key: host(value) for key, value in actual.items()})

    for pitch, width in [(None, 1), (2e7, 2)]:
        slab = SlabGeometry.from_case(
            dict(
                theta_obs_rad=np.pi / 2,
                tilt_deg=45,
                tilt_azim_deg=180,
                thickness_ang=2e7,
                groove_spacing_ang=pitch,
                crystal_width_mm=width,
                crystal_height_mm=2,
            )
        )
        score(*slab.visits(p, d, 2e7, xp=xp))
    knots = np.array([(-1, 1), (0, 0), (0.25, 0.375), (0.75, 0.625), (1, 1)]) * 1e7
    score(*profile_visits(p, d, knots, 2e7, 2e7, xp=xp))
    from pyrite.montecarlo.transport._assembly_intervals import assembly_intervals

    # Compare the original planes and Boolean expression as well as
    # their independent rectangular reductions.
    for geometry in (boolean, imported):
        lo, hi, indices = assembly_intervals(geometry, p, d, xp=xp)
        assert set(indices) == {0}
        score(lo, hi)
        boxes, owners = geometry._charged_layout((), None, None, "cpu")
        assert owners == (0,)
        score(*nav._box_intervals(p, d, boxes, xp=xp))


def test_long_slab_flight_projection(backend):
    """Only reachable x periods matter, including travel before side entry."""
    from pyrite.montecarlo.groove import SlabGeometry

    xp, host = backend
    case = dict(
        theta_obs_rad=np.pi / 2,
        tilt_deg=45.0,
        tilt_azim_deg=180.0,
        thickness_ang=10.0,
        groove_spacing_ang=8.0,
        crystal_width_mm=2e-6,
        crystal_height_mm=1e-6,
    )
    slab = SlabGeometry.from_case(case)
    p = xp.asarray([[-100, 0, 2], [100, 0, 2], [1, 0, -1], [-2e10, 0, 2]], dtype=float)
    d = xp.asarray([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
    lo, hi = slab.visits(p, d, 1e10, xp=xp)
    for i, expected in enumerate([[[90, 94], [98, 102], [106, 110]]] * 2 + [[[2, 11]], []]):
        visits = np.column_stack((host(lo)[i], host(hi)[i]))
        np.testing.assert_allclose(
            visits[visits[:, 1] > 0],
            np.reshape(expected, (-1, 2)),
            atol=32 * np.finfo(float).eps * 110,
            rtol=0,
        )

    # Unbounded near-axial flight traverses four pitches in x.
    del case["crystal_width_mm"], case["crystal_height_mm"]
    slab = SlabGeometry.from_case(case)
    dx = 32 / 1e10
    d = xp.asarray([[dx, np.sqrt(1 - dx**2), 0]])
    lo, hi = slab.visits(xp.asarray([[0.0, 0.0, 2.0]]), d, 1e10, xp=xp)
    visits = np.column_stack((host(lo)[0], host(hi)[0])) * dx
    np.testing.assert_allclose(
        visits[visits[:, 1] > 0],
        [[0, 2], [6, 10], [14, 18], [22, 26], [30, 32]],
        atol=32 * np.finfo(float).eps * 32,
        rtol=0,
    )


def test_long_blaze_depth_envelope(backend):
    """A long vacuum tail after the last possible z exit adds no periods."""
    from pyrite.montecarlo.groove import SlabGeometry

    xp, host = backend
    slab = SlabGeometry.from_case(
        dict(
            theta_obs_rad=np.pi / 2,
            tilt_deg=45.0,
            tilt_azim_deg=180.0,
            thickness_ang=10.0,
            groove_spacing_ang=8.0,
        )
    )
    p = xp.asarray([[0, 0, -8], [0, 0, 18], [0, 0, 10], [0, 0, -1]], dtype=float)
    d = xp.asarray([[0.6, 0, 0.8], [-0.6, 0, -0.8], [1, 0, 0], [1, 0, 0]])
    # A 24 Å flight covers the full slab in both directions. Horizontal
    # flights above the entrance and on the excluded back never enter.
    for budget in (24.0, 1e10):
        lo, hi = slab.visits(p, d, budget, xp=xp)
        for i, expected in enumerate([[[80 / 7, 22.5]], [[10, 130 / 7]], [], []]):
            visits = np.column_stack((host(lo)[i], host(hi)[i]))
            np.testing.assert_allclose(
                visits[visits[:, 1] > 0],
                np.reshape(expected, (-1, 2)),
                atol=32 * np.finfo(float).eps * 24,
                rtol=0,
            )


@pytest.mark.parametrize("shell", ["ring", "tetra"])
def test_array_assembly_first_flight(backend, tmp_path, shell):
    """Interleave actual STL and cut-box visits. Neither reduces to one box."""
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport._assembly_intervals import assembly_intervals
    from tests.campaign.test_mesh_navigation import _ring, _snapshot
    from tests.campaign.test_stl import _TETRA

    xp, host = backend
    plate = Placement(
        "slots",
        CSG("difference", Box((4, 4, 2)), Box((2, 2, 4))),
        PlanarPose((0, 6, 0)),
        SubstanceRef("medium", "aluminum"),
        "transport",
    )
    snapshot = _snapshot(tmp_path, _ring(6) if shell == "ring" else _TETRA)
    geometry = prepare_photon_geometry(Assembly((plate,)), stl=snapshot, catalog=CATALOG)
    rng = np.random.default_rng(2111)
    n = 128
    sign = np.tile([1.0, -1.0], n // 2)
    p = (
        np.column_stack((rng.uniform(0.05, 0.35, n), 3 - 7 * sign, rng.uniform(0.05, 0.35, n)))
        * 1e7
    )
    d = np.column_stack((np.zeros(n), sign, np.zeros(n)))
    d[::3, 0] = 0.0125
    d[::3, 2] = -0.005
    d /= np.linalg.norm(d, axis=1)[:, None]
    u = rng.random((n, 2))
    energy = np.full(n, 30000.0)
    ref = geometry.first_interactions(p, d, energy, u)
    assert set(ref["layer"]) == {-1, 0, 1}
    for block in (31, n):
        for i in range(0, n, block):
            sl = slice(i, i + block)
            lo, hi, owners = assembly_intervals(
                geometry, xp.asarray(p[sl]), xp.asarray(d[sl]), xp=xp
            )
            assert isinstance(lo, xp.ndarray) and isinstance(hi, xp.ndarray)
            for j, v in enumerate(geometry._volumes):
                mask = np.asarray(owners) == j
                starts, ends = host(lo)[:, mask], host(hi)[:, mask]
                for origin, ray, a, b in zip(p[sl], d[sl], starts, ends, strict=True):
                    expected = np.array(list(v.visits_mm(origin / 1e7, ray)), dtype=float) * 1e7
                    np.testing.assert_allclose(
                        np.column_stack((a, b))[b > a], expected, rtol=64 * np.finfo(float).eps
                    )
            result = nav._interval_first_interactions(
                lo, hi, geometry._validate(), energy[sl], u[sl], xp=xp, visit_regions=owners
            )
            for key, values in result.items():
                if key == "distance_ang":
                    np.testing.assert_allclose(
                        host(values), ref[key][sl], rtol=64 * np.finfo(float).eps
                    )
                else:
                    np.testing.assert_array_equal(host(values), ref[key][sl])


def test_array_mesh_boundary(backend, tmp_path):
    """Transverse structural zero, coplanar launch and cancellation on a sloped face."""
    from pyrite.geometry import prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.transport._assembly_intervals import assembly_intervals
    from tests.campaign.test_mesh_navigation import _snapshot
    from tests.campaign.test_stl import _TETRA

    xp, host = backend
    geometry = prepare_photon_geometry(stl=_snapshot(tmp_path, _TETRA), catalog=CATALOG)
    p = np.array([[0, 0.5, 0.75]] * 2) * 1e7
    d = np.array([[1, 0, 0], [-1, 0, 0]])
    lo, hi, owners = assembly_intervals(geometry, p, d, xp=xp)
    assert owners == [0]
    np.testing.assert_array_equal(host(lo), [[0], [0]])
    np.testing.assert_array_equal(host(hi), [[5e6], [0]])
    with pytest.raises(ValueError, match="unresolved mesh plane"):
        assembly_intervals(geometry, p[:1], [[0, 1, 0]], xp=xp)

    # 6x + 3y + 2z = 6 exactly in mm. Rounding to Å can
    # manufacture an outward chord or drop the inward entry.
    x = 2.0**-37
    point = np.array([[x, 0.5, 2.25 - 3 * x]]) * 1e7
    for ray in d:
        with pytest.raises(ValueError, match="unresolved mesh plane"):
            assembly_intervals(geometry, point, ray[None], xp=xp)


def test_array_assembly_ties(backend):
    """Simultaneous entry and exit have no ordering or midpoint ambiguity."""
    from pyrite.montecarlo.transport._assembly_intervals import _coalesce
    from pyrite.montecarlo.transport._boolean import _DIFFERENCE, _UNION, Program

    xp, host = backend
    adjacent = np.nextafter(2.0, np.inf)
    a = xp.asarray([[1, 2], [0, 0], [1, adjacent]], dtype=float)
    b = xp.asarray([[2, 3], [3, 3], [2, 4]], dtype=float)
    for op, expected in (
        (_UNION, [[[1, 3], [0, 0]], [[0, 3], [0, 0]], [[1, 2], [adjacent, 4]]]),
        (_DIFFERENCE, [[[1, 2], [0, 0]], [[0, 0], [0, 0]], [[1, 2], [0, 0]]]),
    ):
        program = Program((0, 1), (0, 1, op))
        start, end = _coalesce(a, b, program.evaluate, xp)
        np.testing.assert_array_equal(np.stack((host(start), host(end)), axis=-1), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_distant_blaze_footprint(backend, dtype):
    """Vacuum before side entry does not expand a finite target."""
    from dataclasses import replace

    from pyrite.montecarlo.groove import SlabGeometry
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    xp, host = backend
    slab = SlabGeometry.from_case(
        dict(
            theta_obs_rad=np.pi / 2,
            tilt_deg=45,
            tilt_azim_deg=180,
            thickness_ang=10.0,
            groove_spacing_ang=8.0,
            crystal_width_mm=2e-6,
            crystal_height_mm=1e-6,
        )
    )
    distance = 2.0**32
    p = xp.asarray(
        [[-distance, -5, 2], [distance, 0, 2], [-distance, 5, 2], [0, 0, -2]], dtype=dtype
    )
    d = xp.asarray([[1, 0, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype)
    shifted = replace(PeriodicProfile.from_slab(slab), phase_ang=-7.0)
    for geometry, spans in (
        (replace(slab, groove=None), [[[-10, 9]], [[-10, 9]], [], [[2, 12]]]),
        (slab, [[[-10, -6], [-2, 2], [6, 9]], [[-10, -6], [-2, 2], [6, 9]], [], [[2, 12]]]),
        (shifted, [[[-9, -5], [-1, 3], [7, 9]], [[-10, -7], [-3, 1], [5, 9]], [], [[3, 12]]]),
    ):
        lo, hi = geometry.visits(p, d, distance + 9, xp=xp)
        assert lo.shape[1] < 32
        for i, expected in enumerate(spans):
            visits = np.column_stack((host(lo)[i], host(hi)[i]))
            visits = visits[visits[:, 1] > 0]
            if i < 3:
                visits -= distance
            np.testing.assert_allclose(
                visits,
                np.reshape(expected, (-1, 2)),
                rtol=0,
                atol=2 * np.spacing(distance) if i < 3 else 1e-13,
            )


def test_distant_blaze_phase_batching(backend):
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    xp, host = backend
    p = xp.asarray([[2.0, 0, -2], [-(2.0**32), 0, 2]])
    d = xp.asarray([[0.0, 0, 1], [1, 0, 0]])
    # A phase of 2**60 is an integer number of periods. Subtracting
    # before reducing it erases the first ray's 2 Å transverse offset.
    profile = PeriodicProfile(((0.0, 0.0), (4.0, 4.0), (8.0, 0.0)), 10.0, 2.0**60, 20.0, 10.0)
    for count in (1, 2):
        lo, hi = profile.visits(p[:count], d[:count], 2.0**33, xp=xp)
        np.testing.assert_array_equal([host(lo)[0, 0], host(hi)[0, 0]], [4, 12])


@pytest.mark.parametrize(
    "backend", ["cpu", pytest.param("cuda", marks=pytest.mark.slow)], indirect=True
)
def test_assembly_queue_replay(backend):
    from checks.assembly_traversal import planar_queue

    xp, host = backend
    report = planar_queue(xp, host, 64, 1)
    assert report["first_queue_s"].keys() == report["queue_s"].keys()
    assert all(t > 0 for t in report["first_queue_s"].values())
    assert report["interactions"] > 0
    assert sum(report["tally"]) > 0


def test_distant_blaze_depth_entry(backend):
    """Long vacuum before the depth band must not consume the facet budget."""
    from pyrite.montecarlo.groove import SlabGeometry

    xp, host = backend
    slab = SlabGeometry.from_case(
        dict(
            theta_obs_rad=np.pi / 2,
            tilt_deg=45,
            tilt_azim_deg=180,
            thickness_ang=10.0,
            groove_spacing_ang=8.0,
        )
    )
    # Prepend an integer number of pitches in either direction to
    # test_long_blaze_depth_envelope. Retain a nearby ray in the batch.
    offset = 5.0 * 2**26
    dz = 0.8 * offset
    p = xp.asarray([[0.0, 0, -8 - dz], [0, 0, 18 + dz], [0, 0, -8], [0, 0, 18 + dz]])
    d = xp.asarray([[0.6, 0, 0.8], [-0.6, 0, -0.8], [0.6, 0, 0.8], [0.6, 0, 0.8]])
    for budget in (16.0, 24.0):
        lo, hi = slab.visits(p, d, offset + budget, xp=xp)
        assert lo.shape[1] < 32
        for i, (a, b) in enumerate(
            ((80 / 7, min(22.5, budget)), (10, min(130 / 7, budget)), (80 / 7, 22.5))
        ):
            visits = np.column_stack((host(lo)[i], host(hi)[i]))
            np.testing.assert_allclose(
                visits[visits[:, 1] > 0] - (offset if i < 2 else 0),
                [[a, b]],
                rtol=0,
                atol=2 * np.spacing(offset) if i < 2 else 1e-13,
            )
        assert not host(hi)[3].any()
    with pytest.raises(ValueError, match="periodic batch too large"):
        slab.visits(xp.asarray([[0.0, 0, 2]]), xp.asarray([[1.0, 0, 0]]), offset, xp=xp)


def test_distant_collinear_depth_entry(backend):
    """A distant row cannot change ownership of a coincident rising facet."""
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    xp, host = backend
    profile = PeriodicProfile(((0, 0), (1, 1), (2, 0)), 2)
    for dtype in (np.float32, np.float64):
        p = xp.asarray([[-47, 0, -47], [-47 * 2**20, 0, -47 * 2**20]], dtype=dtype)
        d = xp.asarray([[1, 0, 1], [1, 0, 1]], dtype=float) / np.sqrt(2.0)
        for n in (1, 2):
            lo, hi = profile.visits(p[:n], d[:n], 2.0**31, xp=xp)
            expected = -host(p[:n, 0]).astype(float)
            np.testing.assert_allclose(
                host(lo)[:, 0], expected * np.sqrt(2), rtol=4 * np.finfo(float).eps
            )
            np.testing.assert_allclose(
                host(hi)[:, 0], (expected + 2) * np.sqrt(2), rtol=4 * np.finfo(float).eps
            )


def test_distant_depth_phase_and_resolution(backend):
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile, _restore_clock

    xp, host = backend
    profile = PeriodicProfile(((0, 0), (2, 2), (4, 0)), 4, phase_ang=1)
    # At band entry x mod 4 is zero. The falling facet z = 1 - x
    # meets z = x at x = 0.5, then the rising facet stays below the ray.
    depth = 2.0**28
    d = xp.asarray([[1.0, 0, 1.0]]) / np.sqrt(2)
    lo, hi = profile.visits(xp.asarray([[0.0, 0, -depth]]), d, 2 * depth, xp=xp)
    np.testing.assert_allclose(
        [host(lo)[0, 0], host(hi)[0, 0]],
        np.array([depth + 0.5, depth + 4]) * np.sqrt(2),
        rtol=4 * np.finfo(float).eps,
    )
    with pytest.raises(ValueError, match="unresolved periodic displacement"):
        profile.visits(xp.asarray([[0.0, 0, -(2.0**52)]]), d, 2.0**53, xp=xp)
    for start, end in (([0], [0.25]), ([0, 2.25], [2, 4])):
        with pytest.raises(ValueError, match="unresolved periodic visit"):
            _restore_clock(xp.asarray([start]), xp.asarray([end]), xp.asarray([[2.0**52]]), xp)


@pytest.mark.parametrize(("stack", "energy"), [("light-stack", 30000), ("heavy-stack", 100000)])
def test_staggered_queue(stack, energy):
    from checks.assembly_traversal import planar_queue

    report = planar_queue(np, np.asarray, 256, 0, element=stack)
    assert report["energy_eV"] == energy
    assert len(report["layer_counts"]) == 4
    assert min(report["layer_counts"]) > 0
    assert sum(report["tally"]) > 0


def test_warm_stack_threshold():
    from checks.assembly_traversal import _STACK_SIZES, _warm_threshold

    rows = [
        dict(
            n=n,
            element="light-stack",
            energy_eV=30000,
            queue_s={"batched_cpu": [2.0] * 5, "resident": [1.0] * 5},
        )
        for n in _STACK_SIZES
    ]
    assert _warm_threshold(rows) == 256
    # A single tie breaks the streak even when median speedup is 2x.
    rows[2]["queue_s"]["resident"][0] = 2.0
    assert _warm_threshold(rows) == 1024
    rows[-2]["queue_s"]["resident"][0] = 3.0
    assert _warm_threshold(rows) is None
    with pytest.raises(ValueError, match="complete"):
        _warm_threshold(rows[1:])
    rows[0]["element"] = "heavy-stack"
    with pytest.raises(ValueError, match="pool"):
        _warm_threshold(rows)


def test_stack_amortization():
    from checks.assembly_traversal import _break_even

    # First queue includes setup. A tie after three queues is insufficient.
    cpu = dict(cold_s=4, queue_s={"batched_cpu": [3] * 5})
    gpu = dict(cold_s=8, queue_s={"resident": [1] * 5})
    assert _break_even(cpu, gpu) == 4
    gpu["queue_s"]["resident"][0] = 3
    assert _break_even(cpu, gpu) is None
    gpu["queue_s"]["resident"][0] = 1
    gpu["cold_s"] = 3
    assert _break_even(cpu, gpu) == 1


def test_isolated_stack_pairing():
    from checks.assembly_traversal import _STACK_SIZES, _paired_sweep

    def sweep(arm, seconds):
        return [
            dict(
                n=n,
                seed=2114,
                element="heavy-stack",
                energy_eV=100000,
                tally=[0.25],
                layer_counts=[1, 2, 3, 4],
                cold_s=4 if n == 4096 else None,
                queue_s={arm: [seconds] * 5},
            )
            for n in reversed(_STACK_SIZES)
        ]

    cpu, gpu = sweep("batched_cpu", 2), sweep("resident", 1)
    assert _paired_sweep(cpu, gpu) == (256, 2)
    gpu[-1]["seed"] = 2113
    with pytest.raises(ValueError, match="workload"):
        _paired_sweep(cpu, gpu)
    gpu[-1]["seed"] = 2114
    gpu[-1]["layer_counts"][0] += 1
    with pytest.raises(ValueError, match="workload"):
        _paired_sweep(cpu, gpu)
    gpu[-1]["layer_counts"][0] -= 1
    gpu[0]["cold_s"] = None
    with pytest.raises(ValueError, match="cold"):
        _paired_sweep(cpu, gpu)
    gpu[0]["cold_s"] = 4
    gpu[0]["queue_s"]["resident"][0] = 3
    gpu[-1]["queue_s"]["resident"][0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _paired_sweep(cpu, gpu)


def test_recurring_stack_excludes_startup():
    from checks.assembly_traversal import _STACK_SIZES, _paired_sweep

    def sweep(arm, seconds):
        return [
            dict(
                n=n,
                seed=2117,
                element="light-stack",
                energy_eV=30000,
                tally=[0.5],
                layer_counts=[2, 3, 4, 5],
                recurring=True,
                cold_s=None,
                queue_s={arm: [seconds] * 5},
            )
            for n in reversed(_STACK_SIZES)
        ]

    cpu, gpu = sweep("batched_cpu", 2), sweep("resident", 1)
    assert _paired_sweep(cpu, gpu) == (256, None)
    gpu[2]["recurring"] = False
    with pytest.raises(ValueError, match="timing"):
        _paired_sweep(cpu, gpu)
