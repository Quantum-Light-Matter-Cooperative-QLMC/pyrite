"""Escape attenuation averaged along each segment (issue #176).

Validation: segment-escape-average
"""

import numpy as np
import pytest
from scipy.integrate import quad

from pyrite._backend import REAL, xp
from pyrite.montecarlo.groove import blazed_groove_spec, escape_distance_ang
from pyrite.montecarlo.spectrum import brem, characteristic
from pyrite.montecarlo.spectrum.segment_escape import mean_transmission, segment_escape_paths
from tests.helpers import scaled_rtol

MU_INV_ANG = 1.0 / 300.0  # C K-like: attenuation length comparable to a segment
# Endpoint escape paths round at REAL, so exp(-tau) carries a relative error
# ~tau eps(REAL); the box/layer oracles below reach tau ~25.
ESCAPE_RTOL = scaled_rtol(1e-10, eps_multiple=30.0)


def _absorbing_mu(_composition, energy):
    return xp.full_like(xp.asarray(energy, dtype=REAL), MU_INV_ANG)


def _track(lengths, z0=0.0, direction=(0.0, 0.0, 1.0)):
    """One straight electron track cut into collinear segments."""
    lengths = np.asarray(lengths, dtype=float)
    v = np.asarray(direction, dtype=float)
    v = v / np.linalg.norm(v)
    s_mid = np.cumsum(lengths) - 0.5 * lengths
    return {
        "r_mid": np.column_stack(
            (s_mid * v[0], s_mid * v[1], z0 + s_mid * v[2]),
        ),
        "v_hat": np.tile(v, (lengths.size, 1)),
        "L_ang": lengths,
        "E_keV": np.full(lengths.size, 30.0),
        "elec_id": np.zeros(lengths.size, dtype=int),
        "layer": np.zeros(lengths.size, dtype=int),
        "Ne": 1,
    }


def _spectrum(segments, thickness, **kwargs):
    segments = {**segments, "thickness_ang": thickness}
    return characteristic.mc_characteristic_spectrum(
        segments,
        np.arange(250.0, 291.0, 1.0),
        composition=[("C", 0.1)],
        electron_limit=1,
        **kwargs,
    )


def test_mean_transmission_matches_quadrature_and_its_limits():
    tau0 = np.array([0.0, 0.3, 2.0, 5.0, 40.0, 1.0])
    tau1 = np.array([0.0, 0.3 + 1e-6, 0.5, 9.0, 800.0, 1.0 + 3e-5])
    reference = np.array(
        [
            quad(
                lambda s, a=a, b=b: np.exp(-(a + (b - a) * s)), 0.0, 1.0, epsabs=0.0, epsrel=1e-13
            )[0]
            for a, b in zip(tau0, tau1, strict=True)
        ]
    )

    got = mean_transmission(tau0, tau1)

    np.testing.assert_allclose(got, reference, rtol=1e-9, atol=0.0)
    assert got[0] == 1.0  # no absorption
    assert np.all(np.isfinite(got)) and np.all(got <= np.exp(-np.minimum(tau0, tau1)))
    np.testing.assert_allclose(mean_transmission(tau1, tau0), got, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("pieces", [2, 8, 32])
def test_absorbing_slab_yield_is_invariant_under_segment_splitting(monkeypatch, pieces):
    """A long segment and its collinear pieces escape identically."""
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _absorbing_mu)
    direction = (0.3, 0.0, 1.0)

    whole = _spectrum(_track([2000.0], z0=100.0, direction=direction), 3000.0)
    split = _spectrum(_track([2000.0 / pieces] * pieces, z0=100.0, direction=direction), 3000.0)

    np.testing.assert_allclose(split, whole, rtol=1e-6, atol=0.0)


def test_absorbed_yield_is_the_transparent_yield_times_the_segment_mean(monkeypatch):
    """Issue #176: the yield carries the segment mean, which exceeds the midpoint value."""
    track = _track([2000.0], z0=100.0)  # depth 100 -> 2100 A, escaping backwards
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", lambda c, e: 0.0 * _absorbing_mu(c, e))
    transparent = _spectrum(track, 3000.0).sum()
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _absorbing_mu)
    absorbed = _spectrum(track, 3000.0).sum()

    n_z = abs(np.cos(np.deg2rad(119.0)))
    tau = MU_INV_ANG / n_z * np.array([100.0, 2100.0])
    mean_factor = mean_transmission(tau[:1], tau[1:])[0]
    midpoint_factor = np.exp(-tau.mean())

    np.testing.assert_allclose(absorbed, transparent * mean_factor, rtol=1e-6)
    assert mean_factor > 2.0 * midpoint_factor


def test_layered_stack_yield_is_invariant_under_segment_splitting(monkeypatch):
    """Escape through an overlying layer keeps tau linear inside the emitter."""
    monkeypatch.setattr(characteristic, "_mu_total_inv_ang", _absorbing_mu)
    layers = [(0.0, 500.0, [("C", 0.1)]), (500.0, 4000.0, [("C", 0.1)])]
    track = dict(z0=800.0, direction=(0.2, 0.0, 1.0))

    whole = {**_track([2400.0], **track), "layer": np.array([1])}
    split = {**_track([300.0] * 8, **track), "layer": np.ones(8, dtype=int)}

    np.testing.assert_allclose(
        _spectrum(split, 4000.0, layers=layers),
        _spectrum(whole, 4000.0, layers=layers),
        rtol=1e-6,
        atol=0.0,
    )


@pytest.mark.parametrize("pieces", [1, 8, 32])
def test_bremsstrahlung_escape_is_invariant_under_segment_splitting(monkeypatch, pieces):
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _absorbing_mu)

    def spectrum(count):
        segments = _track([2000.0 / count] * count, z0=100.0)
        return brem.mc_brem_spectrum(
            {**segments, "thickness_ang": 3000.0},
            E_grid_eV=np.array([1000.0, 2000.0, 3000.0]),
            composition=[("C", 0.1)],
            cross_section_model="bethe-heitler",
        )

    whole = spectrum(1)
    split = spectrum(pieces)
    np.testing.assert_allclose(split, whole, rtol=1e-6)


@pytest.mark.parametrize("pieces", [1, 4, 20])
def test_finite_side_exit_crosses_absorber_layer_at_exact_breakpoint(pieces):
    """A thin W crossing near a box exit is resolved independently of track splitting."""
    layers = [(0.0, 10.0, [("C", 0.1)]), (10.0, 100.0, [("W", 0.1)])]
    segments = _track([10.0 / pieces] * pieces)
    segments["r_mid"][:, 0] = 4.0
    segments.update(thickness_ang=100.0, crystal_width_ang=10.0, crystal_height_ang=10.0)
    n_hat = np.array([1.0, 0.0, 0.01])
    n_hat /= np.linalg.norm(n_hat)
    mu = np.array([0.1, 10.0])

    owner, fraction, start, end = segment_escape_paths(
        segments, np.arange(pieces), n_hat, layers=layers
    )
    actual = (
        np.sum(segments["L_ang"][owner] * fraction * mean_transmission(start @ mu, end @ mu)) / 10.0
    )

    side_distance = 1.0 / n_hat[0]
    z_cross = 10.0 - n_hat[2] * side_distance

    def transmission(z):
        carbon_path = min(side_distance, max((10.0 - z) / n_hat[2], 0.0))
        return np.exp(-0.1 * carbon_path - 10.0 * (side_distance - carbon_path))

    expected = (
        quad(transmission, 0.0, z_cross, epsrel=1e-12)[0]
        + quad(transmission, z_cross, 10.0, epsrel=1e-12)[0]
    ) / 10.0
    np.testing.assert_allclose(actual, expected, rtol=ESCAPE_RTOL)
    assert np.all(np.bincount(owner, minlength=pieces) > 0)


@pytest.mark.parametrize("layered", [False, True])
def test_finite_box_track_starting_on_entrance_face_escapes_through_it(layered):
    """Every track starts on z = 0; escape back through that face starts at zero path.

    The exit distance is degenerate on that face (the compiled prism exit once
    skipped it for the far side face), so endpoints come from interior samples.
    """
    segments = _track([400.0], direction=(0.5, 0.0, 1.0))
    segments.update(thickness_ang=2000.0, crystal_width_ang=5.0e7, crystal_height_ang=5.0e7)
    n_hat = np.array([np.cos(0.05), 0.0, -np.sin(0.05)])
    layers = [(0.0, 100.0, [("C", 0.1)]), (100.0, 2000.0, [("C", 0.1)])] if layered else None
    mu = np.full(2 if layered else 1, MU_INV_ANG)

    owner, fraction, start, end = segment_escape_paths(segments, np.arange(1), n_hat, layers=layers)
    actual = np.sum(fraction * mean_transmission(start @ mu, end @ mu))

    v_z = 1.0 / np.hypot(0.5, 1.0)
    expected = (
        quad(lambda s: np.exp(-MU_INV_ANG * s * v_z / n_hat[2] * -1.0), 0.0, 400.0)[0] / 400.0
    )
    np.testing.assert_allclose(actual, expected, rtol=ESCAPE_RTOL)
    np.testing.assert_allclose(start.sum(axis=1)[owner == 0][0], 0.0, atol=1e-6)


def test_groove_escape_is_invariant_across_periodic_discontinuities():
    groove = blazed_groove_spec(100.0, np.pi / 2.0, np.pi / 4.0, np.pi)
    n_hat = np.array([np.cos(np.pi / 4.0), 0.0, -np.sin(np.pi / 4.0)])

    def average(pieces):
        segments = _track([200.0 / pieces] * pieces, z0=200.0, direction=(1.0, 0.0, 0.0))
        segments["thickness_ang"] = 1000.0
        owner, fraction, start, end = segment_escape_paths(
            segments, np.arange(pieces), n_hat, groove=groove
        )
        return (
            np.sum(
                segments["L_ang"][owner]
                * fraction
                * mean_transmission(start[:, 0] / 100.0, end[:, 0] / 100.0)
            )
            / 200.0
        )

    whole = average(1)
    split = average(16)
    x_mid = (np.arange(200_000) + 0.5) * (200.0 / 200_000)
    reference = np.mean(np.exp(-escape_distance_ang(x_mid, 200.0, groove) / 100.0))

    np.testing.assert_allclose(whole, split, rtol=1e-10)
    np.testing.assert_allclose(whole, reference, rtol=2e-4)


@pytest.mark.parametrize("tilt", [25, 45, 65])
@pytest.mark.parametrize("sign", [-1, 1])
def test_periodic_probe_recovers_one_sided_escape_pieces(tilt, sign):
    """Cross-check both scoring layouts against interior periodic ray chords."""
    from pyrite.montecarlo.spectrum.cxr._formation import expand_escape_pieces
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_pieces
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile

    angle = np.deg2rad(tilt)
    groove = blazed_groove_spec(100.0, np.pi / 2, angle, np.pi)
    n_hat = np.array([np.cos(angle), 0.0, -np.sin(angle)])
    profile = PeriodicProfile.from_case(
        dict(
            groove_spacing_ang=100.0,
            theta_obs_rad=np.pi / 2,
            tilt_deg=tilt,
            tilt_azim_deg=180,
            thickness_ang=1000.0,
        )
    )
    segments = _track([235.0, 235.0], z0=200.0, direction=(sign, 0.0, 0.0))
    segments["r_mid"][:, 0] += [-17.0, 31.0]
    segments["thickness_ang"] = 1000.0
    pieces, owner, left, right = expand_escape_pieces(segments, n_hat, groove=groove, keep_f64=True)
    frac, start, end = segment_escape_pieces(segments, n_hat, groove=groove)
    np.testing.assert_allclose(frac.sum(axis=1), 1.0, rtol=ESCAPE_RTOL)
    assert np.array_equal(np.nonzero(frac)[0], owner)
    np.testing.assert_array_equal(start[:, :, 0][frac > 0], left)
    np.testing.assert_array_equal(end[:, :, 0][frac > 0], right)

    # Never probe a discontinuity itself. The affine continuation from the
    # quarter points gives the two one-sided limits of each open piece.
    mid = pieces["r_mid_f64"]
    delta = np.asarray(pieces["v_hat"]) * np.asarray(pieces["L_ang"])[:, None] / 4
    probes = np.concatenate([mid - delta, mid + delta])
    lo, hi = profile.visits(probes, np.broadcast_to(n_hat, probes.shape), 1000.0)
    a, b = np.split((hi - lo).sum(axis=1), 2)
    np.testing.assert_allclose(left, (3 * a - b) / 2, rtol=ESCAPE_RTOL, atol=ESCAPE_RTOL)
    np.testing.assert_allclose(right, (3 * b - a) / 2, rtol=ESCAPE_RTOL, atol=ESCAPE_RTOL)


@pytest.mark.parametrize("reverse", [False, True])
def test_side_exit_crosses_vacuum_gap(reverse):
    from pyrite._backend import BACKEND
    from pyrite.montecarlo.spectrum.cxr._formation import expand_escape_pieces
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_pieces

    # Along x from -2 to 2 the exit at x=4 sweeps z=7 to z=3.
    # Reflecting about z=5 exchanges upper and lower faces.
    track = _track([4.0], z0=9.0 if reverse else 1.0, direction=(1, 0, 0))
    track["r_mid"][0, 0] = 0.0
    track.update(thickness_ang=10.0, crystal_width_ang=8.0, crystal_height_ang=8.0)
    track["t_ang"] = np.array([17.0])
    track["layer"][0] = int(reverse)
    layers = [(0, 4, ()), (5, 10, ())] if reverse else [(0, 5, ()), (6, 10, ())]
    n_hat = np.array([1, 0, -1 if reverse else 1]) / np.sqrt(2)
    pieces, owner, left, right = expand_escape_pieces(
        track, n_hat, layers=layers, keep_f64=True, xp=xp
    )
    frac, lo, hi = segment_escape_pieces(track, n_hat, layers=layers, xp=xp)
    host = BACKEND.to_cpu
    paths = np.sqrt(2) * np.array([[4, 1], [4, 0], [4, 0], [2, 0]])
    if reverse:
        paths = paths[:, ::-1]
    np.testing.assert_array_equal(host(owner), [0, 0, 0])
    np.testing.assert_allclose(host(frac)[0], [0.25, 0.25, 0.5], rtol=ESCAPE_RTOL)
    np.testing.assert_allclose(host(left), paths[:-1], rtol=ESCAPE_RTOL, atol=ESCAPE_RTOL)
    np.testing.assert_allclose(host(right), paths[1:], rtol=ESCAPE_RTOL, atol=ESCAPE_RTOL)
    np.testing.assert_array_equal(host(lo)[0], host(left))
    np.testing.assert_array_equal(host(hi)[0], host(right))
    np.testing.assert_allclose(host(pieces["r_mid_f64"])[:, 0], [-1.5, -0.5, 1])
    beta = np.sqrt(1 - (1 + 30 / 510.99895) ** -2)
    np.testing.assert_allclose(host(pieces["t_ang_f64"]), 17 + np.arange(3) / beta, rtol=1e-8)


@pytest.mark.parametrize("tilt", [0.0, 1e-40, -1e-40])
def test_prepared_box_shadow_has_two_one_sided_jumps(tilt):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import box_field_average
    from pyrite.montecarlo.spectrum.cxr._formation import expand_escape_pieces
    from pyrite.montecarlo.spectrum.segment_escape import (
        piece_mean_transmission,
        segment_escape_pieces,
    )

    si = SubstanceRef("crystal", "silicon")
    emitter = Placement("source", Box((6e-7, 4e-7, 2e-7)), PlanarPose((0, 0, 0)), si, "transport")
    # Local y controls the width in world x. Only the middle half sees the plate.
    pose = PlanarPose((0, 0, 5e-7), x_axis=(0, 1, 0))
    plate = Placement("plate", Box((6e-7, 2e-7, 4e-7)), pose, si, "transport")
    geometry = prepare_photon_geometry(Assembly((emitter, plate)), catalog=CATALOG)
    track = _track([4.0], direction=(1, 0, 0))
    track["r_mid"][:] = 0
    track["t_ang"] = np.array([17.0])
    ray = np.array([tilt, 0, 1.0])
    pieces, owner, left, right = expand_escape_pieces(
        track, ray, layers=geometry, keep_f64=True, xp=np
    )
    frac, lo, hi = segment_escape_pieces(track, ray, layers=geometry)
    np.testing.assert_array_equal(owner, [0, 0, 0])
    np.testing.assert_allclose(frac, [[0.25, 0.5, 0.25]])
    for paths in (left, right, lo[0], hi[0]):
        np.testing.assert_allclose(paths, [[1, 0], [1, 4], [1, 0]])
    mu = np.array([[[0.0, 0.0], [0.5, 0.25]]])
    mean = piece_mean_transmission(frac, lo, hi, mu)
    field = box_field_average(
        geometry, [[-2, 0, 0]], [[2, 0, 0]], ray, [[0]], [[0]], [[0.5], [0.25]], [[0], [np.pi / 4]]
    )
    # A π phase shift reverses the central half of the emitting interval.
    np.testing.assert_allclose(
        field, [[np.exp(-0.25) * (1 - np.exp(-0.5)) / 2]], rtol=0, atol=2e-14
    )
    np.testing.assert_allclose(mean, [[1, np.exp(-0.5) * (1 + np.exp(-1)) / 2]], rtol=ESCAPE_RTOL)
    np.testing.assert_allclose(pieces["r_mid_f64"][:, 0], [-1.5, 0, 1.5])
    beta = np.sqrt(1 - (1 + 30 / 510.99895) ** -2)
    np.testing.assert_allclose(pieces["t_ang_f64"], 17 + np.array([0, 1, 3]) / beta, rtol=1e-8)


@pytest.mark.parametrize("sign", [-1, 1])
def test_prepared_diamond_escape_matches_triangular_chord(sign):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum.segment_escape import (
        piece_mean_transmission,
        segment_escape_pieces,
    )

    si = SubstanceRef("crystal", "silicon")
    source = Placement("source", Box((6e-7, 4e-7, 2e-7)), PlanarPose((0, 0, 0)), si, "transport")
    pose = PlanarPose((0, 0, 4e-7), normal=(-1, 0, 1), x_axis=(1, 0, 1))
    side = np.sqrt(2) * 1e-7
    diamond = Placement("diamond", Box((side, 2e-7, side)), pose, si, "transport")
    geom = prepare_photon_geometry(Assembly((source, diamond)), catalog=CATALOG)
    track = _track([4.0], direction=(sign, 0, 0))
    track["r_mid"][:] = 0
    frac, start, end = segment_escape_pieces(track, [0, 0, 1], layers=geom)
    # |x| + |z-4| <= 1 Å gives a chord 2 max(1-|x|,0) Å.
    edges = np.r_[0, np.cumsum(frac[0])]
    chord = 2 * np.maximum(1 - np.abs(4 * edges - 2), 0)
    np.testing.assert_allclose(start[0, :, 1], chord[:-1], atol=ESCAPE_RTOL, rtol=ESCAPE_RTOL)
    np.testing.assert_allclose(end[0, :, 1], chord[1:], atol=ESCAPE_RTOL, rtol=ESCAPE_RTOL)
    score = piece_mean_transmission(frac, start, end, np.array([[[0, 0.5]]]))
    np.testing.assert_allclose(score, [[1 - 0.5 / np.e]], rtol=ESCAPE_RTOL)

    # Unequal subsegments straddle the center and have unequal piece counts.
    # Padded slots must not change the length-weighted yield.
    split = _track([0.5, 2.0, 1.5], direction=(sign, 0, 0))
    split["r_mid"][:, 0] -= sign * 2
    frac, start, end = segment_escape_pieces(split, [0, 0, 1], layers=geom)
    np.testing.assert_allclose(frac.sum(axis=1), 1, rtol=ESCAPE_RTOL)
    means = piece_mean_transmission(frac, start, end, np.tile([[[0, 0.5]]], (3, 1, 1)))
    np.testing.assert_allclose(split["L_ang"] @ means / 4, score[0], rtol=ESCAPE_RTOL)
    with pytest.raises(ValueError, match="unit direction"):
        segment_escape_pieces(split, [0, 0, 2], layers=geom)
    with pytest.raises(ValueError, match="without grooves"):
        segment_escape_pieces(split, [0, 0, 1], layers=geom, groove=object())


def test_box_field_average_agrees_with_complex_quadrature():
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import box_field_average

    si = SubstanceRef("crystal", "silicon")
    source = Placement("source", Box((6e-7, 4e-7, 2e-7)), PlanarPose((0, 0, 0)), si, "transport")
    pose = PlanarPose((0, 0, 4e-7), normal=(-1, 0, 1), x_axis=(1, 0, 1))
    side = np.sqrt(2) * 1e-7
    diamond = Placement(
        "diamond", Box((side, 2e-7, side)), pose, SubstanceRef("medium", "aluminum"), "transport"
    )
    geom = prepare_photon_geometry(Assembly((source, diamond)), catalog=CATALOG)
    mu = np.array([[0.0, 0.3], [0.0, 0.8]])
    delta = np.array([[0.0, 0.1], [0.0, -0.2]])

    # Source chord 1 Å. Diamond chord 2(1-|x|) Å for |x| <= 1.
    def score(edges):
        phase = 0.4 + edges[:, None] * np.array([0.7, 1.1])
        points = np.column_stack((edges, np.zeros((len(edges), 2))))
        rows = box_field_average(
            geom, points[:-1], points[1:], [0, 0, 1], phase[:-1], phase[1:], mu, delta
        )
        return np.abs(np.diff(edges)) @ rows / 4

    nodes, weights = np.polynomial.legendre.leggauss(24)
    expected = 0j
    for mid in (-1.5, -0.5, 0.5, 1.5):
        x = mid + nodes * 0.5
        chord = 2 * np.maximum(1 - np.abs(x), 0.0)
        expected += (
            weights
            @ np.exp(1j * (0.4 + 1.1 * x - 0.1 + 0.2 * chord) - 0.5 * (0.3 + 0.8 * chord))
            / 8
        )
    vacuum = np.exp(0.4j) * np.sin(1.4) / 1.4
    for edges in ([-2, 2], [2, -2], [-2, -1.5, 0.5, 2]):
        np.testing.assert_allclose(score(np.array(edges)), [vacuum, expected], rtol=0.0, atol=2e-14)


@pytest.mark.parametrize(
    "operation,outer,inner", [("difference", 4, 2), ("union", 4, 4), ("intersection", 0, 2)]
)
def test_boolean_escape_keeps_one_optical_column(operation, outer, inner):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import box_field_average
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_pieces

    si = SubstanceRef("crystal", "silicon")
    source = Placement("source", Box((6e-7, 4e-7, 2e-7)), PlanarPose((0, 0, 0)), si, "transport")
    # Central rays meet two disjoint 1 Å skins for difference.
    shape = CSG(
        operation,
        Box((6e-7, 4e-7, 4e-7)),
        Box((4e-7, 2e-7, 2e-7)),
        right_pose=PlanarPose((0, 0, 0), x_axis=(0, 1, 0)),
    )
    body = Placement("body", shape, PlanarPose((0, 0, 5e-7)), si, "transport")
    geom = prepare_photon_geometry(Assembly((source, body)), catalog=CATALOG)
    track = _track([4.0], direction=(1, 0, 0))
    track["r_mid"][:] = 0
    frac, lo, hi = segment_escape_pieces(track, [0, 0, 1], layers=geom)
    np.testing.assert_allclose(frac, [[0.25, 0.5, 0.25]])
    for paths in (lo, hi):
        np.testing.assert_allclose(paths[0], [[1, outer], [1, inner], [1, outer]])
    field = box_field_average(
        geom, [[-2, 0, 0]], [[2, 0, 0]], [0, 0, 1], [[0]], [[0]], [[0], [0.4]], [[0], [0.7]]
    )
    np.testing.assert_allclose(
        field, np.exp((-0.2 - 0.7j) * np.array([outer, inner])).mean(), atol=2e-14, rtol=0
    )


@pytest.mark.parametrize(
    "operation,mean", [("union", 2.5), ("intersection", 1.5), ("difference", 0.5)]
)
def test_cross_leaf_switches(operation, mean):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_pieces

    # Slab and diamond centered at z=4 Å, with chords 2 and 4-2|x|.
    pose = PlanarPose((0, 0, 0), normal=(-1, 0, 1), x_axis=(1, 0, 1))
    side = np.sqrt(2) * 2e-7
    shape = CSG(operation, Box((6e-7, 4e-7, 2e-7)), Box((side, 2e-7, side)), right_pose=pose)
    si = SubstanceRef("crystal", "silicon")
    part = Placement("body", shape, PlanarPose((0, 0, 4e-7)), si, "transport")
    geom = prepare_photon_geometry(Assembly((part,)), catalog=CATALOG)
    for sign in (-1, 1):
        track = _track([4.0], direction=(sign, 0, 0))
        track["r_mid"][:] = 0
        frac, lo, hi = segment_escape_pieces(track, [0, 0, 1], layers=geom)
        np.testing.assert_allclose((frac @ ((lo[0] + hi[0]) / 2)), mean, atol=2e-14, rtol=0)


@pytest.mark.skipif(xp is not np, reason="CPU assembly replay")
def test_assembly_piece_positions_are_batch_independent():
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Box, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import validate_cxr_assembly
    from pyrite.montecarlo.spectrum.cxr._formation import expand_escape_pieces
    from pyrite.montecarlo.spectrum.cxr._setup import SpectrumRequest

    si = SubstanceRef("crystal", "silicon")
    cube = Box((2e-7,) * 3)
    source = Placement("source", cube, PlanarPose((0, 0, 0)), si, "transport")
    screen = Placement("screen", cube, PlanarPose((0.6e-7, 0, 4e-7)), si, "transport")
    geom = prepare_photon_geometry(Assembly((source, screen)), catalog=CATALOG)
    track = _track([2.0] * 500, direction=(1, 0, 0))
    track["r_mid"][:] = 0.0
    track["layer"] = np.zeros(500, dtype=int)
    validate_cxr_assembly(SpectrumRequest(track, [], "silicon", [], coherent=True, layers=geom), np)
    pieces, _, _, _ = expand_escape_pieces(track, [0, 0, 1], layers=geom, keep_f64=True, xp=np)
    positions = pieces["r_mid_f64"][:, 0].reshape(500, 2)
    np.testing.assert_array_equal(positions, np.tile(positions[0], (500, 1)))
    np.testing.assert_allclose(positions[0], [-0.7, 0.3], rtol=0, atol=1e-15)


def test_passive_cylinder_field_tangencies():
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import (
        Assembly,
        Box,
        Cylinder,
        Placement,
        SubstanceRef,
        prepare_photon_geometry,
    )
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import box_field_average

    si = SubstanceRef("crystal", "silicon")
    source = Placement(
        "source", Box((2e-7, 10e-7, 2e-7)), PlanarPose((-6e-7, 0, 0)), si, "transport"
    )
    rod = Placement("rod", Cylinder(3e-7, 6e-7), PlanarPose((0, 0, 0)), si, "transport")
    geom = prepare_photon_geometry(Assembly((source, rod)), catalog=CATALOG)

    def score(edges):
        u = np.asarray(edges)
        points = np.column_stack((np.full(len(u), -6), -4 + 8 * u, np.zeros(len(u))))
        phase = (0.2 + 3 * u[:, None]) * np.ones(2)
        rows = box_field_average(
            geom,
            points[:-1],
            points[1:],
            [1, 0, 0],
            phase[:-1],
            phase[1:],
            [[0, 0.4], [0, 0.6]],
            [[0, -0.1], [0, 0.7]],
        )
        return np.abs(np.diff(u)) @ rows

    # #2112 independent tangent-split integral, multiplied by 1 Å of source.
    expected = (-0.013905057331605755 - 0.02183497347414243j) * np.exp(-0.2 + 0.1j)
    vacuum = np.exp(1.7j) * np.sin(1.5) / 1.5
    for edges in ([0, 1], [1, 0], [0, 0.125, 0.4, 0.91, 1]):
        np.testing.assert_allclose(score(edges), [vacuum, expected], rtol=0, atol=3e-14)

    with pytest.raises(ValueError, match="quadrature budget"):
        box_field_average(
            geom, [[-6, -4, 0]], [[-6, 4, 0]], [1, 0, 0], [[0]], [[1e5]], [[0], [0]], [[0], [1]]
        )


def test_diagonal_cylinder_shadow_translation():
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Cylinder, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import box_field_average

    rod = Placement(
        "rod",
        Cylinder(3e-7, 6e-7),
        PlanarPose((0, 0, 0)),
        SubstanceRef("crystal", "silicon"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((rod,)), catalog=CATALOG)
    # Both rows have the same signed impacts (-4, 3)/sqrt(2) Å.
    x = np.array([-10.0, -1e12])
    field = box_field_average(
        geom,
        np.column_stack((x, x - 4, x * 0)),
        np.column_stack((x, x + 3, x * 0)),
        np.array([1, 1, 0]) / np.sqrt(2),
        [[0], [0]],
        [[1], [1]],
        [[0.6]],
        [[0.7]],
    )
    np.testing.assert_allclose(field[0], field[1], atol=3e-14, rtol=0)


@pytest.mark.parametrize("shift", [0, 4, 8])
def test_multiple_cylinder_fields(shift):
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Cylinder, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import box_field_average

    # Oblique ray (4,0,3)/5 lengthens the transverse chords by 5/4.
    rods = tuple(
        Placement(
            name,
            Cylinder(3e-7, 40e-7),
            PlanarPose((x, y, 0)),
            SubstanceRef("crystal", "silicon"),
            "transport",
        )
        for name, x, y in (("first", 0, 0), ("second", 8e-7, shift * 1e-7))
    )
    geometry = prepare_photon_geometry(Assembly(rods), catalog=CATALOG)
    endpoints = [[-6, -4, 0], [-6, 4 + shift, 0]]

    def score(a, b, ray):
        return box_field_average(
            geometry,
            [a],
            [b],
            ray,
            [[0.2 * a[1]]],
            [[0.2 * b[1]]],
            [[0.6], [0.4]],
            [[0.7], [-0.1]],
        )

    # At z=20 the steeper ray reaches x=9, one Å beyond the
    # second axis. Integrate in y across both cap/side switches.
    from scipy.integrate import quad

    def clipped(y):
        a = np.sqrt(max(0, 9 - y**2))
        b = np.sqrt(max(0, 9 - (y - shift) ** 2))
        depth = (0.3 + 0.7j) * 2 * a + (0.2 - 0.1j) * (b + min(b, 1))
        return np.exp(0.2j * y - depth / 0.6)

    switches = [-3, 3, shift - 3, shift + 3, shift - np.sqrt(8), shift + np.sqrt(8)]
    integral, error = quad(
        clipped,
        -4,
        4 + shift,
        points=switches,
        complex_func=True,
        epsabs=1e-13,
        epsrel=0,
        limit=160,
    )
    assert abs(error) / (8 + shift) < 2e-14
    expected = integral / (8 + shift)
    for a, b in (endpoints, endpoints[::-1]):
        np.testing.assert_allclose(score(a, b, [0.6, 0, 0.8]), expected, atol=3e-14, rtol=0)

    if shift == 4:

        def integrand(y):
            a, b = (np.sqrt(max(0, 9 - (y - c) ** 2)) for c in (0, 4))
            return np.exp(0.2j * y - 2.5 * ((0.3 + 0.7j) * a + (0.2 - 0.1j) * b))

        expected = (
            quad(
                integrand,
                -4,
                8,
                points=[-3, 1, 3, 7],
                complex_func=True,
                epsabs=1e-13,
                epsrel=1e-13,
            )[0]
            / 12
        )
        for a, b in (endpoints, endpoints[::-1]):
            ray = [0.8, 0, 0.6]
            mid = [-6, 2, 0]
            np.testing.assert_allclose(score(a, b, ray), expected, atol=3e-14, rtol=0)
            np.testing.assert_allclose(
                (score(a, mid, ray) + score(mid, b, ray)) / 2, expected, atol=3e-14, rtol=0
            )
        return

    # Direct quadrature in y, with y-y_center = 3 cos(theta) between tangencies.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    theta = (nodes + 1) * np.pi / 2
    expected = 0j
    for center, q in [(0, 0.5 + 0.6j)] if not shift else [(0, 0.3 + 0.7j), (8, 0.2 - 0.1j)]:
        y = center + 3 * np.cos(theta)
        expected += weights @ (
            3 * np.sin(theta) * np.pi / 2 * np.exp(0.2j * y - 7.5 * q * np.sin(theta))
        )
        for a, b in ((center - 4, center - 3), (center + 3, center + 4)):
            expected += (np.exp(0.2j * b) - np.exp(0.2j * a)) / 0.2j
    for a, b in (endpoints, endpoints[::-1]):
        field = score(a, b, [0.8, 0, 0.6])
        np.testing.assert_allclose(field, [[expected / (8 + shift)]], atol=3e-14, rtol=0)


@pytest.mark.parametrize(
    ("height", "limit", "dz"),
    [
        (None, 2, 0),
        (None, 3, 0.6),
        (-2, 3, 0),
        (2, 0, 0),
        (-4.5, 3, 0.6),
        (4.5, 3, -0.6),
        (-7.25, 3, 0.6),
        (-1.75, 3, 0.6),
    ],
)
def test_cylinder_cap_crossings(height, limit, dz):
    from scipy.integrate import quad

    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Cylinder, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import (
        box_field_average,
        characteristic_transmission,
    )

    rod = Placement(
        "rod",
        Cylinder(3e-7, 4e-7),
        PlanarPose((0, 0, 0)),
        SubstanceRef("crystal", "silicon"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((rod,)), catalog=CATALOG)
    ray = [0.8 if dz else 1, 0, dz]
    switches = [-limit, limit]
    if height is None and dz:
        # z=y at the source. At the upper cap x=-(10+4y)/3.
        # Both roots of x²+y²=9 are on this same rim.
        switches.extend([(-8 + sign * 3 * np.sqrt(5)) / 5 for sign in (-1, 1)])
    elif height in (-7.25, -1.75):
        # Entry at x=1 or exit at x=-1 leaves the same shortened chord.
        switches.extend([-np.sqrt(8), np.sqrt(8)])
    elif dz:
        # At x=0 the ray has z=0. Caps cut the chord at x=±8/3.
        rim = np.sqrt(9 - (8 / 3) ** 2)
        switches.extend([-rim, rim])

    def chord(y):
        half = np.sqrt(9 - y * y) if abs(y) < limit else 0
        if not dz:
            return 2 * half
        z = y if height is None else height
        near, far = sorted((cap - z) / dz for cap in (-2, 2))
        return max(0, min(far, (6 + half) / 0.8) - max(near, (6 - half) / 0.8))

    def mean(f):
        integral, error = quad(
            f, -4, 4, points=switches, complex_func=True, epsabs=1.2e-13, epsrel=0
        )
        # Bound the quadrature estimate after normalizing by the 8 Å span.
        assert abs(error) / 8 < 2e-14
        return integral / 8

    expected = mean(lambda y: np.exp(0.2j * y - (0.3 + 0.7j) * chord(y)))
    intensity = mean(lambda y: np.exp(-0.6 * chord(y)))
    for edges in ([-4, 4], [4, 1, -2, -4]):
        y = np.array(edges)
        points = np.column_stack(
            (np.full_like(y, -6), y, y if height is None else np.full(len(y), height))
        )
        phase = 0.2 * y[:, None]
        field = box_field_average(
            geom, points[:-1], points[1:], ray, phase[:-1], phase[1:], [[0.6]], [[0.7]]
        )
        weight = abs(np.diff(y)) / 8
        np.testing.assert_allclose(weight @ field[:, 0], expected, atol=3e-14, rtol=0)
        step = np.diff(points, axis=0)
        lengths = np.linalg.norm(step, axis=1)
        segments = dict(
            r_mid=(points[:-1] + points[1:]) / 2, v_hat=step / lengths[:, None], L_ang=lengths
        )
        transmit = characteristic_transmission(geom, segments, slice(None), ray)
        actual = transmit(slice(None), np.array([[0.6]]))
        np.testing.assert_allclose(weight @ actual[:, 0], intensity, atol=3e-14, rtol=0)


@pytest.mark.parametrize("x,dz", [(0, 0), (1, 0), (-1, 0), (4, 0), (0, 0.6), (-1, -0.6)])
def test_forward_cylinder_field(x, dz):
    from scipy.integrate import quad

    from pyrite.detectors import PlanarPose
    from pyrite.geometry import Assembly, Cylinder, Placement, SubstanceRef, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import (
        box_field_average,
        characteristic_transmission,
    )

    rod = Placement(
        "rod",
        Cylinder(3e-7, 4e-7),
        PlanarPose((0, 0, 0)),
        SubstanceRef("crystal", "silicon"),
        "transport",
    )
    geom = prepare_photon_geometry(Assembly((rod,)), catalog=CATALOG)
    dx = 0.8 if dz else 1
    ray = [dx, 0, dz]
    # z=y. Split the reference at source, tangent and rim crossings.
    cuts = [-3, 3]
    if abs(x) < 3:
        cuts.extend([-np.sqrt(9 - x * x), np.sqrt(9 - x * x)])
    if dz:
        cuts.extend([-2, 2])
        for cap in (-2, 2):
            a, b = x + dx * cap / dz, -dx / dz
            cuts.extend(t.real for t in np.roots([1 + b * b, 2 * a * b, a * a - 9]) if t.imag == 0)

    def length(y):
        half = np.sqrt(max(0, 9 - y * y))
        lo, hi = (0, np.inf) if not dz else sorted((z - y) / dz for z in (-2, 2))
        return max(0, min(hi, (half - x) / dx) - max(0, lo, (-half - x) / dx))

    def mean(f):
        value, error = quad(f, -4, 4, points=cuts, complex_func=True, epsabs=1.2e-13, epsrel=0)
        assert abs(error) / 8 < 2e-14
        return value / 8

    expected = mean(lambda y: np.exp(0.2j * y - (0.3 + 0.7j) * length(y)))
    intensity = mean(lambda y: np.exp(-0.6 * length(y)))
    for y in (np.array([-4.0, 4.0]), np.array([4.0, 1.0, -2.0, -4.0])):
        points = np.column_stack((np.full_like(y, x), y, y if dz else np.zeros_like(y)))
        phase = 0.2 * y[:, None]
        field = box_field_average(
            geom, points[:-1], points[1:], ray, phase[:-1], phase[1:], [[0.6]], [[0.7]]
        )
        weight = abs(np.diff(y)) / 8
        np.testing.assert_allclose(weight @ field[:, 0], expected, atol=3e-14, rtol=0)
        step = np.diff(points, axis=0)
        lengths = np.linalg.norm(step, axis=1)
        rows = dict(
            r_mid=(points[:-1] + points[1:]) / 2, v_hat=step / lengths[:, None], L_ang=lengths
        )
        transmit = characteristic_transmission(geom, rows, slice(None), ray)
        np.testing.assert_allclose(
            weight @ transmit(slice(None), np.array([[0.6]]))[:, 0], intensity, atol=3e-14, rtol=0
        )


def test_cylinder_field_short_arc_limit():
    from pyrite.montecarlo.spectrum._assembly_escape import _side_field

    # The 3-4-5 chord is 8 Å. Moving one binary64 step changes its
    # length by less than 7e-16 Å, below the quadrature rounding budget.
    impact = np.array([3.0, np.nextafter(3.0, 4.0)], dtype=np.longdouble)
    optics = np.array([0.0, 0.1 + 0.2j])
    zero = np.zeros(2, dtype=complex)
    for pair in (impact, impact[::-1]):
        field = _side_field(np.longdouble(5), pair, zero, zero, optics)
        np.testing.assert_allclose(field, np.exp(-8 * optics), atol=3e-14, rtol=0)

    # On a one-ulp strip next to either tangent, the leading mean
    # chord is (4/3) sqrt(2 R width). The quadratic attenuation term
    # is bounded by 4 R width |q|² for these passive coefficients.
    for r in (-5.0, 5.0):
        impact = np.array([r, np.nextafter(r, 0.0)], dtype=np.longdouble)
        width = abs(impact[1] - impact[0])
        expected = 1 - optics * (4 / 3) * np.sqrt(10 * width)
        for pair in (impact, impact[::-1]):
            field = _side_field(np.longdouble(5), pair, zero, zero, optics)
            np.testing.assert_allclose(field, expected, atol=3e-14, rtol=0)


def test_characteristic_affine_row_independent_of_curved_neighbor():
    """Only the second flight crosses the cylinder shadow."""
    from pyrite.detectors import PlanarPose
    from pyrite.geometry import (
        Assembly,
        Box,
        Cylinder,
        Placement,
        SubstanceRef,
        prepare_photon_geometry,
    )
    from pyrite.materials import CATALOG
    from pyrite.montecarlo.spectrum._assembly_escape import characteristic_transmission

    carbon = SubstanceRef("crystal", "hopg")
    source = Placement(
        "source", Box((2e-5, 1e-4, 2e-5)), PlanarPose((-6e-5, 0, 0)), carbon, "transport"
    )
    rod = Placement("rod", Cylinder(3e-5, 6e-5), PlanarPose((0, 0, 0)), carbon, "transport")
    geom = prepare_photon_geometry(Assembly((source, rod)), catalog=CATALOG)
    rows = dict(
        r_mid=np.array([[-600, 400, 0], [-600, 0, 0]]),
        v_hat=np.array([[1, 0, 0], [0, 1, 0]]),
        L_ang=np.array([100, 100]),
    )
    transmit = characteristic_transmission(geom, rows, slice(None), [1, 0, 0])
    mu = np.full((2, 1), 1.2e-5)
    isolated = transmit(slice(1), mu)
    mixed = transmit(slice(None), mu)
    # The first flight sees 150 to 50 Å of carbon and no rod.
    expected = np.exp(-50 * 1.2e-5) * (-np.expm1(-100 * 1.2e-5) / (100 * 1.2e-5))
    np.testing.assert_allclose(isolated, expected, rtol=64 * np.finfo(float).eps, atol=0)
    np.testing.assert_allclose(mixed[:1], isolated, rtol=64 * np.finfo(float).eps, atol=0)
