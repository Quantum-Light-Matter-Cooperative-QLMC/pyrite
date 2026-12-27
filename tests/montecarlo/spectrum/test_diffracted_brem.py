"""Diffracted bremsstrahlung (DBR) at Bragg-angle detectors (#1166).

Validation: diffracted-bremsstrahlung
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.linalg import expm

from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.spectrum import diffracted_brem as db

S_HAT = np.array([0.0, 0.0, 1.0])
N_HAT = np.array([np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)])
G = np.array([-2.4, 0.0, 0.35])  # n.g < 0; Q = k n + g points near +z at E_B
E_B = -HBARC_EV_ANG * (G @ G) / (2.0 * N_HAT @ G)


def _polarizations(E):
    k = E / HBARC_EV_ANG
    Q = k * N_HAT + G
    Qh = Q / np.linalg.norm(Q)
    es = np.cross(N_HAT, G)
    es /= np.linalg.norm(es)
    for e in (es, np.cross(es, N_HAT)):
        yield k, Q, np.linalg.norm(e - Qh * (Qh @ e))


def test_geometry_is_laue_near_the_beam():
    Q = E_B / HBARC_EV_ANG * N_HAT + G
    assert abs(np.linalg.norm(Q) - E_B / HBARC_EV_ANG) < 1e-9 * np.linalg.norm(Q)
    assert Q[2] > 0.5 * np.linalg.norm(Q) and N_HAT[2] > 0.5


def test_diffracted_intensity_solves_the_two_beam_mode():
    chi_g, chi_0 = 3e-5, complex(-2e-5, 4e-7)
    E = E_B + np.array([-3.0, 0.0, 0.7, 4.0])
    u = np.array([0.0, 3000.0, 20000.0])
    got = db.laue_diffracted_intensity(E, N_HAT, G, S_HAT, chi_g, chi_0, u)
    ns = N_HAT @ S_HAT
    want = np.zeros_like(got)
    for j, e in enumerate(E):
        for k, Q, C in _polarizations(e):
            Qs = Q @ S_HAT
            q = -(G @ G + 2 * k * (N_HAT @ G)) / (2 * Qs)
            a = k**2 * chi_g * C / (2 * k * ns)
            b = k**2 * chi_g * C / (2 * Qs)
            N = np.array([[k * chi_0 / (2 * ns), a], [b, q + k**2 * chi_0 / (2 * Qs)]])
            for i, depth in enumerate(u):
                D = (expm(1j * N * depth) @ np.array([1.0, 0.0]))[1]
                want[i, j] += 0.5 * abs(D) ** 2
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-30)


@pytest.mark.parametrize("depth", [2000.0, 20000.0])
def test_kinematic_band_is_linear_in_the_remaining_depth(depth):
    """``int dE |D|^2 = |b|^2 2 pi u hbar c Q_s / |n.g|`` (kinematic Laue reflectivity)."""
    chi_g = 1e-8
    E = E_B + np.arange(-600.0, 600.0, 0.002)
    band = np.trapezoid(db.laue_diffracted_intensity(E, N_HAT, G, S_HAT, chi_g, 0.0, [depth]), E)
    want = 0.0
    for k, Q, C in _polarizations(E_B):
        Qs = Q @ S_HAT
        b2 = k**4 * chi_g**2 * C**2 / (4 * Qs**2)
        want += 0.5 * b2 * 2 * np.pi * depth * HBARC_EV_ANG * Qs / abs(N_HAT @ G)
    assert band[0] == pytest.approx(want, rel=2e-3)


def test_line_bands_are_conserved_by_bin_mean_and_sampled_by_nodes():
    edges = np.linspace(0.0, 20000.0, 9)
    weight = np.linspace(1.0, 2.0, 8)
    E, S = db.reflection_line(weight, edges, [E_B], N_HAT, G, S_HAT, E_B, 3e-5, 0.0)
    grid = np.arange(E[0] - 10.0, E[-1] + 10.0, 2.5)  # coarse bins over the whole line
    band = np.trapezoid(S, E)
    binned = db.deposit(E, S, grid, "bin-mean")
    assert binned.sum() * 2.5 == pytest.approx(band, rel=1e-9)
    nodes = db.deposit(E, S, grid, "node")
    np.testing.assert_allclose(nodes, np.interp(grid, E, S, left=0.0, right=0.0), rtol=0, atol=0)


@pytest.fixture(scope="module")
def plain():
    from pyrite.montecarlo import runner
    from tests.montecarlo.channeling.test_planar_zone_lines import _case

    case = _case(channeling=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
    return case, transport


def _mirror(case, hkl):
    from pyrite.materials.crystal import CRYSTALS, _orientation_R, reciprocal_g_vector
    from pyrite.montecarlo.runner.planar_zone_pxr import _beam

    lattice = CRYSTALS[case["crystal"]]["lattice"]
    R = _orientation_R(
        lattice,
        case.get("beam_uvw"),
        case.get("azimuth_rad", 0.0),
        case.get("recip_miscut_rad"),
        surface_hkl=case.get("surface_hkl"),
    )
    R = np.eye(3) if R is None else R
    g = R @ np.asarray(reciprocal_g_vector(hkl, lattice)[0], dtype=float)
    beam = _beam(case)
    return g, beam - 2 * (beam @ g) * g / (g @ g)


def _dense_depth_histogram(z0, z1, weight, thickness, bins):
    """Reference: per-row overlap with every bin (the pre-scatter implementation)."""
    edges = np.linspace(0.0, thickness, bins + 1)
    a, c = np.clip(z0, 0.0, thickness)[:, None], np.clip(z1, 0.0, thickness)[:, None]
    overlap = np.clip(np.minimum(c, edges[None, 1:]) - np.maximum(a, edges[None, :-1]), 0, None)
    width = c - a
    point = (width[:, 0] <= 0.0)[:, None] & (a >= edges[None, :-1]) & (a < edges[None, 1:])
    share = np.where(width > 0.0, overlap / np.where(width > 0.0, width, 1.0), point)
    return share.T @ weight


def test_depth_scatter_matches_the_dense_overlap():
    """``O(rows)`` scatter equals per-row overlap: multi-bin, single-bin, point,
    edge-touching, clipped and outside rows, 1-D and 2-D weights."""
    rng = np.random.default_rng(3)
    L, bins = 1000.0, 16
    z = rng.uniform(-100.0, L + 100.0, 4000)
    h = rng.choice([0.0, 1e-9, 3.0, 40.0, 400.0], z.size) * rng.random(z.size)
    z0, z1 = z - h, z + h
    edge = L / bins * np.arange(bins + 1)
    z0[:40], z1[:40] = edge[5], edge[5]  # points on an edge
    z0[40:80], z1[40:80] = edge[3], edge[7]  # spans ending on edges
    z0[80:90], z1[80:90] = L, L  # point at the far face: dropped
    z0[90:100], z1[90:100] = edge[-2] + 1.0, L  # ends at the far face
    w = rng.random((z.size, 3))
    edges, got = db._depth_histogram(z0, z1, w, L, bins)
    np.testing.assert_allclose(edges, np.linspace(0.0, L, bins + 1))
    np.testing.assert_allclose(got, _dense_depth_histogram(z0, z1, w, L, bins), rtol=1e-12)
    _, one = db._depth_histogram(z0, z1, w[:, 0], L, bins)
    for empty in (np.zeros(0), np.zeros((0, 3))):
        assert not np.any(db._depth_histogram(np.zeros(0), np.zeros(0), empty, L, bins)[1])
    assert one.shape == (bins,)
    np.testing.assert_allclose(one, got[:, 0], rtol=1e-12)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (2, 0)])
def test_empty_depth_scatter_keeps_columns(shape):
    start = np.zeros(shape[0])
    edges, result = db._depth_histogram(start, start, np.empty(shape), 1000, 64)
    np.testing.assert_array_equal(edges, np.linspace(0.0, 1000.0, 65))
    np.testing.assert_array_equal(result, np.zeros((64, *shape[1:])), strict=True)


def test_cuda_depth_scatter_matches_host_order(cupy_dispatch, monkeypatch):
    """Sorting once for multiple shells must preserve each bin's sum bit for bit."""
    from pyrite import _backend
    from pyrite._gpu_phases import phase_timing
    from pyrite.montecarlo.runner import electron_blocks

    cp = cupy_dispatch
    if cp.cuda.runtime.is_hip:
        pytest.skip("CUDA depth reduction")
    monkeypatch.setattr(db, "xp", cp)
    monkeypatch.setattr(db, "BACKEND", _backend.BACKEND)
    rng = np.random.default_rng(25841)
    z = cp.asarray(rng.uniform(0, 1000, 65536))
    width = cp.asarray(rng.uniform(0, 130, z.size))
    weights = cp.asarray(10.0 ** rng.uniform(-12, 2, (z.size, 3)))

    def score(headroom, start=z):
        monkeypatch.setattr(electron_blocks, "device_headroom_bytes", lambda: headroom)
        with phase_timing(events=False) as recorder:
            _, result = db._depth_histogram(start, start + width, weights, 1000, 64)
        return result, recorder.launches

    host, launches = score(0)
    assert not launches
    device, launches = score(1 << 30)
    assert launches["pyrite_ordered_bincount"] == weights.shape[1]
    np.testing.assert_array_equal(device, host)
    # One depth bin contains the whole first pass. Retain the short host route.
    _, launches = score(1 << 30, cp.zeros_like(z))
    assert not launches

    def fail_sort(*args):
        raise cp.cuda.memory.OutOfMemoryError(1, 2, 3)

    monkeypatch.setattr(db, "_prepare_bins", fail_sort)
    fallback, launches = score(1 << 30)
    assert not launches
    np.testing.assert_array_equal(fallback, host)


def test_reflection_batches_preserve_depth_weights(monkeypatch):
    """Single, full and partial batches share clipping and preserve reflection order."""
    segments = {
        "elec_id": np.arange(12),
        "L_ang": np.linspace(1.0, 250.0, 12),
        "E_keV": np.linspace(15.0, 30.0, 12),
        "v_hat": np.tile([0.0, 0.0, 1.0], (12, 1)),
        "r_mid": np.column_stack((np.zeros((12, 2)), np.linspace(20.0, 980.0, 12))),
    }
    reflections = [(G * scale, 3e-5, 0.0) for scale in np.linspace(0.6, 1.1, 5)]

    def score(batch):
        return db.dbr_depth_weights(
            segments,
            batch,
            N_HAT,
            [("Si", 0.0499)],
            1000.0,
            model="eedl",
            tables={},
            Ne=10,
            E_cut_keV=None,
        )

    expected = [score([r])[0] for r in reflections]
    assert np.any(np.asarray(expected) > 0)
    monkeypatch.setattr(db, "_reflection_batch_size", lambda rows: 2)
    assert score([]) == []
    values = score(reflections)
    np.testing.assert_array_equal(values, expected)
    assert all(v.flags.c_contiguous for v in values)


def test_cuda_reflection_batch_respects_headroom(monkeypatch):
    from types import SimpleNamespace

    from pyrite.montecarlo.runner import electron_blocks

    monkeypatch.setattr(db, "BACKEND", SimpleNamespace(name="cuda"))
    for headroom, expected in [(None, 1), (0, 1), (3 * 64 * 100, 3), (1 << 30, 8)]:
        monkeypatch.setattr(electron_blocks, "device_headroom_bytes", lambda h=headroom: h)
        assert db._reflection_batch_size(100) == expected


@pytest.mark.parametrize("hkl", [(1, 1, -3), (-1, 3, 1)])
def test_kinematic_dbr_matches_forward_brem_times_integrated_reflectivity(plain, hkl):
    """Independent estimate: native brem toward ``Q_hat`` x kinematic ``R_E`` x mean depth 1/2.

    Kinematic and non-absorbing in the scorer (the estimate has neither
    Pendelloesung nor two-beam absorption, but keeps its escape factor),
    at mirror rays with ``Q_hat`` within the brem cone.
    """
    from pyrite.materials.crystal import chi_g as chi_g_fn
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum.brem import mc_brem_spectrum

    case, transport = plain
    segs = transport["segs"]
    grid = np.asarray(transport["E_grid"], dtype=float)
    g, n = _mirror(case, hkl)
    E = -HBARC_EV_ANG * (g @ g) / (2 * n @ g)
    Qh = E / HBARC_EV_ANG * n + g
    Qh /= np.linalg.norm(Qh)
    common = dict(
        model=case["bremsstrahlung_model"],
        tables=runner._case_bremslib_tables(case),
        Ne=int(transport["Ne_lines"]),
        E_cut_keV=case.get("E_cut_brem_keV", 1.0),
    )
    forward = mc_brem_spectrum(
        segs,
        np.array([E, E + 1.0]),
        composition=case["composition"],
        n_hat=Qh,
        electron_limit=common["Ne"],
        E_cut_keV=common["E_cut_keV"],
        cross_section_model=common["model"],
        bremslib_tables=common["tables"],
    )[0]
    chi = abs(chi_g_fn("silicon", hkl, E, case["B_ang2"]))
    theta = np.arcsin(HBARC_EV_ANG * np.linalg.norm(g) / (2 * E))
    k = E / HBARC_EV_ANG
    pol = 0.5 * (1 + np.cos(2 * theta) ** 2)
    R_theta = np.pi * k * chi**2 * case["thickness_ang"] / (2 * Qh[2] * np.sin(2 * theta)) * pol
    estimate = forward * E * R_theta / np.tan(theta) / 2
    tiny = 1e-3  # kinematic: scale chi_g down, the band back up by 1/tiny^2
    dbr = db.diffracted_brem_spectrum(
        segs, grid, [(g, chi * tiny, 0j)], n, case["composition"], case["thickness_ang"],
        quadrature="bin-mean", **common,
    )  # fmt: skip
    band = dbr.sum() * (grid[1] - grid[0]) / tiny**2
    assert band == pytest.approx(estimate, rel=0.03)


def test_spectrum_adds_dbr_to_the_line_spectrum_with_channeling_off(plain, monkeypatch):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import diffracted_brem

    case, transport = plain
    _, n = _mirror(case, (1, 1, -3))
    tp = {**transport, "n_hat": n}
    with_dbr = np.asarray(runner._spectrum_case(case, tp)["spec"])
    dbr = diffracted_brem.case_diffracted_brem(
        case, transport["segs"], transport["E_grid"], n, transport["Ne_brem"]
    )
    assert dbr.max() > 0.0
    monkeypatch.setattr(diffracted_brem, "case_diffracted_brem", lambda *a: np.zeros(dbr.size))
    lines = np.asarray(runner._spectrum_case(case, tp)["spec"])
    np.testing.assert_allclose(with_dbr - lines, dbr, rtol=1e-9, atol=1e-12 * dbr.max())


def test_out_of_claim_cases_add_nothing(plain):
    from pyrite.montecarlo.runner.diffracted_brem import case_diffracted_brem

    case, transport = plain
    _, n = _mirror(case, (1, 1, -3))
    grid = np.asarray(transport["E_grid"], dtype=float)
    for override in ({"mosaic_fwhm_rad": 1e-3}, {"hkl_list": []}, {"abs_layers": [(0, 1, [])]}):
        mapping = {**case.to_dict(), **override}
        dbr = case_diffracted_brem(mapping, transport["segs"], grid, n, transport["Ne_brem"])
        assert not np.any(dbr)
    backward = -n
    assert np.any(case_diffracted_brem(case, transport["segs"], grid, backward, None) > 0)


def test_thick_absorbing_grazing_laue_stays_finite():
    """Strong asymmetric absorption over a millimetre: the eigenvalue branch must not overflow.

    The principal root gave NaN here (fresh-context verifier, #1166).
    """
    n = np.array([np.sqrt(1 - 0.05**2), 0.0, 0.05])  # grazing exit, above 3 sqrt(|chi_0|)
    E = E_B + np.linspace(-5.0, 5.0, 11)
    got = db.laue_diffracted_intensity(E, n, G, S_HAT, 3e-6, complex(-2e-5, 2e-5), [1e5, 1e6, 1e7])
    assert np.all(np.isfinite(got)) and np.all(got >= 0.0)


def test_laue_default_and_gpu_skip_ferrite(monkeypatch):
    from types import SimpleNamespace

    def unexpected(**_):
        pytest.fail("Laue modes attempted to load Ferrite")

    monkeypatch.setattr(db, "load_native_cpu", unexpected)
    monkeypatch.delenv("PYRITE_FERRITE_LAUE_MODES", raising=False)
    args = (E_B, N_HAT, G, S_HAT, 3e-5, -2e-5 + 4e-7j, [0.0, 10.0])
    expected = db.laue_mode_intensities(*args, cross=True)
    monkeypatch.setenv("PYRITE_FERRITE_LAUE_MODES", "1")
    monkeypatch.setattr(db, "BACKEND", SimpleNamespace(name="cuda"))
    np.testing.assert_array_equal(db.laue_mode_intensities(*args, cross=True), expected)


@pytest.fixture
def ferrite_laue(monkeypatch):
    required = db.env_value("PYRITE_FERRITE_LAUE_MODES") == "1"
    if required:
        import _pyrite_ferrite as native
    else:
        native = pytest.importorskip("_pyrite_ferrite")
        if not hasattr(native, "spectrum_host_laue_modes"):
            pytest.skip("wheel predates Ferrite Laue modes")
    calls = []
    binding = native.spectrum_host_laue_modes

    def spy(depth, terms, transmitted, cross):
        result = binding(depth, terms, transmitted, cross)
        calls.append((transmitted, cross, result is not None))
        return result

    monkeypatch.setattr(native, "spectrum_host_laue_modes", spy)
    return calls


@pytest.mark.parametrize("shape", [(3, 4), (8, 300), (64, 301), (1, 20001), (4, 0), (0, 7)])
@pytest.mark.parametrize("cross", [False, True])
def test_ferrite_laue_grid_matches_numpy(monkeypatch, ferrite_laue, shape, cross):
    n_depth, n_energy = shape
    energy = E_B + np.linspace(-40.0, 40.0, n_energy)
    if n_depth == 1:
        depth = np.array([5000.0])
    elif n_depth:
        depth = np.r_[0.0, 1e-3, np.geomspace(1.0, 2e5, n_depth - 2)]
    else:
        depth = np.empty(0)
    args = (energy, N_HAT, G, S_HAT, 3e-5, -2e-5 + 4e-7j, depth)
    monkeypatch.setenv("PYRITE_FERRITE_LAUE_MODES", "0")
    want = db.laue_mode_intensities(*args, cross=cross)
    monkeypatch.setenv("PYRITE_FERRITE_LAUE_MODES", "1")
    got = db.laue_mode_intensities(*args, cross=cross)
    assert ferrite_laue == [(True, cross, True)]
    assert len(got) == len(want)
    for actual, expected in zip(got, want, strict=True):
        assert actual.shape == expected.shape == shape
        assert actual.dtype == expected.dtype
        # Libm and complex division round differently. The absolute floor
        # covers cancellation around zeros on these unit-amplitude grids.
        np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=5e-15)
    if n_depth > 1:
        np.testing.assert_array_equal(got[0][0], 1.0)
        for grid in got[1:]:
            np.testing.assert_array_equal(grid[0], 0.0)

    d2 = db.laue_diffracted_intensity(*args)
    assert ferrite_laue[-1] == (False, False, True)
    assert d2.tobytes() == got[1].tobytes()


def test_ferrite_laue_zero_coupling(monkeypatch, ferrite_laue):
    monkeypatch.setenv("PYRITE_FERRITE_LAUE_MODES", "1")
    t2, d2, x = db.laue_mode_intensities(E_B, N_HAT, G, S_HAT, 0.0, 0.0, [0.0, 100.0], cross=True)
    assert ferrite_laue == [(True, True, True)]
    np.testing.assert_allclose(t2, 1.0, rtol=0, atol=5e-15)
    np.testing.assert_array_equal(d2, 0.0)
    np.testing.assert_array_equal(x, 0.0)


def test_ferrite_laue_unmodeled_grid_keeps_numpy(monkeypatch, ferrite_laue):
    args = (E_B, N_HAT, G, S_HAT, 3e-5, -2e-5 - 1e-4j, [0.0, 2e8])
    with np.errstate(over="ignore", invalid="ignore"):
        monkeypatch.setenv("PYRITE_FERRITE_LAUE_MODES", "0")
        want = db.laue_mode_intensities(*args, cross=True)
        monkeypatch.setenv("PYRITE_FERRITE_LAUE_MODES", "1")
        got = db.laue_mode_intensities(*args, cross=True)
    assert ferrite_laue == [(True, True, False)]
    for actual, expected in zip(got, want, strict=True):
        assert actual.tobytes() == expected.tobytes()


def test_ferrite_laue_kossel_caller(monkeypatch, ferrite_laue):
    from pyrite.montecarlo.spectrum.diffracted_characteristic import kossel_term

    edges = np.linspace(0.0, 20000.0, 65)
    weights = np.linspace(1.0, 0.0, 64)
    weights /= weights.sum()
    energy = E_B + np.linspace(-5.0, 5.0, 301)
    args = (weights, edges, N_HAT, G, S_HAT, energy, 3e-5, -2e-5 + 4e-7j)
    phase = np.exp(0.8j)
    monkeypatch.setenv("PYRITE_FERRITE_LAUE_MODES", "0")
    want = kossel_term(*args, phase=phase)
    without_cross = kossel_term(*args)
    monkeypatch.setenv("PYRITE_FERRITE_LAUE_MODES", "1")
    got = kossel_term(*args, phase=phase)
    assert ferrite_laue == [(True, True, True)]
    assert np.max(np.abs(want - without_cross)) > 1e-3
    np.testing.assert_allclose(got, want, rtol=5e-13, atol=5e-15)


def test_ferrite_laue_binding_rejects_invalid_layout(ferrite_laue):
    import _pyrite_ferrite as native

    with pytest.raises(ValueError, match="terms must have shape"):
        native.spectrum_host_laue_modes(np.ones(3), np.zeros((2, 3, 4), complex), True, True)
    with pytest.raises(ValueError, match="depth must be C-contiguous"):
        native.spectrum_host_laue_modes(np.ones(6)[::2], np.zeros((2, 3, 5), complex), True, True)
