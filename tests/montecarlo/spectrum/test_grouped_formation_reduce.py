"""The fused flight-grouped reduction matches the dense reduceat reference.

``_reference`` is the NumPy formulation ``_per_hkl`` used before the fused
kernel (#1152): dense ``(rows, n_E)`` formation profiles, phased, reduced per
flight with ``np.add.reduceat`` and squared.
"""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cxr._cpu_reduce import accumulate_grouped_formation
from pyrite.montecarlo.spectrum.cxr._formation import (
    FORMATION_SERIES_W2,
    formation_coefficients,
    formation_factor,
    formation_profile,
)
from tests.helpers import host_backend_only


def _reference(lines, d, g_phase, L_esc, coefs, bounds, grids):
    E_grid, omega_grid, delta_omega_grid = grids
    F = formation_profile(E_grid, delta_omega_grid, *lines, sinc_cutoff=None, xp=np)
    arg = d[:, None] * omega_grid[None, :] - g_phase[:, None]
    arg = arg - L_esc[:, None] * delta_omega_grid[None, :]
    SP = F * np.exp(1j * arg)
    out = np.zeros(E_grid.size)
    for c in coefs:
        field = np.add.reduceat(c[:, None] * SP, bounds[:-1], axis=0)
        out += (np.abs(field) ** 2).sum(axis=0)
    return out


def _case(rng, n_rows=400, n_flights=37, n_E=211):
    E_grid = np.linspace(800.0, 1100.0, n_E)
    omega_grid = E_grid / 1973.27
    delta_omega_grid = 1e-6 * omega_grid * rng.uniform(0.5, 1.5, n_E)
    E_vac = rng.uniform(780.0, 1120.0, n_rows)
    a_vac = rng.uniform(0.05, 3.0, n_rows)
    half_dL = rng.uniform(-50.0, 50.0, n_rows)
    tau0 = rng.uniform(0.0, 2.0, n_rows)
    apb, bma, q = formation_coefficients(tau0, tau0 + rng.uniform(-0.5, 3.0, n_rows).clip(-tau0))
    lines = (E_vac, a_vac, half_dL, apb, bma, q)
    d = rng.uniform(0.0, 5.0e4, n_rows)
    g_phase = rng.uniform(-1e3, 1e3, n_rows)
    L_esc = rng.uniform(0.0, 2.0e4, n_rows)
    coefs = [rng.normal(size=n_rows) + 1j * rng.normal(size=n_rows) for _ in range(2)]
    cuts = np.sort(rng.choice(np.arange(1, n_rows), n_flights - 1, replace=False))
    bounds = np.concatenate(([0], cuts, [n_rows]))
    return lines, d, g_phase, L_esc, coefs, bounds, (E_grid, omega_grid, delta_omega_grid)


@pytest.mark.parametrize("n_pol", [1, 2])
def test_matches_dense_reduceat_reference(n_pol):
    rng = np.random.default_rng(1152)
    lines, d, g_phase, L_esc, coefs, bounds, grids = _case(rng)
    coefs = coefs[:n_pol]
    out = np.full(grids[0].size, 3.0)

    accumulate_grouped_formation(lines, d, g_phase, L_esc, coefs, bounds, grids, out, 0.25)

    ref = _reference(lines, d, g_phase, L_esc, coefs, bounds, grids)
    np.testing.assert_allclose(out - 3.0, 0.25 * ref, rtol=1e-11, atol=1e-13 * ref.max())


def test_series_branch_at_exact_resonance():
    """Rows centred on a grid node with q = 0 take the |w|^2 series branch."""
    rng = np.random.default_rng(3)
    lines, d, g_phase, L_esc, coefs, bounds, grids = _case(rng, n_rows=40, n_flights=5, n_E=31)
    E_vac, a_vac, half_dL, _apb, bma, q = lines
    E_vac[:10] = grids[0][7]
    half_dL[:10] = 0.0
    q[:10] = 0.0
    bma[:10] = 0.0
    a_vac_w2 = (a_vac[:10] * (grids[0][7] - E_vac[:10])) ** 2
    assert (a_vac_w2 < FORMATION_SERIES_W2).all()
    out = np.zeros(grids[0].size)

    accumulate_grouped_formation(lines, d, g_phase, L_esc, coefs, bounds, grids, out, 1.0)

    ref = _reference(lines, d, g_phase, L_esc, coefs, bounds, grids)
    np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-13 * ref.max())


def test_single_row_flights_reduce_to_independent_intensities():
    rng = np.random.default_rng(5)
    lines, d, g_phase, L_esc, coefs, _, grids = _case(rng, n_rows=50, n_flights=2, n_E=41)
    bounds = np.arange(51)
    out = np.zeros(grids[0].size)

    accumulate_grouped_formation(lines, d, g_phase, L_esc, coefs, bounds, grids, out, 1.0)

    F = formation_profile(grids[0], grids[2], *lines, sinc_cutoff=None, xp=np)
    ref = sum((np.abs(c[:, None] * F) ** 2).sum(axis=0) for c in coefs)
    np.testing.assert_allclose(out, ref, rtol=1e-11)


def test_rejects_more_than_two_polarizations_and_skips_empty():
    rng = np.random.default_rng(9)
    lines, d, g_phase, L_esc, coefs, bounds, grids = _case(rng, n_rows=10, n_flights=2, n_E=5)
    with pytest.raises(ValueError, match="one or two"):
        accumulate_grouped_formation(
            lines, d, g_phase, L_esc, coefs * 2, bounds, grids, np.zeros(5), 1.0
        )
    out = np.ones(5)
    accumulate_grouped_formation(lines, d, g_phase, L_esc, coefs, np.array([0]), grids, out, 1.0)
    np.testing.assert_array_equal(out, np.ones(5))


def layered_case(rng, n_layers, **kwargs):
    """``_case`` with ``(n, K)`` per-layer paths and a ``(K, n_E)`` delta-omega grid."""
    lines, d, g_phase, _, coefs, bounds, grids = _case(rng, **kwargs)
    n_rows, n_E = lines[0].size, grids[0].size
    half_dL = rng.uniform(-50.0, 50.0, (n_rows, n_layers))
    L_esc = rng.uniform(0.0, 2.0e4, (n_rows, n_layers))
    dom = 1e-6 * grids[1][None, :] * rng.uniform(0.3, 3.0, (n_layers, n_E))
    lines = (lines[0], lines[1], half_dL, *lines[3:])
    return lines, d, g_phase, L_esc, coefs, bounds, (grids[0], grids[1], dom)


def _layered_reference(lines, d, g_phase, L_esc, coefs, bounds, grids):
    """Dense ``sum_f |sum_j c_j F_j e^{i phi_j}|^2`` with per-layer escape terms.

    ``v = a (E - E_vac) - sum_l half_dL_l delta_l omega`` and ``phi = d omega -
    g.r - sum_l L_l delta_l omega``. Validation: xray-layered-escape-phase
    """
    E_vac, a_vac, half_dL, apb, bma, q = lines
    E_grid, omega_grid, dom = grids
    v = a_vac[:, None] * (E_grid[None, :] - E_vac[:, None]) - half_dL @ dom
    F = formation_factor(v, apb[:, None], bma[:, None], q[:, None], xp=np)
    arg = d[:, None] * omega_grid[None, :] - g_phase[:, None] - L_esc @ dom
    SP = F * np.exp(1j * arg)
    out = np.zeros(E_grid.size)
    for c in coefs:
        field = np.add.reduceat(c[:, None] * SP, bounds[:-1], axis=0)
        out += (np.abs(field) ** 2).sum(axis=0)
    return out


@pytest.mark.parametrize("n_pol", [1, 2])
def test_layered_escape_phase_matches_dense_reference(n_pol):
    """Validation: xray-layered-escape-phase."""
    rng = np.random.default_rng(1180)
    lines, d, g_phase, L_esc, coefs, bounds, grids = layered_case(rng, 3)
    coefs = coefs[:n_pol]
    out = np.zeros(grids[0].size)

    accumulate_grouped_formation(lines, d, g_phase, L_esc, coefs, bounds, grids, out, 1.0)

    ref = _layered_reference(lines, d, g_phase, L_esc, coefs, bounds, grids)
    np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-13 * ref.max())


def test_single_layer_columns_reduce_to_the_slab_kernel_bit_for_bit():
    """``(n, 1)``/``(1, n_E)`` inputs take the slab arithmetic exactly."""
    rng = np.random.default_rng(11)
    lines, d, g_phase, L_esc, coefs, bounds, grids = _case(rng)
    slab = np.zeros(grids[0].size)
    accumulate_grouped_formation(lines, d, g_phase, L_esc, coefs, bounds, grids, slab, 1.0)

    lines1 = (*lines[:2], lines[2][:, None], *lines[3:])
    grids1 = (grids[0], grids[1], grids[2][None, :])
    one = np.zeros(grids[0].size)
    accumulate_grouped_formation(
        lines1, d, g_phase, L_esc[:, None], coefs, bounds, grids1, one, 1.0
    )
    np.testing.assert_array_equal(one, slab)


def test_layers_sharing_one_delta_add_their_paths():
    """Two layers with one ``delta`` equal one layer carrying the summed path."""
    rng = np.random.default_rng(13)
    lines, d, g_phase, L_esc, coefs, bounds, grids = layered_case(rng, 2)
    dom = np.repeat(grids[2][:1], 2, axis=0)
    two = np.zeros(grids[0].size)
    accumulate_grouped_formation(
        lines, d, g_phase, L_esc, coefs, bounds, (*grids[:2], dom), two, 1.0
    )
    merged = (*lines[:2], lines[2].sum(axis=1), *lines[3:])
    one = np.zeros(grids[0].size)
    accumulate_grouped_formation(
        merged, d, g_phase, L_esc.sum(axis=1), coefs, bounds, (*grids[:2], dom[0]), one, 1.0
    )
    np.testing.assert_allclose(two, one, rtol=1e-11, atol=1e-13 * one.max())


def test_rejects_mismatched_layer_columns():
    rng = np.random.default_rng(17)
    lines, d, g_phase, L_esc, coefs, bounds, grids = layered_case(rng, 2, n_rows=20, n_flights=3)
    with pytest.raises(ValueError, match="per-layer"):
        accumulate_grouped_formation(
            lines, d, g_phase, L_esc, coefs, bounds, (*grids[:2], grids[2][:1]), np.zeros(211), 1.0
        )


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("E_cut_keV", [None, 1.0])
@pytest.mark.parametrize("piece_real", [np.float64, np.float32])
def test_grouped_spectrum_is_invariant_to_a_large_translation(
    piece_real, E_cut_keV, staged, monkeypatch
):
    """A rigid 1e7 Angstrom footprint offset adds one phase per flight.

    With ``piece_real=float32`` the segment rows are staged as on a float32
    device (``_segments_on_device`` or the energy cutoff's upload) and the
    piece columns cast; the
    grouped phase twin must still read float64 midpoints, or each row's
    ``n_hat.r`` picks up ~1 Angstrom of quantization (#1152).
    """
    from pyrite._native_cpu import load_native_cpu
    from pyrite._util.env import env_value
    from pyrite.montecarlo.spectrum import mc_cxr_spectrum, subdivide_flights
    from pyrite.montecarlo.spectrum.cxr import _formation, _kernels, _position_twins
    from tests.montecarlo.spectrum.test_substep_invariance import (
        CARBON,
        CXR_GRID_EV,
        CXR_KWARGS,
        _flights,
    )

    kwargs = dict(CXR_KWARGS, E_cut_keV=E_cut_keV)
    rows, _ = subdivide_flights(_flights(Ne=6), composition=CARBON, max_dE_frac=1e-3)
    switch = "PYRITE_FERRITE_GROUPED_FORMATION"
    forced = env_value(switch) == "1"
    if forced:
        # Exercise the full-grid reducer instead of the default window planner.
        kwargs["node_support_cutoff"] = None
    with monkeypatch.context() as baseline:
        baseline.setenv(switch, "0")
        ref = mc_cxr_spectrum(rows, CXR_GRID_EV, **kwargs)

    native_calls = 0
    if forced:
        module = load_native_cpu(force=True)
        reduce = module.spectrum_grouped_formation_reduce

        def record_native(*args):
            nonlocal native_calls
            native_calls += 1
            return reduce(*args)

        monkeypatch.setattr(module, "spectrum_grouped_formation_reduce", record_native)

    shifted = dict(rows)
    shifted["r_mid"] = rows["r_mid"] + np.array([1.3e7, -0.9e7, 0.0])
    for module in (_formation, _kernels, _position_twins):
        monkeypatch.setattr(module, "REAL", piece_real)
    if staged:
        shifted = _kernels._segments_on_device(shifted)
    got = mc_cxr_spectrum(shifted, CXR_GRID_EV, **kwargs)
    if forced:
        assert native_calls > 0
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6 * ref.max())


@pytest.fixture
def ferrite_grouped():
    from importlib.util import find_spec

    from pyrite._native_cpu import load_native_cpu
    from pyrite._util.env import env_value

    if (
        env_value("PYRITE_FERRITE_GROUPED_FORMATION") != "1"
        and find_spec("_pyrite_ferrite") is None
    ):
        pytest.skip("optional pyrite-ferrite wheel unavailable")
    return load_native_cpu(force=True).spectrum_grouped_formation_reduce


@host_backend_only("Ferrite grouped formation uses the CPU full-grid reducer")
def test_ferrite_grouped_spectrum_through_two_materials(ferrite_grouped, monkeypatch):
    """The per-reflection caller passes grouped rows and both escape layers."""
    from pyrite._native_cpu import load_native_cpu
    from pyrite.montecarlo.spectrum import mc_cxr_spectrum, subdivide_flights
    from tests.montecarlo.spectrum.test_substep_invariance import (
        CARBON,
        CXR_GRID_EV,
        CXR_KWARGS,
        _flights,
        _hopg_carbon,
    )

    hopg = _hopg_carbon()
    rows, _ = subdivide_flights(_flights(Ne=8), composition=CARBON, max_dE_frac=1e-3)
    layers = [(0.0, 1500.0, [("Si", 0.04994)]), (1500.0, 4000.0, hopg)]
    kwargs = dict(CXR_KWARGS, composition=hopg, layers=layers)
    switch = "PYRITE_FERRITE_GROUPED_FORMATION"
    monkeypatch.setenv(switch, "0")
    reference = mc_cxr_spectrum(rows, CXR_GRID_EV, **kwargs)
    assert reference.max() > 0

    layered_groups = []

    def record_native(*args):
        escape, bounds, dispersion = args[8], args[10], args[13]
        assert escape.shape[1] == dispersion.shape[0] == len(layers)
        layered_groups.append(np.any(np.diff(bounds) > 1) and np.any(escape[:, 1]))
        return ferrite_grouped(*args)

    module = load_native_cpu(force=True)
    monkeypatch.setattr(module, "spectrum_grouped_formation_reduce", record_native)
    monkeypatch.setenv(switch, "1")
    actual = mc_cxr_spectrum(rows, CXR_GRID_EV, **kwargs)

    assert any(layered_groups)
    # Allow FP64 roundoff in phase and field sums, including near cancellation.
    np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-13 * reference.max())


@pytest.mark.parametrize(("n_layers", "n_pol", "n_flights"), [(1, 1, 1), (1, 2, 7), (3, 2, 7)])
def test_ferrite_fields_and_accumulated_intensity(
    ferrite_grouped, n_layers, n_pol, n_flights, monkeypatch
):
    rng = np.random.default_rng(1785)
    lines, d, phase, escape, coefs, bounds, grids = layered_case(
        rng, n_layers, n_rows=40, n_flights=n_flights, n_E=47
    )
    energy, omega, delta = grids
    e_vac, a_vac, half_dl, apb, bma, q = lines
    # Adjacent rows in the first flight have opposite coefficients and equal
    # phase. The narrow resonance samples both the series and closed form.
    e_vac[:2] = energy[7]
    a_vac[:2] = 1e4
    half_dl[:2] = 0.0
    apb[:2], bma[:2], q[:2] = 2.0, 0.0, 0.0
    d[:2], phase[:2], escape[:2] = 0.0, 0.0, 0.0
    coefs = np.stack(coefs[:n_pol])
    coefs[:, 1] = -coefs[:, 0]
    bounds = np.unique(np.r_[0, 2, bounds[1:]]) if n_flights > 1 else bounds
    bounds = bounds[bounds != 1].astype(np.int64)

    args = (*lines, d, phase, escape, coefs, bounds, *grids, FORMATION_SERIES_W2)
    intensity, fields = ferrite_grouped(*args, fields=True)
    v = a_vac[:, None] * (energy - e_vac[:, None]) - half_dl @ delta
    profile = formation_factor(v, apb[:, None], bma[:, None], q[:, None], xp=np)
    arg = d[:, None] * omega - phase[:, None] - escape @ delta
    rows = coefs[:, :, None] * profile * np.exp(1j * arg)
    ref = np.add.reduceat(rows, bounds[:-1], axis=1).transpose(2, 1, 0)

    # The dense oracle uses different complex products and summation order.
    # Scale the absolute floor by the field before cancellation, so a small
    # residual near zero does not require an ill-conditioned relative bound.
    np.testing.assert_allclose(fields, ref, rtol=1e-11, atol=1e-13 * np.max(np.abs(rows)))
    if n_flights > 1:
        np.testing.assert_array_equal(fields[:, 0], 0.0)
    np.testing.assert_allclose(
        intensity, (np.abs(ref) ** 2).sum(axis=(1, 2)), rtol=1e-11, atol=1e-13 * intensity.max()
    )

    expected = np.full(energy.size, 3.0)
    actual = expected.copy()
    monkeypatch.setenv("PYRITE_FERRITE_GROUPED_FORMATION", "0")
    accumulate_grouped_formation(lines, d, phase, escape, coefs, bounds, grids, expected, 0.25)
    monkeypatch.setenv("PYRITE_FERRITE_GROUPED_FORMATION", "1")
    accumulate_grouped_formation(lines, d, phase, escape, coefs, bounds, grids, actual, 0.25)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13 * intensity.max())


@pytest.mark.parametrize("bad_bounds", [[], [0, 4], [0, 2, 1], [-1, 2]])
def test_ferrite_archived_group_offsets(ferrite_grouped, bad_bounds):
    # Archived three-row, two-group fixture.
    row = np.array([1.0, 2.0, 3.0])
    path = np.array([[0.0], [0.1], [0.2]])
    grid = np.array([1.0, 4.0])
    coefs = np.array([[1.0, 1j, 0.5 - 0.5j]])
    args = (
        row,
        row / 10,
        path,
        np.array([1.0, 1.1, 1.2]),
        np.array([0.5, 0.6, 0.7]),
        np.array([1e-4, 0.5, 0.6]),
        10 * row,
        row / 10,
        np.array([[0.0], [0.3], [0.4]]),
        coefs,
    )
    grids = (grid, 2 * grid, np.array([[0.01, 0.02]]))
    with pytest.raises(ValueError, match="group offsets"):
        ferrite_grouped(*args, np.asarray(bad_bounds, dtype=np.int64), *grids, FORMATION_SERIES_W2)
    out, fields = ferrite_grouped(*args, np.array([0, 2, 3]), *grids, FORMATION_SERIES_W2)
    assert fields is None
    assert (out > 0).all()


def test_grouped_default_does_not_load_wheel(monkeypatch):
    from pyrite.montecarlo.spectrum.cxr import _cpu_reduce

    def missing_wheel(*, force):
        assert force
        raise RuntimeError("wheel unavailable")

    monkeypatch.setattr(_cpu_reduce, "load_native_cpu", missing_wheel)
    monkeypatch.delenv("PYRITE_FERRITE_GROUPED_FORMATION", raising=False)
    case = _case(np.random.default_rng(1785), n_rows=4, n_flights=2, n_E=3)
    out = np.zeros(3)
    accumulate_grouped_formation(*case, out, 1.0)
    assert (out > 0).all()

    monkeypatch.setenv("PYRITE_FERRITE_GROUPED_FORMATION", "1")
    with pytest.raises(RuntimeError, match="wheel unavailable"):
        accumulate_grouped_formation(*case, out, 1.0)
