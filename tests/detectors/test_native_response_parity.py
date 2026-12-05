"""Same-machine bit parity for the EDS detector-response kernels of ``pyrite._native``.

Compares every ported Rust kernel of ``pyrite._native`` (``detectors_*``, the
`pyrite-detectors` crate) with its Python twin bit for bit:
`detector_efficiency` (with the Henke ``mu`` arrays that `_mu_total_inv_ang`
returns passed in, since the pinned EPDL dataset is not needed here),
`_gaussian_outside_mass`, `convolve_detector` on both of its paths -- including
the `scipy.ndimage.gaussian_filter1d(..., mode="constant", cval=0.0)` path,
reproduced from the disassembly of the installed `_nd_image` extension and
verified here against `gaussian_filter1d` itself on many inputs -- plus the
`pyrite._grid_semantics` helpers the paths call and the array-numeric parts of
`detectors/_si_sensor.py` and `detectors/_tabulated.py`.
"""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from pyrite import _native
from pyrite._grid_semantics import (
    is_uniform_grid,
    node_bin_edges_and_widths,
    spacing_spread,
)
from pyrite.detectors import _si_sensor
from pyrite.detectors._tabulated import TabulatedEfficiency
from pyrite.detectors.response import _gaussian_outside_mass, convolve_detector
from tests.helpers.native_parity import assert_same_bits

RNG = np.random.default_rng(20260711)


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)


# --- reference twins with injectable inputs -----------------------------------


def ref_detector_efficiency(
    E, mu_c, mu_h, mu_n, mu_o, mu_al, polymer_nm=300.0, al_nm=40.0, grid_open=0.78
):
    """`response.detector_efficiency` with the Henke `mu` arrays injected."""
    mu_poly = sum(
        count * mu for mu, count in zip((mu_c, mu_h, mu_n, mu_o), (22, 10, 2, 5), strict=True)
    )
    mu_poly = np.nan_to_num(mu_poly, nan=0.0, posinf=0.0, neginf=0.0)
    mu_al = np.nan_to_num(mu_al, nan=0.0, posinf=0.0, neginf=0.0)
    return grid_open * np.exp(-mu_poly * polymer_nm * 10.0 - mu_al * al_nm * 10.0)


def ref_poisson_expected(E, density, time_s):
    """The `expected` counts of `_si_sensor.poisson_core`."""
    _, widths = node_bin_edges_and_widths(E)
    if is_uniform_grid(E):
        widths = float(E[1] - E[0])
    density = np.asarray(density, dtype=float)
    return np.clip(density * widths * time_s, 0.0, None)


def sigma_of(fwhm_eV):
    return fwhm_eV / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def grids():
    """(uniform, non-uniform) energy grids for the parity sweeps."""
    uniform = [
        np.linspace(100.0, 20_000.0, 200),
        np.linspace(0.0, 1_000.0, 2),
        np.linspace(50.0, 50.0 + 64 * 2.5e-5, 65),  # tiny step, big node (jitter floor)
        np.linspace(1_000.0, 10_000.0, 32) + RNG.uniform(-1e-9, 1e-9, 32) * 1.0,  # jittered
    ]
    nonuniform = [
        np.geomspace(80.0, 15_000.0, 120),
        np.geomspace(50.0, 20_000.0, 500),
        np.geomspace(200.0, 8_000.0, 600),  # single-row BLAS regime (dgemv, any n)
        np.sort(RNG.uniform(100.0, 12_000.0, 257)),
    ]
    return uniform, nonuniform


def spectra(n):
    return [
        RNG.standard_normal(n) * 10.0 ** RNG.integers(-4, 4),
        np.zeros(n),
        np.ones(n),
    ]


def spike_spectrum(n):
    x = np.zeros(n)
    x[0] = 1.0e3
    x[-1] = -7.5
    if n > 2:
        x[n // 2] = 42.0
    return x


# --- module constants ---------------------------------------------------------


def test_si_sensor_constants_parity():
    assert_same_bits(_native.detectors_W_EHP_EV, _si_sensor.W_EHP_EV)
    assert_same_bits(_native.detectors_FANO_SI, _si_sensor.FANO_SI)
    assert_same_bits(_native.detectors_SI_DENSITY_G_CM3, _si_sensor.SI_DENSITY_G_CM3)
    assert_same_bits(_native.detectors_SI_A, _si_sensor.SI_A)
    assert_same_bits(_native.detectors_SI_N_PER_ANG3, _si_sensor.SI_N_PER_ANG3)


# --- grid helpers -------------------------------------------------------------


def test_node_bin_edges_and_widths_parity():
    uniform, nonuniform = grids()
    for E in uniform + nonuniform:
        edges, widths = node_bin_edges_and_widths(E)
        got_edges, got_widths = _native.detectors_node_bin_edges_and_widths(E)
        assert_same_bits(got_edges, edges)
        assert_same_bits(got_widths, widths)


def test_node_bin_edges_and_widths_errors():
    for bad in ([5.0], [5.0, 3.0, 9.0], [5.0, np.nan, 9.0], [1.0, np.inf, 3.0]):
        with pytest.raises(ValueError) as py_exc:
            node_bin_edges_and_widths(np.asarray(bad, dtype=float))
        with pytest.raises(ValueError) as native_exc:
            _native.detectors_node_bin_edges_and_widths(np.asarray(bad, dtype=float))
        assert str(native_exc.value) == str(py_exc.value)


def test_spacing_spread_and_is_uniform_parity():
    uniform, nonuniform = grids()
    extra = [
        np.array([5.0, 5.0]),  # size < 3 -> spread 0.0 -> "uniform"
        np.array([7.0]),
        np.geomspace(1.0, 1e6, 999),
        np.linspace(0.0, 1.0, 3),
    ]
    for E in uniform + nonuniform + extra:
        assert_same_bits(_native.detectors_spacing_spread(E), spacing_spread(E))
        assert _native.detectors_is_uniform_grid(E) == is_uniform_grid(E)
        assert _native.detectors_is_uniform_grid(E, 1e-6) == is_uniform_grid(E, rtol=1e-6)


# --- the gaussian_filter1d path ------------------------------------------------


def test_gaussian_filter1d_constant_parity():
    ns = [1, 2, 3, 5, 8, 17, 64, 200, 1000]
    sigmas = [1e-3, 0.1, 0.37, 0.5, 0.77, 1.0, 2.5, 7.7, 20.0, 100.0]
    for n in ns:
        for sigma in sigmas:
            for x in (RNG.standard_normal(n) * 10.0 ** RNG.integers(-3, 3), spike_spectrum(n)):
                sigma64 = np.float64(sigma)
                want = gaussian_filter1d(x, sigma64, mode="constant", cval=0.0)
                got = _native.detectors_gaussian_filter1d(x, sigma64)
                assert_same_bits(got, want)
    # NaN kernel from sigma == 0 (np.float64 path of convolve_detector)
    x = RNG.standard_normal(33)
    assert_same_bits(
        _native.detectors_gaussian_filter1d(x, np.float64(0.0)),
        gaussian_filter1d(x, np.float64(0.0), mode="constant", cval=0.0),
    )
    # multi-dimensional input, filtered along the last axis
    x = RNG.standard_normal((4, 300)) * 1e3
    for sigma in (0.5, 3.3, 40.0):
        sigma64 = np.float64(sigma)
        assert_same_bits(
            _native.detectors_gaussian_filter1d(x, sigma64),
            gaussian_filter1d(x, sigma64, mode="constant", cval=0.0),
        )


def test_gaussian_filter1d_radius_errors():
    x = np.ones(8)
    with pytest.raises(ValueError, match="cannot convert float NaN to integer"):
        _native.detectors_gaussian_filter1d(x, np.float64("nan"))
    with pytest.raises(OverflowError, match="cannot convert float infinity to integer"):
        _native.detectors_gaussian_filter1d(x, np.float64("inf"))
    with pytest.raises(ValueError, match="Radius must be a nonnegative integer"):
        _native.detectors_gaussian_filter1d(x, np.float64(-21.2))


# --- convolve_detector ---------------------------------------------------------


def test_convolve_detector_uniform_parity():
    uniform, _ = grids()
    for E in uniform:
        n = E.size
        dE = float(E[1] - E[0]) if n > 1 else 1.0
        # FWHM as multiples of dE keeps sigma in bins bounded (<= ~8500).
        fwhms = [1e-3 * dE, 0.5 * dE, 2.3548200450309493 * dE, 10.0 * dE, 500.0 * dE, 20_000.0 * dE]
        for fwhm in fwhms:
            for spec in spectra(n) + [spike_spectrum(n)]:
                want = convolve_detector(E, spec, fwhm)
                got = _native.detectors_convolve_detector(E, spec, fwhm)
                assert_same_bits(got, want)
                want_out = convolve_detector(E, spec, fwhm, return_outside=True)
                got_out = _native.detectors_convolve_detector(E, spec, fwhm, return_outside=True)
                assert_same_bits(got_out[0], want_out[0])
                assert_same_bits(got_out[1][0], want_out[1][0])
                assert_same_bits(got_out[1][1], want_out[1][1])
        # 2-D spectrum on a uniform grid
        spec2 = RNG.standard_normal((3, n))
        for fwhm in (0.5 * dE, 500.0 * dE):
            assert_same_bits(
                _native.detectors_convolve_detector(E, spec2, fwhm),
                convolve_detector(E, spec2, fwhm),
            )
            got = _native.detectors_convolve_detector(E, spec2, fwhm, return_outside=True)
            want = convolve_detector(E, spec2, fwhm, return_outside=True)
            assert_same_bits(got[0], want[0])
            assert_same_bits(got[1][0], want[1][0])
            assert_same_bits(got[1][1], want[1][1])


def test_convolve_detector_nonuniform_parity():
    _, nonuniform = grids()
    for E in nonuniform:
        n = E.size
        fwhms = [0.5, 50.0, 2_000.0]
        specs = spectra(n) + [spike_spectrum(n)]
        if n <= 512:  # multi-row BLAS regime ported up to 512 nodes
            specs.append(RNG.standard_normal((2, n)))
            specs.append(RNG.standard_normal((3, n)) * 100.0)
        for fwhm in fwhms:
            for spec in specs:
                want = convolve_detector(E, spec, fwhm)
                got = _native.detectors_convolve_detector(E, spec, fwhm)
                assert_same_bits(got, want)
                want_out = convolve_detector(E, spec, fwhm, return_outside=True)
                got_out = _native.detectors_convolve_detector(E, spec, fwhm, return_outside=True)
                assert_same_bits(got_out[0], want_out[0])
                assert_same_bits(got_out[1][0], want_out[1][0])
                assert_same_bits(got_out[1][1], want_out[1][1])


def test_convolve_detector_unported_regime_refuses():
    # More than one spectrum row on a nonuniform grid wider than 512 nodes is
    # OpenBLAS's packed dgemm, which the port does not reproduce: refuse.
    E = np.geomspace(100.0, 20_000.0, 600)
    spec = np.ones((2, 600))
    with pytest.raises(ValueError, match="exceeds the ported BLAS regime"):
        _native.detectors_convolve_detector(E, spec, 100.0)
    # A single row is the ported dgemv regime and must match.
    assert_same_bits(
        _native.detectors_convolve_detector(E, spec[0], 100.0),
        convolve_detector(E, spec[0], 100.0),
    )


def test_convolve_detector_errors():
    E = np.linspace(100.0, 1_000.0, 16)
    spec = np.ones(16)
    with pytest.raises(IndexError, match="index 1 is out of bounds for axis 0 with size 1"):
        _native.detectors_convolve_detector(np.array([5.0]), np.ones(1), 10.0)
    with pytest.raises(
        ValueError, match="energy-grid nodes must be finite and strictly increasing"
    ):
        _native.detectors_convolve_detector(np.array([5.0, 3.0, 9.0]), np.ones(3), 10.0)
    with pytest.raises(ValueError, match="cannot convert float NaN to integer"):
        _native.detectors_convolve_detector(E, spec, float("nan"))
    with pytest.raises(OverflowError, match="cannot convert float infinity to integer"):
        _native.detectors_convolve_detector(E, spec, float("inf"))
    with pytest.raises(ValueError, match="Radius must be a nonnegative integer"):
        _native.detectors_convolve_detector(E, spec, -5_000.0)
        # (sigma in bins is about -35 here, so the radius rule goes negative)
    with pytest.raises(ValueError, match="spec last dimension"):
        _native.detectors_convolve_detector(E, np.ones(15), 10.0)


# --- _gaussian_outside_mass ----------------------------------------------------


def test_gaussian_outside_mass_parity():
    uniform, nonuniform = grids()
    for E in uniform + nonuniform:
        n = E.size
        for fwhm in (0.5, 100.0, 5_000.0):
            sigma = sigma_of(fwhm)
            for values in (np.ones(n), RNG.standard_normal(n), spike_spectrum(n)):
                want = _gaussian_outside_mass(E, values, sigma)
                got = _native.detectors_gaussian_outside_mass(E, values, sigma)
                assert_same_bits(got[0], want[0])
                assert_same_bits(got[1], want[1])
            values2 = RNG.standard_normal((3, n))
            want = _gaussian_outside_mass(E, values2, sigma)
            got = _native.detectors_gaussian_outside_mass(E, values2, sigma)
            assert_same_bits(got[0], want[0])
            assert_same_bits(got[1], want[1])


# --- detector_efficiency -------------------------------------------------------


def test_detector_efficiency_parity():
    E = np.linspace(0.0, 20_000.0, 150)  # includes the E=0 node (mu NaN below the EPDL floor)
    n = E.size
    base = np.abs(RNG.standard_normal((5, n))) * 1e-3
    mu_c, mu_h, mu_n, mu_o, mu_al = base
    mu_c[0] = np.nan  # below the 1 eV EPDL floor
    mu_al[0] = np.nan
    mu_h[1] = np.inf
    mu_n[2] = -np.inf
    mu_o[3] = -np.nan
    mu_al[4] = 0.0
    for polymer_nm in (0.0, 300.0, 1_000.0):
        for al_nm in (0.0, 40.0, 250.0):
            for grid_open in (0.0, 0.78, 1.0):
                want = ref_detector_efficiency(
                    E, mu_c, mu_h, mu_n, mu_o, mu_al, polymer_nm, al_nm, grid_open
                )
                got = _native.detectors_detector_efficiency(
                    E, mu_c, mu_h, mu_n, mu_o, mu_al, polymer_nm, al_nm, grid_open
                )
                assert_same_bits(got, want)
    # random mu arrays, default window parameters
    mus = np.abs(RNG.standard_normal((5, 64))) * 1e-2 + 1e-6
    E2 = np.linspace(1.0, 30_000.0, 64)
    want = ref_detector_efficiency(E2, *mus)
    got = _native.detectors_detector_efficiency(E2, *mus)
    assert_same_bits(got, want)
    # 2-D energy array (shaped like E_eV)
    E3 = RNG.uniform(100.0, 5_000.0, (4, 9))
    E3.sort(axis=-1)
    mus3 = np.abs(RNG.standard_normal((5,) + E3.shape)) * 1e-3
    want = ref_detector_efficiency(E3, *mus3)
    got = _native.detectors_detector_efficiency(E3, *mus3)
    assert_same_bits(got, want)


# --- _si_sensor numeric parts ---------------------------------------------------


def test_prep_spectrum_parity():
    E = np.linspace(100.0, 10_000.0, 32)
    spec = RNG.standard_normal(32)
    spec[3] = np.nan
    spec[5] = np.inf
    spec[7] = -np.inf
    spec[9] = -0.0
    want = _si_sensor.prep_spectrum(spec, E, "pyrite.detectors.timepix_response")
    got = _native.detectors_prep_spectrum(spec, E, "pyrite.detectors.timepix_response")
    assert_same_bits(got, want)
    bad = RNG.standard_normal((2, 32))
    with pytest.raises(ValueError) as py_exc:
        _si_sensor.prep_spectrum(bad, E, "pyrite.detectors.timepix_response")
    with pytest.raises(ValueError) as native_exc:
        _native.detectors_prep_spectrum(bad, E, "pyrite.detectors.timepix_response")
    assert str(native_exc.value) == str(py_exc.value)


def test_poisson_expected_parity():
    uniform, nonuniform = grids()
    for E in uniform + nonuniform:
        n = E.size
        for time_s in (0.0, 1.0, 37.5):
            for density in (
                RNG.standard_normal(n) * 1e4,
                -np.abs(RNG.standard_normal(n)),
                np.full(n, np.nan),
            ):
                want = ref_poisson_expected(E, density, time_s)
                got = _native.detectors_poisson_expected(E, density, time_s)
                assert_same_bits(got, want)
    with pytest.raises(ValueError) as py_exc:
        _native.detectors_poisson_expected(np.linspace(1.0, 100.0, 8), np.ones(7), 1.0)
    assert "detected density shape (7,) != energy grid (8,)" in str(py_exc.value)


# --- _tabulated numeric parts ---------------------------------------------------


def test_tabulated_call_and_covers_parity():
    curve = TabulatedEfficiency(
        energy_eV=(100.0, 284.0, 532.0, 1_000.0, 5_000.0),
        value=(0.0, 0.42, 0.91, 0.5, 1.0),
        name="test",
    )
    energy = np.asarray(curve.energy_eV)
    value = np.asarray(curve.value)
    queries = np.concatenate(
        (
            RNG.uniform(50.0, 6_000.0, 500),
            energy,  # exact knots
            np.nextafter(energy, -np.inf),
            np.nextafter(energy, np.inf),
            [np.nan, -0.0, 0.0, 99.999, 5_000.001],
        )
    )
    want = curve(queries)
    got = _native.detectors_tabulated_call(queries, energy, value)
    assert_same_bits(got, want)
    want2d = curve(queries.reshape(8, -1))
    got2d = _native.detectors_tabulated_call(queries.reshape(8, -1), energy, value)
    assert_same_bits(got2d, want2d)
    low, high = curve.band_eV
    want_covers = curve.covers(queries)
    got_covers = _native.detectors_tabulated_covers(queries, low, high)
    assert got_covers.shape == want_covers.shape
    assert bool((got_covers == want_covers).all())
