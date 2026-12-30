"""Closed-form ``sinc^2`` bin integration (issue #116).

Pins the antiderivative and its ``Si`` evaluator, the mass identity on uniform
and windowed grids, both limits, the ``mc_cxr_spectrum`` opt-in on both routes, the
explicit refusals, and that node sampling stays the default.

Validation: sinc-bin-integration
"""

import contextlib

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import sici

from pyrite._backend import REAL
from pyrite._cxr_windows import FeatureSeed, build_window_plan
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.characteristic import _energy_bin_edges_and_widths
from pyrite.montecarlo.spectrum.cxr import (
    SpectrumRequest,
    _accumulate_batched,
    _accumulate_per_hkl,
    _finalize_spectrum,
    _policy,
    _prepare_spectrum,
)
from pyrite.montecarlo.spectrum.cxr import _bin_quadrature as bq
from pyrite.montecarlo.spectrum.cxr._cpu_reduce import numpy_backend
from tests.helpers import host_backend_only, real_eps, scaled_rtol, to_device, to_host
from tests.helpers.backend import IS_FLOAT32
from tests.helpers.runner import interpreted_cpu
from tests.montecarlo.spectrum.test_spectrum_phases import B_ANG2, CRYSTAL, HKL, N_HAT, _segments

# The #116 acceptance spacings: the catalog's 3 eV and an eighth of it.
SPACINGS_EV = (3.0, 0.375)
# Lines chosen to cover a narrow (a = 1e3/eV), a resolved, and a broad profile,
# one centred on a bin edge, one near each window end.
A_WIDTH = np.array([1.0e3, 30.0, 3.0, 0.5, 30.0])
E_RES = np.array([8500.1, 8501.0, 8003.3, 8998.0, 8000.0])


def _uniform_axis(spacing, start=8000.0, stop=8999.0):
    """Nodes whose bins tile exactly ``[start, stop]`` (a whole number of bins)."""
    count = round((stop - start) / spacing)
    return start + (np.arange(count) + 0.5) * spacing


def _windowed_axis():
    """A #101 piecewise axis: 3 eV backbone with two fine windows."""
    seeds = [
        FeatureSeed("test", "a", 8500.0, 5.0, 5.0, 0.01),
        FeatureSeed("test", "b", 8003.0, 20.0, 20.0, 0.2),
    ]
    return build_window_plan(7990.0, 9010.0, 3.0, seeds).coordinates()


# ---- antiderivative -----------------------------------------------------------
@pytest.mark.parametrize("x", [0.0, 1.0e-9, 0.3, 1.0, 2.5, 7.3, 40.0, -0.7, -4.1])
def test_antiderivative_matches_quadrature(x):
    reference = quad(lambda u: np.sinc(u) ** 2, 0.0, x, limit=400, epsabs=1e-15)[0]
    assert float(bq.sincsq_antiderivative(x)) == pytest.approx(reference, abs=5e-14)


def test_antiderivative_is_odd_and_tends_to_one_half():
    x = np.array([1.0e3, 1.0e6, 1.0e12])
    assert np.all(np.abs(bq.sincsq_antiderivative(x) - 0.5) <= 1.0 / x)
    np.testing.assert_array_equal(bq.sincsq_antiderivative(-x), -bq.sincsq_antiderivative(x))


def test_the_handoff_formula_is_wrong_by_a_factor_two_in_si():
    """Guard against the #101 handoff's ``Si(2 pi u)/(2 pi)`` spelling."""
    x = 3.0
    handoff = sici(2 * np.pi * x)[0] / (2 * np.pi) - np.sin(np.pi * x) ** 2 / (np.pi**2 * x)
    reference = quad(lambda u: np.sinc(u) ** 2, 0.0, x, limit=400)[0]
    assert abs(handoff - reference) > 0.2
    assert float(bq.sincsq_antiderivative(x)) == pytest.approx(reference, abs=1e-13)


def test_si_asymptotic_branch_joins_the_library_branch():
    t = np.array([48.0, 60.0, 200.0])
    # Below ~1e3 the library subtraction still has ~1e-13 relative accuracy.
    np.testing.assert_allclose(bq.si_minus_half_pi(t), sici(t)[0] - np.pi / 2, rtol=1e-12)
    below = np.nextafter(48.0, 0.0)
    assert float(bq.si_minus_half_pi(below)) == pytest.approx(
        float(bq.si_minus_half_pi(48.0)), abs=1e-14
    )


def test_tail_complement_has_no_cancellation_far_out():
    """``R(x) = -1/(2 pi^2 x) (1 + O(1/x))``: relative accuracy, not just absolute.

    Subtracting ``F`` from ``1/2`` would leave only ``eps / R ~ 1e-6`` relative
    accuracy at ``x = 1e10``; the tail form keeps the ``O(1/x)`` correction.
    """
    x = np.array([1.0e4, 1.0e7, 1.0e10])
    relative = bq.sincsq_tail(x) * (-2 * np.pi**2 * x) - 1.0
    assert np.all(np.abs(relative) <= 1.0 / x)


# ---- mass identity ------------------------------------------------------------
@pytest.mark.parametrize("spacing", SPACINGS_EV)
def test_bin_masses_sum_to_the_whole_line_minus_the_reported_truncation(spacing):
    edges, _ = _energy_bin_edges_and_widths(_uniform_axis(spacing))
    masses = bq.sincsq_bin_masses(A_WIDTH, E_RES, edges)
    captured, truncated = bq.sincsq_window_mass(A_WIDTH, E_RES, edges)
    np.testing.assert_allclose(masses.sum(axis=1) + truncated, np.pi / A_WIDTH, rtol=1e-14)
    np.testing.assert_allclose(masses.sum(axis=1), captured, rtol=1e-14)
    assert np.all(truncated >= 0.0)


def test_bin_mass_is_independent_of_spacing():
    coarse, fine = (
        bq.sincsq_bin_masses(A_WIDTH, E_RES, _energy_bin_edges_and_widths(_uniform_axis(s))[0])
        for s in SPACINGS_EV
    )
    np.testing.assert_allclose(coarse.sum(axis=1), fine.sum(axis=1), rtol=1e-13)
    # Eight fine bins tile each coarse bin exactly, so the masses nest too.
    np.testing.assert_allclose(
        fine.reshape(fine.shape[0], -1, 8).sum(axis=2), coarse, rtol=1e-9, atol=1e-15
    )


def test_mass_identity_holds_on_a_nonuniform_windowed_grid():
    grid = _windowed_axis()
    assert np.ptp(np.diff(grid)) > 1.0, "the axis must really be nonuniform"
    edges, widths = _energy_bin_edges_and_widths(grid)
    masses = bq.sincsq_bin_masses(A_WIDTH, E_RES, edges)
    _, truncated = bq.sincsq_window_mass(A_WIDTH, E_RES, edges)
    np.testing.assert_allclose(masses.sum(axis=1) + truncated, np.pi / A_WIDTH, rtol=1e-14)
    # the density written into the spectrum is the mass per bin width
    density = bq._host_bin_mean(A_WIDTH, E_RES, edges, 1.0 / widths)
    np.testing.assert_allclose(density * widths, masses, rtol=1e-12, atol=1e-18)


# ---- limits -------------------------------------------------------------------
def test_vanishing_bin_width_recovers_node_sampling():
    grid = np.linspace(8000.0, 8010.0, 200_001)
    edges, widths = _energy_bin_edges_and_widths(grid)
    mean = bq._host_bin_mean([2.0], [8005.1234], edges, 1.0 / widths)[0]
    node = np.sinc(2.0 * (grid - 8005.1234) / np.pi) ** 2
    np.testing.assert_allclose(mean, node, atol=1e-8)


def test_infinite_width_parameter_puts_all_mass_in_the_resonance_bin():
    edges, _ = _energy_bin_edges_and_widths(np.arange(8000.0, 8010.0, 1.0))
    fractions = []
    for a_width in (1.0e1, 1.0e3, 1.0e6):
        masses = bq.sincsq_bin_masses([a_width], [8004.3], edges)[0]
        assert int(masses.argmax()) == 4  # bin [8003.5, 8004.5]
        fractions.append(masses.max() / (np.pi / a_width))
    assert fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(1.0, abs=1e-5)


# ---- mc_cxr_spectrum opt-in -------------------------------------------------------
_KW = {"crystal": CRYSTAL, "hkl_list": [HKL], "B_ang2": B_ANG2, "n_hat": N_HAT}


def _long_flights():
    """Long flights: a sinc feature far narrower than 3 eV, so nodes alias."""
    segs = _segments(8, n_elec=2)
    segs["L_ang"] = np.full(8, 2000.0)
    return segs


def _yield(grid, spec):
    return float(np.sum(to_host(spec) * _energy_bin_edges_and_widths(grid)[1]))


def test_bin_mean_yield_is_spacing_independent_where_node_sampling_aliases():
    segs = _long_flights()
    dense = _uniform_axis(0.002, 701.0, 1499.0)
    # Exact node reference: the default support window adds ~1e-5 tail error.
    reference = _yield(dense, mc_cxr_spectrum(segs, dense, node_support_cutoff=None, **_KW))
    for spacing in SPACINGS_EV:
        grid = _uniform_axis(spacing, 701.0, 1499.0)
        binned = _yield(grid, mc_cxr_spectrum(segs, grid, line_quadrature="bin-mean", **_KW))
        # float32 casts the dense reference's nodes by up to an ulp.
        assert binned == pytest.approx(reference, rel=1e-3 if IS_FLOAT32 else 1e-5)
    coarse = _uniform_axis(3.0, 701.0, 1499.0)
    aliased = _yield(coarse, mc_cxr_spectrum(segs, coarse, **_KW))
    assert abs(aliased / reference - 1.0) > 1e-2, "fixture no longer aliases"


def test_node_quadrature_is_the_unchanged_default():
    segs = _long_flights()
    grid = _uniform_axis(3.0, 701.0, 1499.0)
    np.testing.assert_array_equal(
        to_host(mc_cxr_spectrum(segs, grid, **_KW)),
        to_host(mc_cxr_spectrum(segs, grid, line_quadrature="node", **_KW)),
    )


def test_per_hkl_and_batched_routes_agree_under_bin_mean():
    grid = _uniform_axis(3.0, 701.0, 1499.0)
    request = SpectrumRequest(
        segments=_long_flights(), E_grid_eV=grid, line_quadrature="bin-mean", **_KW
    )
    batched = _prepare_spectrum(request)
    _accumulate_batched(batched)
    per_hkl = _prepare_spectrum(request)
    _accumulate_per_hkl(per_hkl)
    np.testing.assert_allclose(
        to_host(_finalize_spectrum(batched)),
        to_host(_finalize_spectrum(per_hkl)),
        rtol=max(1e-10, 500.0 * float(np.finfo(REAL).eps)),
        atol=0.0,
    )


def test_batched_fp64_device_bin_mean_uses_fourier_queue(monkeypatch):
    from pyrite._backend import xp
    from pyrite.montecarlo.spectrum.cxr import _batched

    if getattr(xp, "__name__", "") != "cupy" or IS_FLOAT32:
        pytest.skip("Device FP64 bin-mean routing")
    if not bq.fourier_backend_available():
        pytest.skip("Device Fourier reducer unavailable")

    grid = _uniform_axis(3.0, 701.0, 1499.0)
    with bq.bin_reduction_override("auto"):
        dense = to_host(mc_cxr_spectrum(_long_flights(), grid, line_quadrature="bin-mean", **_KW))

    def reject_dense(*args, **kwargs):
        pytest.fail("FP64 batch used dense bin integration on a uniform axis")

    monkeypatch.setattr(_batched, "sincsq_bin_lineshape", reject_dense)
    queued = to_host(mc_cxr_spectrum(_long_flights(), grid, line_quadrature="bin-mean", **_KW))
    peak = np.max(dense)
    assert peak > 0
    np.testing.assert_allclose(queued, dense, rtol=0, atol=2.5e-5 * peak)


def _reduction_tolerance(reduction, grid, rtol):
    """Exact-route ``rtol``, or the Fourier route's per-peak ``residual_tol`` budget.

    ``None`` keeps the default, which is the Fourier route on uniform CUDA axes
    (#1192). Its ``residual_tol`` is per line peak, so many spread lines sum to
    a few 1e-6 of the spectrum peak (5e-6 here, 8e-6 on layered g30); the gate
    is the near/far route's own pointwise far-envelope allowance, 2.5e-5.
    """
    edges = _energy_bin_edges_and_widths(grid)[0]
    with bq.bin_reduction_override(reduction) if reduction else contextlib.nullcontext():
        fourier = bq.resolve_bin_reduction(edges)[0] in ("fourier", "segmented")
        if numpy_backend():  # the host Fourier route (#1230)
            fourier = bq.resolve_host_bin_reduction(edges) is not None
    return (
        (lambda ref: {"rtol": 0.0, "atol": 2.5e-5 * np.max(np.abs(ref))})
        if fourier
        else (lambda ref: {"rtol": rtol, "atol": 0.0})
    )


@pytest.mark.parametrize("reduction", ["auto", None])
def test_fused_and_fallback_routes_agree(monkeypatch, reduction):
    """Off CUDA float32 both spellings take the fallback; on it, the fused kernel."""
    grid = _uniform_axis(3.0, 701.0, 1499.0)
    tol = _reduction_tolerance(reduction, grid, scaled_rtol(1e-12, eps_multiple=64.0))
    with bq.bin_reduction_override(reduction) if reduction else contextlib.nullcontext():
        fused = to_host(mc_cxr_spectrum(_long_flights(), grid, line_quadrature="bin-mean", **_KW))
    monkeypatch.setattr(_policy, "_USE_JIT_CXR_REDUCTION", False)
    with bq.bin_reduction_override(reduction) if reduction else contextlib.nullcontext():
        fallback = to_host(
            mc_cxr_spectrum(_long_flights(), grid, line_quadrature="bin-mean", **_KW)
        )
    np.testing.assert_allclose(fused, fallback, **tol(fallback))


@pytest.mark.parametrize("reduction", ["auto", None])
def test_components_are_supported_and_sum_to_the_total_parts(reduction):
    grid = _uniform_axis(3.0, 701.0, 1499.0)
    tol = _reduction_tolerance(reduction, grid, scaled_rtol(1e-12, eps_multiple=8.0))
    with bq.bin_reduction_override(reduction) if reduction else contextlib.nullcontext():
        total = to_host(mc_cxr_spectrum(_long_flights(), grid, line_quadrature="bin-mean", **_KW))
        both = mc_cxr_spectrum(
            _long_flights(), grid, line_quadrature="bin-mean", components=True, **_KW
        )
    np.testing.assert_allclose(to_host(both[0]), total, **tol(total))
    assert np.all(to_host(both[1]) >= 0.0) and np.all(to_host(both[2]) >= 0.0)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"coherent": True}, "incoherent-only"),
        ({"sinc_cutoff": 30.0}, "sinc_cutoff"),
        ({"line_quadrature": "trapezoid"}, "line_quadrature must be one of"),
    ],
)
def test_unsupported_combinations_are_refused(over, match):
    kw = {"line_quadrature": "bin-mean", **over}
    with pytest.raises(ValueError, match=match):
        mc_cxr_spectrum(_long_flights(), _uniform_axis(3.0, 701.0, 1499.0), **_KW, **kw)


@host_backend_only("flight-grouped reduction is host-only")
def test_numerical_substeps_are_refused():
    with pytest.raises(ValueError, match="numerical substeps"):
        mc_cxr_spectrum(
            _segments(flights=True),
            _uniform_axis(3.0, 701.0, 1499.0),
            line_quadrature="bin-mean",
            **_KW,
        )


def test_host_evaluator_blocks_do_not_change_the_result(monkeypatch):
    grid = _uniform_axis(3.0, 701.0, 1499.0)
    edges, inv_width = bq.bin_axis(grid)
    a = to_device(np.linspace(0.5, 50.0, 7), REAL)
    e_r = to_device(np.linspace(800.0, 1400.0, 7), REAL)
    whole = bq.sincsq_bin_lineshape(a, e_r, edges, inv_width)
    monkeypatch.setattr(bq, "_HOST_BLOCK_ELEMENTS", 2 * grid.size)
    np.testing.assert_array_equal(
        to_host(bq.sincsq_bin_lineshape(a, e_r, edges, inv_width)), to_host(whole)
    )


# Far-field envelope beyond BIN_MEAN_EXACT_WIDTHS (Validation: sinc-bin-far-envelope)


def _hybrid_population(seed=5, count=200):
    rng = np.random.default_rng(seed)
    width = np.exp(rng.uniform(np.log(0.05), np.log(30.0), count))
    return np.pi / width, rng.uniform(3000.0, 17000.0, count), width


@pytest.mark.slow
@pytest.mark.parametrize("step", [0.5, 3.0])
@pytest.mark.parametrize("exact_widths", [16.0, bq.BIN_MEAN_EXACT_WIDTHS])
def test_far_envelope_yield_error_stays_inside_its_bound(step, exact_widths):
    """Per-line yield change <= 3/(2 pi^3 K^2); pointwise <= 1/(pi^2 K^2) of the peak."""
    grid = np.arange(0.0, 20000.0 + step / 2, step)
    edges, widths = _energy_bin_edges_and_widths(grid)
    a, e_r, width = _hybrid_population()
    exact = bq._host_bin_mean(a, e_r, edges, 1.0 / widths)
    hybrid = bq._host_bin_mean(a, e_r, edges, 1.0 / widths, exact_widths=exact_widths)
    yield_error = np.abs(((hybrid - exact) * widths).sum(axis=1)) / width
    assert yield_error.max() <= 3.0 / (2.0 * np.pi**3 * exact_widths**2)
    assert np.abs(hybrid - exact).max() <= 1.0 / (np.pi**2 * exact_widths**2)


def test_far_envelope_leaves_near_bins_exact_and_uses_the_closed_form_beyond():
    grid = np.arange(0.0, 2000.0, 0.5)
    edges, widths = _energy_bin_edges_and_widths(grid)
    a, e_r = np.array([np.pi / 2.0]), np.array([1000.3])
    exact = bq._host_bin_mean(a, e_r, edges, 1.0 / widths)[0]
    hybrid = bq._host_bin_mean(a, e_r, edges, 1.0 / widths, exact_widths=64.0)[0]
    x = (edges - e_r[0]) / 2.0
    far = (x[:-1] >= 64.0) | (x[1:] <= -64.0)
    assert far.any() and (~far).any()
    np.testing.assert_array_equal(hybrid[~far], exact[~far])
    np.testing.assert_allclose(
        hybrid[far], 1.0 / (2.0 * np.pi**2 * x[:-1][far] * x[1:][far]), rtol=1e-6
    )


def test_production_lineshape_defaults_to_the_far_envelope():
    grid = np.arange(0.0, 2000.0, 0.5)
    edges, inv_width = bq.bin_axis(grid)
    a, e_r = np.array([np.pi / 2.0]), np.array([1000.3])
    # The production kernel takes device line arrays; the host reference takes host ones.
    a_dev, e_dev = to_device(a), to_device(e_r)
    default = to_host(bq.sincsq_bin_lineshape(a_dev, e_dev, edges, inv_width))
    hybrid = bq._host_bin_mean(
        a, e_r, to_host(edges), to_host(inv_width), exact_widths=bq.BIN_MEAN_EXACT_WIDTHS
    )
    exact = to_host(bq.sincsq_bin_lineshape(a_dev, e_dev, edges, inv_width, exact_widths=None))
    # The kernel takes the bin edges in REAL: rounding E ~ 1 keV to float32 moves an
    # edge by eps*E_res eV, i.e. eps*E_res/2 half-widths of this line (x = dE/2),
    # an absolute error of that size on the unit-scale lineshape (observed 1e-5).
    atol = 1.0 * real_eps() * float(e_r[0]) / 2.0 * float(default.max()) if IS_FLOAT32 else 0.0
    np.testing.assert_allclose(default, hybrid.astype(default.dtype), rtol=1e-6, atol=atol)
    assert not np.array_equal(default, exact)


@pytest.mark.parametrize("exact_widths", [16.0, bq.BIN_MEAN_EXACT_WIDTHS])
def test_far_envelope_bound_holds_at_mev_resonances_on_narrow_lines(exact_widths):
    """E_res / w ~ 1.6e8: the resonance and edges must keep their float32
    remainders, or the far set shifts by ulp(E_res)/w widths (fresh-context
    verification, #192)."""
    # Far bins on one side only, so a shifted far set cannot cancel across sides.
    width = np.array([0.01, 0.02, 0.05])
    e_r = np.array([1_600_000.0123, 1_600_000.0567, 1_600_000.0901])
    grid = np.arange(1_599_999.9, 1_600_020.0, 0.005)
    edges, widths = _energy_bin_edges_and_widths(grid)
    a = np.pi / width
    exact = bq._host_bin_mean(a, e_r, edges, 1.0 / widths)
    hybrid = bq._host_bin_mean(a, e_r, edges, 1.0 / widths, exact_widths=exact_widths)
    yield_error = np.abs(((hybrid - exact) * widths).sum(axis=1)) / width
    assert yield_error.max() <= 3.0 / (2.0 * np.pi**3 * exact_widths**2)
    # A dropped edge remainder mostly telescopes out of the yield but not per bin.
    assert np.abs(hybrid - exact).max() <= 1.0 / (np.pi**2 * exact_widths**2)


def test_far_envelope_never_claims_the_core_of_a_sub_mev_width_line():
    """w = 0.1 meV at 1.6 MeV: ulp(E)/w ~ 1250 widths. Without the edge
    float32 remainders every edge collapses onto one head, ~123 widths from the
    resonance, and the resonance bins would classify as far."""
    width, e_r = np.array([0.0001]), np.array([1_600_000.01234])
    grid = np.arange(1_600_000.0, 1_600_000.05, 0.00005)
    edges, widths = _energy_bin_edges_and_widths(grid)
    a = np.pi / width
    exact = bq._host_bin_mean(a, e_r, edges, 1.0 / widths)
    hybrid = bq._host_bin_mean(a, e_r, edges, 1.0 / widths, exact_widths=64.0)
    assert np.abs(hybrid - exact).max() <= 1.0 / (np.pi**2 * 64.0**2)


# SymPy 1.12 calls this deprecated mpmath 1.4 helper for every evalf.
@pytest.mark.filterwarnings(
    "ignore:bitcount function is deprecated:DeprecationWarning:mpmath.libmp.libintmath"
)
def test_midpoint_series_symbolic_reference():
    """Validation: sinc-bin-midpoint-series. Derive the weights and check the FP64 mirror."""
    sp = pytest.importorskip("sympy")
    x, width, u = sp.symbols("x width u")
    # Integrate the Taylor basis with u = (x - xc) / width. The Jacobian
    # cancels the division by width in the bin mean.
    half = sp.Rational(1, 2)
    moments = [sp.integrate(u**k / sp.factorial(k), (u, -half, half)) for k in range(9)]
    assert moments[1::2] == [0] * 4
    assert moments[::2] == [sp.Rational(1, d) for d in (1, 24, 1920, 322560, 92897280)]

    # Bound the omitted Taylor remainder at the closest admissible edge.
    # Use pi < 22/7 so the Leibniz bound stays rational throughout.
    max_width = sp.Rational(1, 10)
    assert (bq._SERIES_MIN_X, bq._SERIES_MAX_DX) == (2, float(max_width))
    edge = 2 - max_width / 2
    omega = 2 * sp.Rational(22, 7)
    bound = sum(
        sp.binomial(8, j) * (omega ** (8 - j) if j < 8 else 2) * sp.factorial(j + 1) / edge**j
        for j in range(9)
    )
    assert moments[8] * max_width**8 * bound * (2 / edge) ** 2 < sp.Rational(25, 10**10)

    # Differentiate the squared sinc directly, without the mirror's trig identities.
    f = (sp.sin(sp.pi * x) / (sp.pi * x)) ** 2
    series = sum(moments[k] * sp.diff(f, x, k) * width**k for k in range(0, 7, 2))
    for center in (2, sp.Rational(-17, 8), sp.Rational(5, 2), sp.Rational(255, 4)):
        polynomial = series.subs(x, center)
        xc = float(center)
        envelope = 1 / (2 * np.pi**2 * xc**2)
        # Allow for FP64 arithmetic and phase rounding growing as pi * |xc|.
        # Scale by the envelope so the check also makes sense at sinc zeros.
        tol = 32 * np.finfo(float).eps * (1 + np.pi * abs(xc)) * envelope
        for dx in (max_width, sp.Rational(1, 32), sp.Rational(1, 2**20)):
            reference = float(polynomial.subs(width, dx).evalf(40))
            actual = bq.sincsq_midpoint_mean(xc, float(dx))
            assert abs(actual - reference) <= tol, (center, dx)


def test_midpoint_series_matches_the_bin_integral_inside_its_window():
    """Validation: sinc-bin-midpoint-series -- the series mean of a narrow bin
    agrees with the adaptive-quadrature bin integral to below 2.5e-9 of the
    envelope 1/(2 pi^2 x^2) across the window, including bins on sinc^2 zeros."""
    rng = np.random.default_rng(1003)
    n = 120
    xc = rng.uniform(bq._SERIES_MIN_X, 64.0, n) * rng.choice([-1.0, 1.0], n)
    # Below ~1e-4 lobes the float64 quadrature reference itself loses ~1e-9 of
    # the envelope (sin(pi x) phase error at |x| ~ 40); 40-digit mpmath shows
    # the series is right there (5e-15).
    dx = 10.0 ** rng.uniform(-4.0, np.log10(bq._SERIES_MAX_DX), n)
    dx[:20] = bq._SERIES_MAX_DX
    xc[20:40] = np.round(xc[20:40])  # bins centred on zeros of sinc^2
    xc[40] = bq._SERIES_MIN_X
    series = bq.sincsq_midpoint_mean(xc, dx)
    for k in range(n):
        lo, hi = xc[k] - dx[k] / 2, xc[k] + dx[k] / 2
        envelope = 1.0 / (2.0 * np.pi**2 * xc[k] ** 2)
        tol = 1e-12 * envelope * dx[k]
        exact = quad(lambda x: np.sinc(x) ** 2, lo, hi, epsabs=tol, epsrel=1e-11)[0] / dx[k]
        assert abs(series[k] - exact) <= 2.5e-9 * envelope


# ---- host segmented queue on non-uniform axes (#1390) --------------------------
def test_host_segmented_queue_matches_exact_and_near_far_bin_means_per_run():
    """Queued per-target sums: Fourier runs = exact bin means, the rest = dense near/far.

    The #101 windowed axis has uniform runs (Fourier sub-axes) and short
    joins (numba near/far, FP64 rounding of ``_host_bin_mean``).

    Validation: cxr-line-fourier-reduction, sinc-bin-far-envelope
    """
    from pyrite.montecarlo.spectrum.cxr._bin_queue import HostSegmentedLineQueues

    grid = _windowed_axis()
    edges, widths = _energy_bin_edges_and_widths(grid)
    rng = np.random.default_rng(1390)
    # Mode count grows inversely with the narrowest line. Keep sub-bin
    # lines on the 3 eV backbone in Python and the 1 meV stress case in JIT.
    n, minimum_eV = (48, 0.1) if interpreted_cpu() else (600, 1e-3)
    E = np.r_[rng.uniform(7980.0, 9020.0, n - 4), 8500.0, 8003.0, 2e4, 100.0]
    a = np.pi / np.exp(rng.uniform(np.log(minimum_eV), np.log(50.0), n))
    w = rng.uniform(-1.0, 1.0, n)
    w[::7] = 0.0
    first, second = np.zeros(grid.size), np.zeros(grid.size)
    # Only the second add crosses the threshold. It also adds another target.
    split = n // 3
    queues = HostSegmentedLineQueues(edges, 1.0 / widths, flush_lines=5 * n // 12)
    fourier = np.zeros(grid.size, dtype=bool)
    for start, stop, axis in queues._runs:
        fourier[start:stop] = axis is not None
    assert fourier.any() and not fourier.all()
    mask = np.ones(n, dtype=bool)
    queues.add([(w[:split], first)], E[:split], a[:split], mask[:split])
    queues.add([(w[split:], first), (2 * w[split:], second)], E[split:], a[split:], mask[split:])
    queues.flush()
    near_far = bq._host_bin_mean(a, E, edges, 1.0 / widths, bq.BIN_MEAN_EXACT_WIDTHS)
    exact = bq._host_bin_mean(a, E, edges, 1.0 / widths)
    for got, weights, lines in (
        (first, w, slice(None)),
        (second, 2 * w[split:], slice(split, None)),
    ):
        peak = np.abs(weights @ exact[lines]).max()
        diff = np.abs(got - weights @ exact[lines])[fourier]
        assert diff.max() <= 5e-6 * peak
        diff = np.abs(got - weights @ near_far[lines])[~fourier]
        assert diff.max() <= 1e-12 * peak


@host_backend_only("the host segmented queue is the NumPy backend's route")
@pytest.mark.parametrize("route", ["batched", "per_hkl"])
def test_nonuniform_bin_mean_spectrum_takes_the_queue_and_matches_dense(route):
    """Default host routing on a non-uniform axis equals the dense override (#1390).

    A geometric axis has no uniform run, so every bin takes near/far.

    Validation: sinc-bin-integration
    """
    from pyrite.montecarlo.spectrum.cxr._bin_queue import (
        HostSegmentedLineQueues,
        open_bin_line_queues,
    )

    grid = np.geomspace(701.0, 1499.0, 401)
    request = SpectrumRequest(
        segments=_long_flights(), E_grid_eV=grid, line_quadrature="bin-mean", **_KW
    )
    accumulate = _accumulate_batched if route == "batched" else _accumulate_per_hkl
    probe = _prepare_spectrum(request)
    open_bin_line_queues(probe)
    assert isinstance(probe.bin_line_queues, HostSegmentedLineQueues)
    queued = _prepare_spectrum(request)
    accumulate(queued)
    with bq.bin_reduction_override("auto"):
        dense = _prepare_spectrum(request)
        accumulate(dense)
    ref = to_host(_finalize_spectrum(dense))
    got = to_host(_finalize_spectrum(queued))
    assert np.abs(ref).max() > 0.0
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-12 * np.abs(ref).max())
