"""The private ``PYRITE_KERNEL_BACKEND`` selector on the CPU spectrum kernels.

``rust`` routes the entry kernels the spectrum orchestration calls to their
``pyrite._native`` twins (selector: ``montecarlo/transport/_kernel_backend``;
bit parity of each twin: ``test_native_cxr_cpu_parity.py``,
``test_native_cxr_window_parity.py``, ``test_native_brem_cpu_parity.py``).
The default ``numba`` backend changes nothing. Per routed call site these
tests spy the dispatch -- the native twin runs under ``rust``, the Numba
kernel under the default -- and the public scoring entry points the spectrum
suite drives are bit-identical between the backends on seeded synthetic
inputs, without any fetched catalog table (BremsLib tables come from
``tests/helpers/bremslib.py``).
"""

import numpy as np
import pytest
from numba import get_num_threads

import pyrite._native as native
from pyrite._backend import REAL, xp
from pyrite._math_mode import math_mode_scope
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.montecarlo.spectrum import _brem_cpu_fused, _population_tail
from pyrite.montecarlo.spectrum._brem_cpu_fused import score_covered_bremslib
from pyrite.montecarlo.spectrum._population_tail import tail_products
from pyrite.montecarlo.spectrum.brem_bremslib import (
    prepare_bremslib_table,
    stage_bremslib_table,
)
from pyrite.montecarlo.spectrum.cxr import (
    _batched,
    _bin_mean_jit,
    _cpu_reduce,
    _fourier_host,
    _kernels,
    _node_window,
)
from pyrite.montecarlo.spectrum.cxr._batched import _gather_line_tables, _line_bracket
from pyrite.montecarlo.spectrum.cxr._bin_mean_jit import host_near_far_bin_mean_reduce
from pyrite.montecarlo.spectrum.cxr._cpu_reduce import (
    accumulate_grouped_formation,
    accumulate_sincsq,
)
from pyrite.montecarlo.spectrum.cxr._fourier_host import (
    _host_node_sums,
    _positive_modes,
    host_es_mode_evaluate,
    host_es_mode_transform,
    host_fourier_bin_mean_reduce,
    host_segmented_bin_mean_reduce,
)
from pyrite.montecarlo.spectrum.cxr._kernels import (
    _in_medium_kinematics,
    _interp_index,
    _log_interp_fraction,
)
from pyrite.montecarlo.spectrum.cxr._node_window import (
    NodeTail,
    accumulate_grouped_windowed,
    accumulate_sincsq_windowed,
    grouped_window_plan,
)
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.helpers.native_parity import assert_same_bits
from tests.montecarlo.spectrum.test_grouped_formation_reduce import _case as _formation_case

BACKEND_ENV = "PYRITE_KERNEL_BACKEND"

#: Native kernels ported from `prange` Numba loops: the routed call sites pass
#: `threads=numba.get_num_threads()` to them, so the Rust kernel uses exactly
#: the parallel width Numba would (also inside process-pool workers pinned to
#: one Numba thread).
PARALLEL_NATIVE = {
    "spectrum_near_far_bins",
    "spectrum_sincsq_reduce",
    "spectrum_grouped_formation_reduce",
    "spectrum_sincsq_window_reduce",
    "spectrum_sincsq_window_reduce_fast",
    "spectrum_grouped_window_reduce",
    "spectrum_es_interp",
    "spectrum_direct_rectangles",
    "spectrum_node_sum_blocks",
    "spectrum_brem_spectrum_tile",
    "spectrum_brem_band_rows",
    "spectrum_line_bracket",
    "spectrum_line_gather",
    "spectrum_interp_index",
    "spectrum_interp_gather1d",
}

#: The fused BremsLib reducer scores the float64 NumPy backend only.
NUMPY_F64_ONLY = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the fused reducer scores the float64 NumPy backend only",
)


def _spy(monkeypatch, module, name, calls):
    reference = getattr(module, name)

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return reference(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)


def _lines(rng, n=40):
    """Resonance lines over the 7.9-8.1 keV band, some zero-weighted."""
    E = rng.uniform(7950.0, 8050.0, n)
    a = np.pi / np.exp(rng.uniform(np.log(1.0e-3), np.log(50.0), n))
    w = rng.uniform(-1.0, 1.0, n)
    w[::7] = 0.0
    return E, a, w


def _assert_routing(monkeypatch, run, numba_module, numba_name, native_name):
    """Run ``run`` under the default then under ``rust``, spying both kernels.

    ``run`` must call the routed orchestration once; the Numba kernel may only
    run under the default backend and the native twin only under ``rust``.
    For a parallel native kernel the routed call must also pass
    ``threads=get_num_threads()``.
    """
    native_calls, numba_calls = [], []
    _spy(monkeypatch, native, native_name, native_calls)
    _spy(monkeypatch, numba_module, numba_name, numba_calls)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    run()
    assert numba_calls and not native_calls
    monkeypatch.setenv(BACKEND_ENV, "rust")
    run()
    assert native_calls and len(numba_calls) == 1
    if native_name in PARALLEL_NATIVE:
        for _args, kwargs in native_calls:
            assert kwargs.get("threads") == get_num_threads(), (native_name, kwargs)


def _between_backends(monkeypatch, run):
    """``run()`` once per backend; return both results for a bit comparison."""
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_result = run()
    monkeypatch.setenv(BACKEND_ENV, "rust")
    rust_result = run()
    return numba_result, rust_result


def _assert_bit_identical(monkeypatch, run):
    numba_result, rust_result = _between_backends(monkeypatch, run)
    for got, want in zip(numba_result, rust_result, strict=True):
        assert_same_bits(got, want)


# ---- dispatch spies, one per routed call site --------------------------------


def test_near_far_bins_routing(monkeypatch):
    rng = np.random.default_rng(101)
    E, a, w = _lines(rng)
    _assert_routing(
        monkeypatch,
        lambda: host_near_far_bin_mean_reduce(E, a, w, (7900.0, 1.0, 32)),
        _bin_mean_jit,
        "_near_far_bins",
        "spectrum_near_far_bins",
    )


def test_sincsq_reduce_routing(monkeypatch):
    rng = np.random.default_rng(102)
    E, a, _ = _lines(rng, 12)
    E_grid = np.linspace(7900.0, 8100.0, 40)
    weights = [rng.uniform(-1.0, 1.0, 12) for _ in range(3)]
    targets = [np.zeros(E_grid.size) for _ in range(3)]

    def run():
        accumulate_sincsq(E, a, weights, E_grid, [t.copy() for t in targets])

    _assert_routing(monkeypatch, run, _cpu_reduce, "_sincsq_reduce", "spectrum_sincsq_reduce")


def test_grouped_formation_reduce_routing(monkeypatch):
    rng = np.random.default_rng(103)
    lines, d, g_phase, L_esc, coefs, bounds, grids = _formation_case(
        rng, n_rows=40, n_flights=5, n_E=31
    )

    def run():
        out = np.zeros(grids[0].size)
        accumulate_grouped_formation(lines, d, g_phase, L_esc, coefs, bounds, grids, out, 0.5)

    _assert_routing(
        monkeypatch,
        run,
        _cpu_reduce,
        "_grouped_formation_reduce",
        "spectrum_grouped_formation_reduce",
    )


def test_tail_products_routing(monkeypatch):
    rng = np.random.default_rng(104)
    energy = rng.uniform(7900.0, 8100.0, 25)
    weight = rng.uniform(0.1, 2.0, 25)
    width = 10.0 ** rng.uniform(-6.0, -1.0, 25)
    out = np.empty(25)

    def run():
        tail_products(energy, weight, width, 8000.0, out.copy())

    _assert_routing(
        monkeypatch,
        run,
        _population_tail,
        "_tail_products_kernel",
        "spectrum_tail_products_kernel",
    )


def _sincsq_window_case(seed, n_e=60, n_l=8, n_t=2):
    """Inputs the way ``accumulate_sincsq_windowed`` callers build them."""
    rng = np.random.default_rng(seed)
    E_grid = np.linspace(7900.0, 8100.0, n_e)
    tail = NodeTail(E_grid, n_t, 100.0)
    E_r = rng.uniform(7950.0, 8050.0, n_l)
    E_r[0] = E_grid[10]  # exact grid hit -> the x == 0 guard
    # Broad (full-grid direct), far and narrow (windowed conv) lines.
    a_width = np.concatenate(([2000.0, 5.0e4], 10.0 ** rng.uniform(-2.0, 0.0, n_l - 2)))
    weights = [rng.uniform(-1.0, 1.0, n_l) for _ in range(n_t)]
    targets = [np.zeros(n_e) for _ in range(n_t)]
    return E_r, a_width, weights, E_grid, targets, tail, list(range(n_t))


def test_sincsq_window_reduce_routing(monkeypatch):
    _assert_routing(
        monkeypatch,
        lambda: accumulate_sincsq_windowed(*_sincsq_window_case(105)),
        _node_window,
        "_sincsq_window_reduce",
        "spectrum_sincsq_window_reduce",
    )


def test_sincsq_window_reduce_fast_routing(monkeypatch):
    """The fast-math twin routes the same way under ``math="fast"`` (#1469)."""
    native_calls = []
    _spy(monkeypatch, native, "spectrum_sincsq_window_reduce_fast", native_calls)
    fast_calls = []

    class _FastSpy:
        def for_mode(self, mode):
            def dispatcher(*args, **kwargs):
                fast_calls.append((args, kwargs))

            return dispatcher

    monkeypatch.setattr(_node_window, "_sincsq_window_reduce_fast", _FastSpy())
    with math_mode_scope("fast"):
        monkeypatch.delenv(BACKEND_ENV, raising=False)
        accumulate_sincsq_windowed(*_sincsq_window_case(106))
        assert fast_calls and not native_calls
        monkeypatch.setenv(BACKEND_ENV, "rust")
        accumulate_sincsq_windowed(*_sincsq_window_case(106))
        if native_rounding_verified("numba_fastmath"):
            assert native_calls and len(fast_calls) == 1
        else:
            assert not native_calls and len(fast_calls) == 2
    for _args, kwargs in native_calls:
        assert kwargs.get("threads") == get_num_threads(), kwargs


def _grouped_window_case(seed, n_e=48, n_rows=6, n_pol=2):
    """Inputs the way ``accumulate_grouped_windowed`` callers build them."""
    rng = np.random.default_rng(seed)
    E_grid = np.linspace(7900.0, 8100.0, n_e)
    omega_grid = E_grid / 6.582119569e-16
    dom_grid = 0.01 * E_grid + 2.0  # affine dispersion -> a real window plan
    tail = NodeTail(E_grid, 1, 100.0)
    E_vac = rng.uniform(7990.0, 8010.0, n_rows)
    a_vac = rng.uniform(500.0, 2000.0, n_rows)
    half_dL = rng.normal(0.0, 1.0e-6, n_rows)
    apb = rng.uniform(1.0e-8, 1.0e-6, n_rows)
    bma = rng.uniform(1.0e-8, 1.0e-6, n_rows)
    q = 10.0 ** rng.uniform(-6.0, -2.0, n_rows)
    d = rng.uniform(1.0e8, 1.0e10, n_rows)
    g_phase = rng.uniform(-np.pi, np.pi, n_rows)
    L_esc = rng.uniform(1.0e-8, 1.0e-6, n_rows)
    coefs = [rng.normal(size=n_rows) + 1j * rng.normal(size=n_rows) for _ in range(n_pol)]
    starts = np.array([0, 0, 2, n_rows], dtype=np.int64)  # empty, pair, rest
    lines = (E_vac, a_vac, half_dL, apb, bma, q)
    grids = (E_grid, omega_grid, dom_grid)
    out = np.zeros(n_e)
    return lines, d, g_phase, L_esc, coefs, starts, grids, out, 1.0, tail


def test_cluster_heads_routing(monkeypatch):
    lines, d, g_phase, L_esc, coefs, starts, grids, _out, _weight, tail = _grouped_window_case(107)
    _assert_routing(
        monkeypatch,
        lambda: grouped_window_plan(tail, lines, d, g_phase, L_esc, coefs, starts, grids),
        _node_window,
        "_cluster_heads",
        "spectrum_cluster_heads",
    )


def test_grouped_window_reduce_routing(monkeypatch):
    _assert_routing(
        monkeypatch,
        lambda: accumulate_grouped_windowed(*_grouped_window_case(108)),
        _node_window,
        "_grouped_window_reduce",
        "spectrum_grouped_window_reduce",
    )


def test_es_spread_routing(monkeypatch):
    rng = np.random.default_rng(109)
    phase = rng.uniform(-40.0, 40.0, 200)
    strengths = rng.normal(size=(2, 200))
    _assert_routing(
        monkeypatch,
        lambda: host_es_mode_transform(phase, strengths, 17, 17 + 300),
        _fourier_host,
        "_es_spread",
        "spectrum_es_spread",
    )


def test_es_interp_routing(monkeypatch):
    rng = np.random.default_rng(110)
    coeffs = rng.normal(size=300) + 1j * rng.normal(size=300)
    x = rng.uniform(0.0, 2.0 * np.pi, 50)
    _assert_routing(
        monkeypatch,
        lambda: host_es_mode_evaluate(coeffs, 5, x),
        _fourier_host,
        "_es_interp",
        "spectrum_es_interp",
    )


def test_direct_rectangles_routing(monkeypatch):
    rng = np.random.default_rng(111)
    E, a, w = _lines(rng, 300)
    _assert_routing(
        monkeypatch,
        lambda: _positive_modes(E, a, w, 20.0, 4096.0, 1.0e-12),
        _fourier_host,
        "_direct_rectangles",
        "spectrum_direct_rectangles",
    )


def test_node_sum_blocks_routing(monkeypatch):
    rng = np.random.default_rng(112)
    E = rng.uniform(7900.0, 8100.0, 500)
    q = rng.uniform(-1.0, 1.0, 500)
    nodes = rng.uniform(7900.0, 8100.0, 12)
    _assert_routing(
        monkeypatch,
        lambda: _host_node_sums(E, q, nodes, np.pi),
        _fourier_host,
        "_node_sum_blocks",
        "spectrum_node_sum_blocks",
    )


# ---- fused line bracket and table gather (cxr/_batched.py, cxr/_kernels.py) ----


def _line_bracket_case(seed, nb=6, n_g=9, n_tab=41):
    """Inputs the way `_batched_block` builds them on the CPU NumPy path."""
    rng = np.random.default_rng(seed)
    grid = np.unique(np.concatenate((np.linspace(1.0e3, 2.0e4, n_tab - 2), [2.0e4 + 1.0, 3.0e4])))
    omega = rng.uniform(grid[0] / 2.0, grid[-1] * 2.0, (nb, n_g))
    omega[0, 0] = np.nan
    omega[1, 1] = 0.0
    delta = rng.uniform(-1.0e-5, 1.0e-5, (nb, n_g))
    grad2 = rng.uniform(0.0, 0.4, (nb, 1))
    grad2[2, 0] = 0.0
    cxr = rng.random((nb, 1)) < 0.8
    lo_keep, hi_keep = float(grid[0] * 0.9), float(grid[-1] * 1.1)
    return omega, delta, grad2, cxr, grid, lo_keep, hi_keep


def test_line_bracket_routing(monkeypatch):
    omega, delta, grad2, cxr, grid, lo, hi = _line_bracket_case(120)

    def run():
        return _line_bracket(omega, delta, grad2, cxr, grid, lo, hi)

    _assert_routing(monkeypatch, run, _batched, "_interp_index", "spectrum_line_bracket")


def _gather_case(seed, nb=5, n_g=7, n_rows=3, n_mu=2, n_tab=41):
    """A shared bracket plus coupling/mu tables, as `_batched_block` passes them."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(1.0e3, 3.0e4, n_tab)
    x = rng.uniform(grid[0] * 0.5, grid[-1] * 1.5, (nb, n_g))
    x[0, 0] = grid[5]  # exact knot hit
    x[1, 1] = np.nan
    idx, frac, below, above = _interp_index(x, grid)
    log_frac = _log_interp_fraction(x, grid, idx)
    tables = tuple(rng.normal(0.0, 1.0, (n_rows, n_tab)) for _ in range(4))
    log_mu = rng.normal(-8.0, 2.0, (n_mu, n_tab))
    table_row = rng.integers(0, n_rows, n_g).astype(np.int32)
    return (idx, frac, log_frac, below, above), tables, log_mu, table_row


def test_line_gather_routing(monkeypatch):
    (idx, frac, log_frac, below, above), tables, log_mu, table_row = _gather_case(121)
    args = (idx, frac, log_frac, below, above, *tables, log_mu, table_row)

    # The NumPy reference gathers once per table (four calls); the native twin
    # is one fused call.
    native_calls, numba_calls = [], []
    _spy(monkeypatch, native, "spectrum_line_gather", native_calls)
    _spy(monkeypatch, _kernels, "_interp_gather2d", numba_calls)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    _gather_line_tables(*args)
    assert len(numba_calls) == 4 and not native_calls
    monkeypatch.setenv(BACKEND_ENV, "rust")
    _gather_line_tables(*args)
    assert len(native_calls) == 1 and len(numba_calls) == 4
    for _args, kwargs in native_calls:
        assert kwargs.get("threads") == get_num_threads(), kwargs


def test_line_bracket_bit_identical(monkeypatch):
    omega, delta, grad2, cxr, grid, lo, hi = _line_bracket_case(123)
    _assert_bit_identical(
        monkeypatch, lambda: _line_bracket(omega, delta, grad2, cxr, grid, lo, hi)
    )


def test_line_gather_bit_identical(monkeypatch):
    (idx, frac, log_frac, below, above), tables, log_mu, table_row = _gather_case(124)
    args = (idx, frac, log_frac, below, above, *tables, log_mu, table_row)
    _assert_bit_identical(monkeypatch, lambda: _gather_line_tables(*args))


def _in_medium_case(seed, nb=6, n_g=9, n_tab=41):
    """Inputs the way `_batched_block` passes them to `_in_medium_kinematics`."""
    rng = np.random.default_rng(seed)
    grid = np.unique(np.concatenate((np.linspace(1.0e3, 2.0e4, n_tab - 2), [2.0e4 + 1.0, 3.0e4])))
    delta_tab = rng.uniform(1.0e-7, 1.0e-5, grid.size)
    denom_vac = rng.uniform(0.8, 1.2, (nb, n_g))
    denom_vac[0, 0] = np.nan  # NaN root: stays NaN, exercises the NaN bracket
    v_dot_g = rng.uniform(3.0, 12.0, (nb, n_g))
    v_dot_grad = rng.uniform(-0.5, 0.5, (nb, 1))
    grad2 = rng.uniform(0.0, 0.4, (nb, 1))
    grad2[2, 0] = 0.0
    return denom_vac, v_dot_g, delta_tab, grid, v_dot_grad, grad2


def test_delta_tab_route_routing(monkeypatch):
    """`_in_medium_kinematics` routes to the fused
    `spectrum_host_in_medium_kinematics` twin under ``rust`` (one call for the
    whole root, bracket and `delta_tab` gather included); under the default
    backend the NumPy reference loop runs its three per-pass brackets."""
    args = _in_medium_case(126)
    native_root, native_index, native_gather, ref_index, ref_gather = [], [], [], [], []
    _spy(monkeypatch, native, "spectrum_host_in_medium_kinematics", native_root)
    _spy(monkeypatch, native, "spectrum_interp_index", native_index)
    _spy(monkeypatch, native, "spectrum_interp_gather1d", native_gather)
    _spy(monkeypatch, _kernels, "_interp_index", ref_index)
    _spy(monkeypatch, _kernels, "_interp_gather1d", ref_gather)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    _in_medium_kinematics(*args)
    # Three fixed-point passes, each one bracket plus one gather.
    assert len(ref_index) == 3 and len(ref_gather) == 3
    assert not native_root and not native_index and not native_gather
    monkeypatch.setenv(BACKEND_ENV, "rust")
    _in_medium_kinematics(*args)
    assert len(native_root) == 1
    assert not native_index and not native_gather  # the fused twin replaces them
    assert len(ref_index) == 3 and len(ref_gather) == 3  # unchanged under rust
    for _args, kwargs in native_root:
        assert kwargs.get("threads") == get_num_threads(), kwargs


def test_in_medium_kinematics_bit_identical(monkeypatch):
    args = _in_medium_case(127)
    _assert_bit_identical(monkeypatch, lambda: _in_medium_kinematics(*args))


def test_line_bracket_falls_back_when_signed_zero_unverified(monkeypatch):
    """With ``numpy_signed_zero`` forced unreproducible the bracket twin is not
    called and the NumPy reference still matches the ``numba`` result bit for
    bit (the pattern of ``tests/test_native_reference.py``)."""
    omega, delta, grad2, cxr, grid, lo, hi = _line_bracket_case(128)
    native_calls = []
    _spy(monkeypatch, native, "spectrum_line_bracket", native_calls)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    expected = _line_bracket(omega, delta, grad2, cxr, grid, lo, hi)
    assert not native_calls
    monkeypatch.setenv(BACKEND_ENV, "rust")
    # Probe the site once so `_checked` covers it, then force `_verified` to
    # report it unreproducible: calibrate() then returns the patched set.
    native_rounding_verified("numpy_signed_zero")
    sites = frozenset(dict(native.reference_sites()))
    monkeypatch.setattr(native_reference, "_verified", sites - {"numpy_signed_zero"})
    assert not native_rounding_verified("numpy_signed_zero")
    got = _line_bracket(omega, delta, grad2, cxr, grid, lo, hi)
    assert not native_calls
    for g, w in zip(got, expected, strict=True):
        if g.dtype == np.bool_ or g.dtype.kind in "iu":
            assert np.array_equal(g, w)
        else:
            assert_same_bits(g, w)


# ---- fused BremsLib (synthetic tables, no fetched catalog) -------------------


@pytest.fixture(scope="module")
def staged():
    return stage_bremslib_table(
        prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6, key="k6", digest="d6")
    )


def _score_bremslib(staged, seed, *, band=False, n_rows=9, n_layers=2, n_e=48):
    """One covered ``score_covered_bremslib`` call on synthetic tables."""
    rng = np.random.default_rng(seed)
    T_keV = np.linspace(12.0, 190.0, n_rows)  # inside the synthetic 10-200 keV table
    cos_theta = rng.uniform(-1.0, 1.0, n_rows)
    path_start = rng.uniform(0.0, 60.0, (n_rows, n_layers))
    path_end = path_start + rng.uniform(0.0, 40.0, (n_rows, n_layers))
    E_grid = np.unique(np.concatenate((np.linspace(100.0, 190.0e3, n_e), 0.5 * T_keV * 1.0e3)))
    layer_mu = rng.uniform(0.0, 0.05, (n_layers, E_grid.size))
    seg_L = rng.uniform(1.0, 50.0, n_rows)
    band_weights = np.linspace(0.0, 2.0, E_grid.size) if band else None
    spectrum = np.zeros(E_grid.size)
    row_band = np.zeros(n_rows)
    left = score_covered_bremslib(
        [("C", 0.1)],
        T_keV,
        enabled=True,
        model="bremslib",
        isotropic_shares=None,
        staged={"C": staged},
        covers={"C": True},
        rows=(seg_L, cos_theta, path_start, path_end),
        photons=(layer_mu, E_grid, 0.0),
        out=(spectrum, band_weights, row_band),
    )
    return left, spectrum, row_band


@NUMPY_F64_ONLY
def test_brem_spectrum_tile_routing(monkeypatch, staged):
    _assert_routing(
        monkeypatch,
        lambda: _score_bremslib(staged, 113),
        _brem_cpu_fused,
        "_spectrum_tile",
        "spectrum_brem_spectrum_tile",
    )


@NUMPY_F64_ONLY
def test_brem_band_rows_routing(monkeypatch, staged):
    def run():
        left, _spec, _row = _score_bremslib(staged, 114, band=True)
        assert left == 0

    _assert_routing(monkeypatch, run, _brem_cpu_fused, "_band_rows", "spectrum_brem_band_rows")


# ---- end-to-end bit identity of the public scoring entry points ---------------


def _windowed_tail_state(tail, targets):
    """Targets plus the tail applied to fresh targets, plus the deposits."""
    extra = [np.zeros_like(t) for t in targets]
    tail.apply(extra)
    return [*targets, *extra, tail._dep.copy(), tail._direct.copy()]


def test_accumulate_sincsq_windowed_bit_identical(monkeypatch):
    def run():
        E_r, a_width, weights, E_grid, targets, tail, ids = _sincsq_window_case(201)
        accumulate_sincsq_windowed(E_r, a_width, weights, E_grid, targets, tail, ids)
        return _windowed_tail_state(tail, [t.copy() for t in targets])

    _assert_bit_identical(monkeypatch, run)


def test_accumulate_grouped_windowed_bit_identical(monkeypatch):
    def run():
        case = _grouped_window_case(202)
        accumulate_grouped_windowed(*case)
        out, tail = case[7], case[9]
        return _windowed_tail_state(tail, [out.copy()])

    _assert_bit_identical(monkeypatch, run)


def test_host_fourier_bin_mean_reduce_bit_identical(monkeypatch):
    rng = np.random.default_rng(203)
    E, a, w = _lines(rng, 120)
    _assert_bit_identical(
        monkeypatch, lambda: host_fourier_bin_mean_reduce(E, a, w, (7900.0, 1.0, 120))
    )


def test_host_segmented_bin_mean_reduce_bit_identical(monkeypatch):
    rng = np.random.default_rng(204)
    E, a, w = _lines(rng, 150)
    # A 69-bin uniform run (Fourier sub-axis) plus a differently spaced tail.
    edges = np.concatenate((7900.0 + np.arange(70), 7970.0 + 0.37 * np.arange(1, 13)))
    inv_width = 1.0 / np.diff(edges)
    _assert_bit_identical(
        monkeypatch, lambda: host_segmented_bin_mean_reduce(E, a, w, edges, inv_width)
    )


def test_host_near_far_bin_mean_reduce_bit_identical(monkeypatch):
    rng = np.random.default_rng(205)
    E, a, w = _lines(rng, 60)
    _assert_bit_identical(
        monkeypatch, lambda: host_near_far_bin_mean_reduce(E, a, w, (7900.0, 1.0, 64))
    )


@NUMPY_F64_ONLY
def test_score_covered_bremslib_bit_identical(monkeypatch, staged):
    def run():
        return _score_bremslib(staged, 206)

    numba_result, rust_result = _between_backends(monkeypatch, run)
    assert numba_result[0] == 0 and rust_result[0] == 0  # fully covered, nothing left
    assert_same_bits(rust_result[1], numba_result[1])
    assert_same_bits(rust_result[2], numba_result[2])


@NUMPY_F64_ONLY
def test_score_covered_bremslib_band_bit_identical(monkeypatch, staged):
    def run():
        return _score_bremslib(staged, 207, band=True)

    numba_result, rust_result = _between_backends(monkeypatch, run)
    assert numba_result[0] == 0 and rust_result[0] == 0
    assert_same_bits(rust_result[2], numba_result[2])
