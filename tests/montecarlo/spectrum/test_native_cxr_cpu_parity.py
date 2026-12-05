"""Same-machine bit parity for the CPU coherent-X-ray (CXR) scoring kernels.

Compares every ported Rust kernel of `pyrite._native` (`spectrum_*`) with
its Numba twin in `pyrite.montecarlo.spectrum.cxr` /
`pyrite.montecarlo.spectrum._population_tail` bit for bit on fixed-seed
inputs that reach every branch: `VECTOR_SIN_LIMIT` and quadrant neighbours,
zeros and signed zeros, the near/far switch of `_near_far_bins`, the
series/rational/asymptotic switches of the Si helpers, empty and
single-element flight groups, and the realistic array shapes the callers in
`cxr/` build.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.spectrum._population_tail import _tail_products_kernel
from pyrite.montecarlo.spectrum.cxr._bin_mean_jit import (
    _INV_PI_F32,
    _horner,
    _near_far_bins,
    _si_minus_half_pi,
    _si_rational_complement,
    _sincsq_tail,
)
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import BIN_MEAN_EXACT_WIDTHS
from pyrite.montecarlo.spectrum.cxr._cpu_reduce import _grouped_formation_reduce, _sincsq_reduce
from pyrite.montecarlo.spectrum.cxr._formation import FORMATION_SERIES_W2
from pyrite.montecarlo.spectrum.cxr._sine_integral import SI_RATIONAL_COEFFICIENTS
from pyrite.montecarlo.spectrum.cxr._vector_sin import VECTOR_SIN_LIMIT, sinc2_fast, vector_sin
from tests.helpers.native_parity import assert_same_bits

#: Thread counts the parallel Rust kernels are checked at: 1 (inline, no
#: pool), 2 and 7 (an odd count catches chunk-boundary errors).
THREAD_COUNTS = (1, 2, 7)


def _neighbors(nodes):
    """Each node and its immediate float64 neighbors."""
    nodes = np.asarray(nodes, dtype=np.float64)
    return np.concatenate((np.nextafter(nodes, -np.inf), nodes, np.nextafter(nodes, np.inf)))


def test_vector_sin_parity():
    rng = np.random.default_rng(601)
    quadrants = _neighbors(np.arange(-640, 641) * (np.pi / 4.0))
    xs = np.concatenate(
        (
            quadrants,
            _neighbors([VECTOR_SIN_LIMIT, -VECTOR_SIN_LIMIT]),
            [0.0, -0.0, np.inf, -np.inf, np.nan],
            10.0 ** rng.uniform(-14.0, 5.0, 250),
            rng.uniform(-VECTOR_SIN_LIMIT, VECTOR_SIN_LIMIT, 250),
        )
    )
    for x in xs:
        assert_same_bits(_native.spectrum_vector_sin(x), vector_sin(x))


def test_sinc2_fast_parity():
    rng = np.random.default_rng(602)
    zeros_of_sin = _neighbors(np.arange(-300, 301) * np.pi)
    zeros_of_sin = zeros_of_sin[zeros_of_sin != 0.0]  # y == 0 raises ZeroDivisionError in Numba
    ys = np.concatenate(
        (
            zeros_of_sin,
            [np.nan],
            _neighbors([VECTOR_SIN_LIMIT, -VECTOR_SIN_LIMIT]),
            10.0 ** rng.uniform(-12.0, 5.0, 250),
            rng.uniform(-VECTOR_SIN_LIMIT, VECTOR_SIN_LIMIT, 250),
        )
    )
    for y in ys:
        assert_same_bits(_native.spectrum_sinc2_fast(y), sinc2_fast(y))


def test_horner_parity():
    rng = np.random.default_rng(603)
    coefficient_sets = [
        np.asarray(c, dtype=np.float64) for pair in SI_RATIONAL_COEFFICIENTS for c in pair
    ]
    coefficient_sets += [np.array([2.5]), np.array([-1.0, 3.0]), rng.uniform(-1.0, 1.0, 12)]
    zs = np.concatenate(
        (
            _neighbors([0.0, 1.0 / 48.0**2, 1.0 / 8.0**2, 1.0 / 4.0**2]),
            rng.uniform(1.0 / 48.0**2, 1.0 / 4.0**2, 100),
            rng.uniform(-2.0, 2.0, 100),
        )
    )
    for coefficients in coefficient_sets:
        for z in zs:
            assert_same_bits(_native.spectrum_horner(z, coefficients), _horner(z, coefficients))


def test_si_helpers_parity():
    rng = np.random.default_rng(604)
    # `_si_rational_complement` assumes 4 < t < 48 (t*t must not underflow to
    # 0, which would raise ZeroDivisionError in the Numba twin).
    ts = np.concatenate(
        (
            _neighbors([4.0, 8.0, 48.0]),
            rng.uniform(4.0, 48.0, 200),
            10.0 ** rng.uniform(np.log10(4.0001), np.log10(48.0), 80),
        )
    )
    for t in ts:
        assert_same_bits(_native.spectrum_si_rational_complement(t), _si_rational_complement(t))
        assert_same_bits(_native.spectrum_si_minus_half_pi(t), _si_minus_half_pi(t))
    # The series/asymptotic switches of `_si_minus_half_pi` also take t == 0
    # and the far branches.
    wide = np.concatenate(
        (
            _neighbors([0.0, 4.0, 48.0]),
            [0.0, -0.0, 1.0e300, np.nan],
            rng.uniform(0.0, 4.0, 120),
            rng.uniform(48.0, 1.0e6, 120),
        )
    )
    for t in wide:
        assert_same_bits(_native.spectrum_si_minus_half_pi(t), _si_minus_half_pi(t))


def test_sincsq_tail_parity():
    rng = np.random.default_rng(605)
    switch = 24.0 / np.pi  # t = 2 pi |x| >= 48
    xs = np.concatenate(
        (
            _neighbors([0.0, switch, -switch]),
            [0.0, -0.0, np.nan],
            rng.uniform(-30.0, 30.0, 250),
            [1.0e6, -1.0e6],
        )
    )
    for x in xs:
        assert_same_bits(_native.spectrum_sincsq_tail(x), _sincsq_tail(x))


def _near_far_inputs(rng, edges):
    """Line/bin arrays built the way `host_near_far_edges_reduce` builds them."""
    n = 10
    e = np.concatenate(([edges[0], edges[-1]], 10.0 ** rng.uniform(3.0, 5.0, n - 2)))
    a = np.concatenate(([1.0e-7, 50.0], 10.0 ** rng.uniform(-7.0, 1.0, n - 2)))
    w = rng.uniform(-1.0, 2.0, n)
    w[2] = 0.0  # zero-weight line
    f32 = np.float32
    head = edges.astype(f32)
    carry = (edges - head.astype(np.float64)).astype(f32)
    e_head = e.astype(f32)
    e_carry = (e - e_head.astype(np.float64)).astype(f32)
    scale32 = a.astype(f32) * _INV_PI_F32
    inv_width = 1.0 / np.diff(edges)
    limit = np.float32(BIN_MEAN_EXACT_WIDTHS)
    return e, a, w, e_head, e_carry, scale32, edges, head, carry, inv_width, limit


def test_near_far_bins_parity():
    rng = np.random.default_rng(606)
    c0, h, n_bins = 7_900.0, 0.5, 220
    uniform_edges = c0 + (np.arange(n_bins + 1, dtype=np.float64) - 0.5) * h
    spread_edges = np.sort(rng.uniform(7_500.0, 8_500.0, 65))
    for edges in (uniform_edges, spread_edges, np.array([8_000.0, 8_000.25])):
        args = _near_far_inputs(rng, edges)
        out0 = rng.uniform(-1.0, 1.0, edges.size - 1)
        out0[0] = -0.0  # `out[k] += acc` turns -0.0 into +0.0 on both sides
        out_numba = out0.copy()
        _near_far_bins(*args, out_numba)
        for threads in THREAD_COUNTS:
            out_native = out0.copy()
            _native.spectrum_near_far_bins(
                *args[:10], float(BIN_MEAN_EXACT_WIDTHS), out_native, threads=threads
            )
            assert_same_bits(out_native, out_numba)
    # No lines: out[k] += 0.0 only.
    edges = uniform_edges
    empty = (np.empty(0), np.empty(0), np.empty(0))
    f32empty = (np.empty(0, dtype=np.float32),) * 3
    head = edges.astype(np.float32)
    carry = (edges - head.astype(np.float64)).astype(np.float32)
    out0 = rng.uniform(-1.0, 1.0, edges.size - 1)
    out0[1] = -0.0
    out_numba = out0.copy()
    _near_far_bins(
        *empty,
        *f32empty,
        edges,
        head,
        carry,
        1.0 / np.diff(edges),
        np.float32(BIN_MEAN_EXACT_WIDTHS),
        out_numba,
    )
    for threads in THREAD_COUNTS:
        out_native = out0.copy()
        _native.spectrum_near_far_bins(
            *empty,
            *f32empty,
            edges,
            head,
            carry,
            1.0 / np.diff(edges),
            float(BIN_MEAN_EXACT_WIDTHS),
            out_native,
            threads=threads,
        )
        assert_same_bits(out_native, out_numba)


def test_sincsq_reduce_parity():
    rng = np.random.default_rng(607)
    n_l, n_e = 8, 33
    e_r = 10.0 ** rng.uniform(3.0, 5.0, n_l)
    a_width = 10.0 ** rng.uniform(-8.0, -1.0, n_l)
    e_grid = np.concatenate(
        (e_r[:3], 10.0 ** rng.uniform(2.5, 5.5, n_e - 3))
    )  # exact hits -> x == 0
    weights = rng.uniform(-1.0, 1.0, (3, n_l))
    weights[1, 2] = 0.0
    out0 = rng.uniform(-1.0, 1.0, (3, n_e))
    out0[0, 0] = -0.0
    out_numba = out0.copy()
    _sincsq_reduce(e_r, a_width, weights, e_grid, out_numba)
    for threads in THREAD_COUNTS:
        out_native = out0.copy()
        _native.spectrum_sincsq_reduce(e_r, a_width, weights, e_grid, out_native, threads=threads)
        assert_same_bits(out_native, out_numba)
    # No lines: out[t, e] += 0.0 only.
    out_numba = out0.copy()
    _sincsq_reduce(np.empty(0), np.empty(0), np.zeros((3, 0)), e_grid, out_numba)
    for threads in THREAD_COUNTS:
        out_native = out0.copy()
        _native.spectrum_sincsq_reduce(
            np.empty(0), np.empty(0), np.zeros((3, 0)), e_grid, out_native, threads=threads
        )
        assert_same_bits(out_native, out_numba)


def _grouped_inputs(rng, n_rows, n_e, n_layers, n_pol):
    """Row/grid arrays built the way `accumulate_grouped_formation` builds them."""
    e_vac = 10.0 ** rng.uniform(3.0, 5.0, n_rows)
    a_vac = 10.0 ** rng.uniform(-6.0, -2.0, n_rows)
    half_dl = rng.normal(0.0, 1.0e-9, (n_rows, n_layers))
    apb = rng.uniform(1.0e-10, 1.0e-6, n_rows)
    bma = rng.uniform(1.0e-10, 1.0e-6, n_rows)
    q = 10.0 ** rng.uniform(-8.0, 0.0, n_rows)
    q[0] = 1.0e-5  # with E_grid hitting E_vac[0], w2 < series_w2 takes the series branch
    d = rng.uniform(1.0e8, 1.0e10, n_rows)
    g_phase = rng.uniform(-np.pi, np.pi, n_rows)
    l_esc = rng.uniform(1.0e-10, 1.0e-6, (n_rows, n_layers))
    coefs = rng.normal(size=(n_pol, n_rows)) + 1j * rng.normal(size=(n_pol, n_rows))
    starts = np.array([0, 0, 1, n_rows], dtype=np.int64)  # empty, single-row and rest groups
    e_grid = np.concatenate((e_vac[:1], 10.0 ** rng.uniform(2.5, 5.5, n_e - 1)))
    omega_grid = e_grid / 6.582119569e-16
    delta_omega_grid = rng.normal(0.0, 1.0e-3, (n_layers, n_e))
    return (
        e_vac,
        a_vac,
        half_dl,
        apb,
        bma,
        q,
        d,
        g_phase,
        l_esc,
        coefs,
        starts,
        e_grid,
        omega_grid,
        delta_omega_grid,
    )


def test_grouped_formation_reduce_parity():
    rng = np.random.default_rng(608)
    for n_rows, n_e, n_layers, n_pol in ((6, 9, 1, 1), (6, 9, 1, 2), (5, 7, 3, 2), (4, 5, 2, 1)):
        args = _grouped_inputs(rng, n_rows, n_e, n_layers, n_pol)
        out0 = rng.uniform(-1.0, 1.0, n_e)
        out_numba = out0.copy()
        _grouped_formation_reduce(*args, float(FORMATION_SERIES_W2), out_numba)
        for threads in THREAD_COUNTS:
            out_native = out0.copy()
            _native.spectrum_grouped_formation_reduce(
                *args, float(FORMATION_SERIES_W2), out_native, threads=threads
            )
            assert_same_bits(out_native, out_numba)


def test_tail_products_kernel_parity():
    rng = np.random.default_rng(609)
    n = 24
    energy = np.concatenate(([5_000.0, 5_000.499], 10.0 ** rng.uniform(3.0, 6.0, n - 2)))
    weight = rng.uniform(-1.0, 2.0, n)
    width = 10.0 ** rng.uniform(-8.0, -2.0, n)
    weight[2] = 0.0  # mass == 0 is skipped
    weight[4] = np.nan  # non-finite mass is skipped
    width[6] = np.inf  # infinite mass is skipped
    weight[8] = -1.0  # negative mass is skipped
    width[10] = 100.0  # bound > 1 clamps to 1.0
    energy[11] = 5_001.0  # distance <= 0 keeps bound = 1.0
    stop = 5_000.5
    for dtype in (np.float64, np.float32):
        e = energy.astype(dtype)
        w = weight.astype(dtype)
        wd = width.astype(dtype)
        out_numba = np.full(n, np.nan)
        out_native = np.full(n, np.nan)
        count_numba = _tail_products_kernel(e, w, wd, e.dtype.type(stop), out_numba)
        count_native = _native.spectrum_tail_products_kernel(e, w, wd, stop, out_native)
        assert count_native == count_numba
        assert_same_bits(out_native, out_numba)


def test_bindings_reject_bad_inputs():
    rng = np.random.default_rng(610)
    edges = np.arange(4.0)
    args = _near_far_inputs(rng, edges)
    # Non-contiguous 1-D input.
    strided = np.arange(10.0)[::2]
    with pytest.raises(ValueError, match="E"):
        _native.spectrum_near_far_bins(
            strided, *args[1:10], float(BIN_MEAN_EXACT_WIDTHS), np.zeros(3)
        )
    # Wrong out length.
    with pytest.raises(ValueError, match="out"):
        _native.spectrum_near_far_bins(*args[:10], float(BIN_MEAN_EXACT_WIDTHS), np.zeros(2))
    # weights with two rows, and Fortran order.
    e_r = 10.0 ** rng.uniform(3.0, 5.0, 5)
    a_width = 10.0 ** rng.uniform(-6.0, -1.0, 5)
    weights = rng.uniform(-1.0, 1.0, (3, 5))
    e_grid = 10.0 ** rng.uniform(3.0, 5.0, 7)
    with pytest.raises(ValueError, match="weights"):
        _native.spectrum_sincsq_reduce(e_r, a_width, weights[:2], e_grid, np.zeros((3, 7)))
    with pytest.raises(ValueError, match="weights"):
        _native.spectrum_sincsq_reduce(
            e_r, a_width, np.asfortranarray(weights), e_grid, np.zeros((3, 7))
        )
    # Fortran-order out.
    with pytest.raises(ValueError, match="out"):
        _native.spectrum_sincsq_reduce(
            e_r, a_width, weights, e_grid, np.asfortranarray(np.zeros((3, 7)))
        )
    # Non-monotonic starts.
    gargs = _grouped_inputs(rng, 4, 5, 1, 1)
    gargs[10][:] = (0, 3, 2, 4)
    with pytest.raises(ValueError, match="starts"):
        _native.spectrum_grouped_formation_reduce(*gargs, 1.0e-6, np.zeros(5))
    # Empty coefficients for horner.
    with pytest.raises(ValueError, match="coefficients"):
        _native.spectrum_horner(1.0, np.empty(0))
    # Integer line arrays for the tail kernel.
    with pytest.raises(ValueError, match="energy"):
        _native.spectrum_tail_products_kernel(
            np.arange(4), np.ones(4), np.ones(4), 1.0, np.zeros(4)
        )
    # A negative thread count is a ValueError, not a panic.
    with pytest.raises(ValueError, match="threads"):
        _native.spectrum_sincsq_reduce(e_r, a_width, weights, e_grid, np.zeros((3, 7)), threads=-1)
