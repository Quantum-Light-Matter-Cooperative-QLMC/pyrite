"""Same-machine parity for the windowed-node and host-Fourier CXR kernels.

Compares every ported Rust kernel of ``pyrite._native`` from
``montecarlo/spectrum/cxr/_node_window.py`` and ``_fourier_host.py`` with its
Numba twin bit for bit on fixed-seed inputs built the way the callers build
them (``accumulate_sincsq_windowed``/``row_window_plan`` + ``_chunk_bounds``,
``accumulate_grouped_windowed``/``grouped_window_plan``, ``host_es_mode_transform``,
``host_es_mode_evaluate``, ``_positive_modes``/``cutoff_rectangle_array``,
``_host_node_sums``), reaching every branch: cluster boundaries, the tail
switch (``e == node``), empty windows, single-row and empty flight groups, the
``VECTOR_SIN_LIMIT`` switch, the ES kernel's width edges, and the series /
closed-form split of the node sums. Fortran-order 2-D inputs raise
``ValueError``.

The fast-math twin ``_sincsq_window_reduce_fast`` (Numba
``fast={"contract"}``) cannot be bit-exact: it is compared against the Numba
fast twin and against the reproducible kernel at a relative tolerance of
1e-12 (the module docstring's stated bounds are far tighter).
"""

import numpy as np
import pytest
import scipy.fft as sf

from pyrite import _native
from pyrite.montecarlo.spectrum.cxr._formation import FORMATION_SERIES_W2
from pyrite.montecarlo.spectrum.cxr._fourier_cutoffs import cutoff_rectangle_array
from pyrite.montecarlo.spectrum.cxr._fourier_host import (
    _direct_rectangles,
    _es_interp,
    _es_spread,
    _node_sum_blocks,
)
from pyrite.montecarlo.spectrum.cxr._fourier_spread import (
    _BETA_PER_WIDTH,
    _deconvolution,
    _fine_size,
    es_width,
)
from pyrite.montecarlo.spectrum.cxr._node_window import (
    NodeTail,
    _chunk_bounds,
    _cluster_heads,
    _grouped_window_reduce,
    _sincsq_window_reduce,
    _sincsq_window_reduce_fast,
    _tail_correction,
    _tail_value,
    grouped_window_plan,
    row_window_plan,
)
from tests.helpers.native_parity import assert_same_bits

#: Thread counts the parallel Rust kernels are checked at: 1 (inline, no
#: pool), 2 and 7 (an odd count catches chunk-boundary errors).
THREAD_COUNTS = (1, 2, 7)


def _assert_same_bits_c(actual, expected) -> None:
    """Bitwise comparison of two complex128 arrays (interleaved re/im bits)."""
    assert_same_bits(
        np.asarray(actual, dtype=np.complex128).view(np.float64),
        np.asarray(expected, dtype=np.complex128).view(np.float64),
    )


def _neighbors(nodes):
    """Each node and its immediate float64 neighbors."""
    nodes = np.asarray(nodes, dtype=np.float64)
    return np.concatenate((np.nextafter(nodes, -np.inf), nodes, np.nextafter(nodes, np.inf)))


def _max_rel_diff(actual, expected) -> float:
    """Maximum symmetric relative difference of two float64 arrays."""
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    denom = np.maximum(np.abs(a), np.abs(b))
    denom = np.where(denom > 0.0, denom, 1.0)
    return float(np.max(np.abs(a - b) / denom))


# ---------------------------------------------------------------------------
# _tail_value / _tail_correction / _cluster_heads.
# ---------------------------------------------------------------------------
def test_tail_value_and_correction_parity():
    rng = np.random.default_rng(701)
    xs = np.concatenate(
        (
            10.0 ** rng.uniform(-8.0, 8.0, 120),
            _neighbors([1.0, -1.0, 0.5]),
            [np.nan, np.inf, -np.inf],
        )
    )
    m2s = rng.uniform(-3.0, 3.0, xs.size)
    m3s = rng.uniform(-3.0, 3.0, xs.size)
    m4s = rng.uniform(-3.0, 3.0, xs.size)
    for m2, m3, m4, x in zip(m2s, m3s, m4s, xs, strict=True):
        assert_same_bits(_native.spectrum_tail_value(m2, m3, m4, x), _tail_value(m2, m3, m4, x))
        # The tail switch: mode != 0 and e == node both give exactly 0.0.
        for e, node, mode in ((7, 5, 0), (5, 5, 0), (7, 5, 1), (-3, 2, 0), (0, 0, 2)):
            assert_same_bits(
                _native.spectrum_tail_correction(e, node, 0.5, mode, m2, m3, m4, 10),
                _tail_correction(e, node, 0.5, mode, m2, m3, m4, 10),
            )


def test_cluster_heads_parity():
    rng = np.random.default_rng(702)
    # Crafted boundaries: same flight with drift below/above _CLUSTER_TOL,
    # and a flight change mid-run.
    flight = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.int64)
    kappa = np.array([0.0, 5.0e-4, 2.0e-3, 0.0, 1.0e-3, 0.0, 0.0, 0.0])
    lam = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0])
    e_span = np.array([1.0, 2.0, 0.5, 1.0, 1.0, 3.0, 1.0, 1.0])
    dom_span = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 2.0, 1.0])
    assert list(_native.spectrum_cluster_heads(flight, kappa, lam, e_span, dom_span)) == list(
        _cluster_heads(flight, kappa, lam, e_span, dom_span)
    )
    # Random tables, several flights, drift exactly at the tolerance.
    for n in (1, 2, 50):
        n_fl = min(5, n)
        flight = rng.integers(0, n_fl, n).astype(np.int64)
        kappa = rng.normal(0.0, 1.0e-3, n)
        lam = rng.normal(0.0, 1.0e-3, n)
        e_span = rng.uniform(0.0, 4.0, n)
        dom_span = rng.uniform(0.0, 4.0, n)
        kappa[0] = 0.0
        lam[0] = 0.0
        e_span[0] = 1.0
        dom_span[0] = 1.0
        if n > 1:
            kappa[1] = 1.0e-3  # drift == _CLUSTER_TOL is not > it
        got = _native.spectrum_cluster_heads(flight, kappa, lam, e_span, dom_span)
        want = _cluster_heads(flight, kappa, lam, e_span, dom_span)
        assert list(got) == list(want)
    # Empty input returns [0] on both sides.
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0)
    assert list(
        _native.spectrum_cluster_heads(empty_i, empty_f, empty_f, empty_f, empty_f)
    ) == list(_cluster_heads(empty_i, empty_f, empty_f, empty_f, empty_f))


# ---------------------------------------------------------------------------
# _sincsq_window_reduce / _sincsq_window_reduce_fast.
# ---------------------------------------------------------------------------
def _sincsq_caller_case(rng, n_e=200, n_l=8, n_t=2, x_c=100.0):
    """Inputs built exactly the way ``accumulate_sincsq_windowed`` builds them."""
    e_grid = np.linspace(7900.0, 8100.0, n_e)
    tail = NodeTail(e_grid, n_t, x_c)
    e_r = rng.uniform(7950.0, 8050.0, n_l)
    e_r[0] = e_grid[100]  # exact grid hit -> the x == 0 guard
    e_r[1] = e_grid[0] - 5.0 * tail.n * tail.step  # far outside -> MODE_FAR
    a_width = np.concatenate(([1000.0, 2000.0], 10.0 ** rng.uniform(-4.0, -1.0, n_l - 2)))
    e_r = np.ascontiguousarray(e_r, dtype=np.float64)
    a_width = np.ascontiguousarray(a_width, dtype=np.float64)
    w = np.ascontiguousarray(
        np.stack([np.asarray(rng.uniform(-1.0, 1.0, n_l), dtype=np.float64) for _ in range(n_t)])
    )
    node, lo, hi, mode, mu2, mu3, mu4 = row_window_plan(tail, e_r, a_width)
    work = np.maximum(hi - lo + 1, 0) + np.where(mode == 1, tail.n, 0)
    bounds = _chunk_bounds(work.astype(np.float64))
    mu = np.ascontiguousarray(np.stack((mu2, mu3, mu4)))
    out = np.zeros((bounds.size - 1, w.shape[0], tail.n))
    return (
        e_r,
        a_width,
        w,
        np.ascontiguousarray(e_grid, dtype=np.float64),
        node,
        lo,
        hi,
        mode,
        mu,
        tail.step,
        bounds,
        out,
    )


def _sincsq_hand_case(rng, n_e=24, n_l=6, n_t=2):
    """Hand-built plan reaching the VECTOR_SIN_LIMIT switch, empty windows,
    single-point windows, the tail switch and all three modes."""
    e_grid = 7900.0 + np.arange(n_e, dtype=np.float64)
    e_r = np.array([7902.0, 7905.0, 7910.0, 7900.0, 7915.0, 7923.0])
    # line 1: |a|*max dist = 2e6 >= VECTOR_SIN_LIMIT -> np.sin branch;
    # line 3: exactly 1e5 -> not < -> np.sin branch (boundary);
    # line 0: 2 < 1e5 -> vector_sin branch.
    a_width = np.array([1.0, 1.0e6, 3.0, 5.0e4, 2.0, 1.0])
    node = np.array([2, 5, 10, 0, 3, 20], dtype=np.int64)
    lo = np.array([1, 3, 0, 0, 5, 18], dtype=np.int64)
    hi = np.array([4, 7, n_e - 1, -1, 4, 23], dtype=np.int64)  # line 3: empty window
    mode = np.array([0, 0, 1, 0, 2, 0], dtype=np.int64)
    weights = rng.uniform(-1.0, 1.0, (n_t, n_l))
    weights[0, 4] = 0.0
    mu = rng.uniform(-1.0, 1.0, (3, n_l))
    bounds = np.array([0, 3, n_l], dtype=np.int64)
    out = rng.uniform(-1.0, 1.0, (2, n_t, n_e))
    return (
        np.ascontiguousarray(e_r),
        np.ascontiguousarray(a_width),
        np.ascontiguousarray(weights),
        np.ascontiguousarray(e_grid),
        node,
        lo,
        hi,
        mode,
        np.ascontiguousarray(mu),
        1.0,
        bounds,
        out,
    )


def _sincsq_captured_shape_case(rng, n_e=400, n_l=50_000, n_t=1, x_c=100.0):
    """A synthetic case with the captured ``mos2_5mev`` call shape statistics.

    The audit's ``mos2_5mev`` profile captures every windowed reducer call
    with ``n_E = 400`` (``linspace(1000, 20000, 400)``), ``n_targets = 1``,
    32 chunks from ``_chunk_bounds`` and ``n_l`` up to ~5e5 lines, almost all
    ``MODE_DIRECT`` with full-grid windows (broad lines). This regenerates
    those statistics synthetically -- no captured data is committed -- plus
    narrow (``MODE_CONV``) and far-out (``MODE_FAR``) lines for branch
    coverage.
    """
    e_grid = np.linspace(1000.0, 20000.0, n_e)
    tail = NodeTail(e_grid, n_t, x_c)
    e_r = rng.uniform(1000.0, 20000.0, n_l)
    # tiny a_width -> broad -> full-grid MODE_DIRECT (the real-case shape);
    # larger a_width -> narrow MODE_CONV windows; huge a_width and off-grid
    # E_r -> MODE_FAR rows.
    a_width = np.concatenate(
        (
            10.0 ** rng.uniform(-6.0, -4.0, n_l - 300),
            10.0 ** rng.uniform(-1.0, 1.0, 200),
            np.full(100, 1.0e9),
        )
    )
    e_r = np.concatenate((e_r[: n_l - 100], np.full(100, 1.0e12)))
    e_r = np.ascontiguousarray(e_r, dtype=np.float64)
    a_width = np.ascontiguousarray(a_width, dtype=np.float64)
    w = np.ascontiguousarray(
        np.stack([np.asarray(rng.uniform(-1.0, 1.0, n_l), dtype=np.float64) for _ in range(n_t)])
    )
    node, lo, hi, mode, mu2, mu3, mu4 = row_window_plan(tail, e_r, a_width)
    work = np.maximum(hi - lo + 1, 0) + np.where(mode == 1, tail.n, 0)
    bounds = _chunk_bounds(work.astype(np.float64))
    mu = np.ascontiguousarray(np.stack((mu2, mu3, mu4)))
    out = np.zeros((bounds.size - 1, w.shape[0], tail.n))
    return (
        e_r,
        a_width,
        w,
        np.ascontiguousarray(e_grid, dtype=np.float64),
        node,
        lo,
        hi,
        mode,
        mu,
        tail.step,
        bounds,
        out,
    )


def test_sincsq_window_reduce_captured_shape_parity():
    """Bit-identity at 1 and several thread counts on captured-shape inputs.

    The shapes mirror the real ``mos2_5mev`` reducer calls (400-point grid,
    one target, 32 chunks, ~5e4 lines, mostly full-grid ``MODE_DIRECT``
    windows); the Rust twin must match the Numba kernel bit for bit at every
    thread count, and the fast twin must be thread-count invariant.
    """
    rng = np.random.default_rng(705)
    args = _sincsq_captured_shape_case(rng)
    assert args[3].shape[0] == 400 and args[10].size - 1 == 32
    assert (args[7] == 1).sum() > 0.9 * args[7].size  # mostly MODE_DIRECT
    out_numba = args[-1].copy()
    _sincsq_window_reduce(*args[:-1], out_numba)
    fast = _sincsq_window_reduce_fast.for_mode("fast")
    out_fast_numba = args[-1].copy()
    fast(*args[:-1], out_fast_numba)
    for threads in (1, 2, 7, 11):
        out_native = args[-1].copy()
        _native.spectrum_sincsq_window_reduce(*args[:-1], out_native, threads=threads)
        assert_same_bits(out_native, out_numba)
        out_native_fast = args[-1].copy()
        _native.spectrum_sincsq_window_reduce_fast(*args[:-1], out_native_fast, threads=threads)
        # thread-count invariance is bit-exact; bounded parity vs the Numba
        # fast twin at 1e-12 as in test_sincsq_window_reduce_fast_bounded_parity
        out_seq_fast = args[-1].copy()
        _native.spectrum_sincsq_window_reduce_fast(*args[:-1], out_seq_fast, threads=1)
        assert_same_bits(out_native_fast, out_seq_fast)
        assert _max_rel_diff(out_native_fast, out_fast_numba) <= 1.0e-12


def test_sincsq_window_reduce_parity():
    rng = np.random.default_rng(703)
    for args in (_sincsq_caller_case(rng), _sincsq_hand_case(rng)):
        out_numba = args[-1].copy()
        _sincsq_window_reduce(*args[:-1], out_numba)
        for threads in THREAD_COUNTS:
            out_native = args[-1].copy()
            _native.spectrum_sincsq_window_reduce(*args[:-1], out_native, threads=threads)
            assert_same_bits(out_native, out_numba)


def test_sincsq_window_reduce_fast_bounded_parity():
    rng = np.random.default_rng(704)
    fast = _sincsq_window_reduce_fast.for_mode("fast")
    worst_fast = 0.0
    worst_repro = 0.0
    for args in (_sincsq_caller_case(rng), _sincsq_hand_case(rng)):
        out_fast = args[-1].copy()
        fast(*args[:-1], out_fast)
        out_repro = args[-1].copy()
        _sincsq_window_reduce(*args[:-1], out_repro)
        out_seq = args[-1].copy()
        _native.spectrum_sincsq_window_reduce_fast(*args[:-1], out_seq, threads=1)
        for threads in THREAD_COUNTS:
            out_native_fast = args[-1].copy()
            _native.spectrum_sincsq_window_reduce_fast(*args[:-1], out_native_fast, threads=threads)
            # Thread-count invariance of the Rust kernel is bit-exact.
            assert_same_bits(out_native_fast, out_seq)
            # Bounded parity against the Numba fast twin at rtol 1e-12, and
            # against the reproducible kernel (docstring bounds are tighter).
            worst_fast = max(worst_fast, _max_rel_diff(out_native_fast, out_fast))
            worst_repro = max(worst_repro, _max_rel_diff(out_native_fast, out_repro))
    assert worst_fast <= 1.0e-12, worst_fast
    assert worst_repro <= 1.0e-12, worst_repro


# ---------------------------------------------------------------------------
# _grouped_window_reduce.
# ---------------------------------------------------------------------------
def _grouped_caller_case(rng, n_e=200, n_rows=7, n_pol=2, x_c=100.0):
    """Inputs built exactly the way ``accumulate_grouped_windowed`` builds them."""
    e_grid = np.linspace(7900.0, 8100.0, n_e)
    dom_grid = 0.01 * e_grid + 2.0  # affine dispersion -> real window plan
    omega_grid = e_grid / 6.582119569e-16
    tail = NodeTail(e_grid, 1, x_c)
    e_vac = rng.uniform(7990.0, 8010.0, n_rows)
    e_vac[n_rows - 1] = e_grid[0] - 10.0 * tail.n * tail.step  # far flight -> MODE_FAR
    a_vac = rng.uniform(500.0, 2000.0, n_rows)
    half_dl = rng.normal(0.0, 1.0e-6, n_rows)
    apb = rng.uniform(1.0e-8, 1.0e-6, n_rows)
    bma = rng.uniform(1.0e-8, 1.0e-6, n_rows)
    q = 10.0 ** rng.uniform(-6.0, -2.0, n_rows)
    d = rng.uniform(1.0e8, 1.0e10, n_rows)
    g_phase = rng.uniform(-np.pi, np.pi, n_rows)
    l_esc = rng.uniform(1.0e-8, 1.0e-6, n_rows)
    coefs = [rng.normal(size=n_rows) + 1j * rng.normal(size=n_rows) for _ in range(n_pol)]
    starts = np.array([0, 0, 1, 2, n_rows - 2, n_rows - 1, n_rows], dtype=np.int64)
    f64 = [
        np.ascontiguousarray(a, dtype=np.float64)
        for a in (e_vac, a_vac, half_dl, apb, bma, q, d, g_phase, l_esc)
    ]
    grid64 = [np.ascontiguousarray(g, dtype=np.float64) for g in (e_grid, omega_grid, dom_grid)]
    cstack = np.ascontiguousarray(np.stack(coefs), dtype=np.complex128)
    node, lo, hi, mode, m2, m3, m4 = grouped_window_plan(
        tail, f64[:6], f64[6], f64[7], f64[8], list(cstack), starts, grid64
    )
    rows = np.diff(starts)
    work = rows * (np.maximum(hi - lo + 1, 0) + np.where(mode == 1, tail.n, 0))
    bounds = _chunk_bounds(work.astype(np.float64))
    mom = np.ascontiguousarray(np.stack((m2, m3, m4)))
    acc = np.zeros((bounds.size - 1, tail.n))
    return (
        *f64,
        cstack,
        starts,
        *grid64,
        float(FORMATION_SERIES_W2),
        node,
        lo,
        hi,
        mode,
        mom,
        tail.step,
        bounds,
        acc,
    )


def _grouped_hand_case(rng, n_e=12, n_rows=5, n_pol=2):
    """Hand-built plan: empty and single-row groups, the series and rational
    formation branches, all three modes, the tail switch and n_pol 1 and 2."""
    e_grid = 7900.0 + np.arange(n_e, dtype=np.float64)
    omega_grid = e_grid / 6.582119569e-16
    dom = rng.normal(0.0, 1.0e-3, n_e)
    e_vac = np.array([7901.0, 7903.0, 7903.0, 7905.0, 7908.0])
    a_vac = np.array([1.0, 2.0, 3.0, 0.5, 1.5])
    half_dl = rng.normal(0.0, 1.0e-9, n_rows)
    apb = rng.uniform(1.0e-7, 1.0e-6, n_rows)
    bma = rng.uniform(1.0e-7, 1.0e-6, n_rows)
    q = np.array([1.0e-5, 0.3, 0.1, 1.0e-4, 0.5])  # row 0 hits the series branch
    d = rng.uniform(1.0e8, 1.0e10, n_rows)
    g_phase = rng.uniform(-np.pi, np.pi, n_rows)
    l_esc = rng.uniform(1.0e-7, 1.0e-6, n_rows)
    coefs = np.ascontiguousarray(
        rng.normal(size=(n_pol, n_rows)) + 1j * rng.normal(size=(n_pol, n_rows))
    )
    starts = np.array([0, 0, 1, 3, n_rows], dtype=np.int64)  # empty, single, multi
    node = np.array([3, 4, 6, 9], dtype=np.int64)
    lo = np.array([2, 3, 5, 8], dtype=np.int64)
    hi = np.array([5, 8, 7, 10], dtype=np.int64)
    mode = np.array([0, 1, 0, 2], dtype=np.int64)  # conv, direct, conv, far
    mom = rng.uniform(-1.0, 1.0, (3, 4))
    bounds = np.array([0, 2, 4], dtype=np.int64)
    out = rng.uniform(-1.0, 1.0, (2, n_e))
    return (
        np.ascontiguousarray(e_vac),
        np.ascontiguousarray(a_vac),
        np.ascontiguousarray(half_dl),
        np.ascontiguousarray(apb),
        np.ascontiguousarray(bma),
        np.ascontiguousarray(q),
        np.ascontiguousarray(d),
        np.ascontiguousarray(g_phase),
        np.ascontiguousarray(l_esc),
        coefs,
        starts,
        np.ascontiguousarray(e_grid),
        np.ascontiguousarray(omega_grid),
        np.ascontiguousarray(dom),
        float(FORMATION_SERIES_W2),
        node,
        lo,
        hi,
        mode,
        np.ascontiguousarray(mom),
        1.0,
        bounds,
        out,
    )


def test_grouped_window_reduce_parity():
    rng = np.random.default_rng(705)
    cases = [
        _grouped_caller_case(rng),
        _grouped_caller_case(rng, n_rows=6, n_pol=1),
        _grouped_hand_case(rng),
        _grouped_hand_case(rng, n_pol=1),
    ]
    for args in cases:
        out_numba = args[-1].copy()
        _grouped_window_reduce(*args[:-1], out_numba)
        for threads in THREAD_COUNTS:
            out_native = args[-1].copy()
            _native.spectrum_grouped_window_reduce(*args[:-1], out_native, threads=threads)
            assert_same_bits(out_native, out_numba)


# ---------------------------------------------------------------------------
# _es_spread / _es_interp.
# ---------------------------------------------------------------------------
def _es_spread_case(rng, n, modes, eps, j0=3, aligned=False, negative=False):
    """Inputs built the way ``host_es_mode_transform`` builds them."""
    width = es_width(eps)
    n_fine = _fine_size(modes, width)
    shift = j0 + modes // 2
    if aligned:
        step = 2.0 * np.pi / n_fine
        phase = (np.arange(n) * step) % (2.0 * np.pi)  # u integral: width edges
    elif negative:
        phase = rng.uniform(-2.0 * np.pi, 2.0 * np.pi, n)
    else:
        phase = rng.uniform(0.0, 2.0 * np.pi, n)
    phase = np.ascontiguousarray(phase, dtype=np.float64)
    strengths = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
    sources = np.ascontiguousarray(strengths * np.exp(-1j * shift * phase), dtype=np.complex128)
    grid = np.zeros((2, n_fine), dtype=np.complex128)
    beta = _BETA_PER_WIDTH * width
    return phase, sources, n_fine, width, beta, grid


def test_es_spread_parity():
    rng = np.random.default_rng(706)
    cases = [
        _es_spread_case(rng, 37, 40, 1.0e-12),
        _es_spread_case(rng, 16, 64, 1.0e-15, aligned=True),  # even width: z == -1 edge
        _es_spread_case(rng, 9, 20, 1.0e-12, negative=True),  # negative x % two_pi
        _es_spread_case(rng, 1, 8, 1.0e-14, aligned=True),
    ]
    for phase, sources, n_fine, width, beta, grid in cases:
        grid_numba = grid.copy()
        grid_native = grid.copy()
        _es_spread(phase, sources, n_fine, width, beta, grid_numba)
        _native.spectrum_es_spread(phase, sources, n_fine, width, beta, grid_native)
        _assert_same_bits_c(grid_native, grid_numba)


def _es_interp_case(rng, modes, eps, n_x, j0=5):
    """Grid built the way ``host_es_mode_evaluate`` builds it."""
    width = es_width(eps)
    n_fine = _fine_size(modes, width)
    coeffs = rng.normal(size=modes) + 1j * rng.normal(size=modes)
    factors = _deconvolution(np, modes, n_fine, width)
    grid = np.zeros(n_fine, dtype=np.complex128)
    grid[np.arange(-(modes // 2), modes - modes // 2) % n_fine] = coeffs * factors
    grid = n_fine * sf.ifft(grid)
    x = np.ascontiguousarray(
        np.concatenate(
            (
                rng.uniform(0.0, 2.0 * np.pi, n_x),
                rng.uniform(-2.0 * np.pi, 0.0, 4),
                [0.0, 2.0 * np.pi, -2.0 * np.pi],
            )
        )
    )
    out = np.empty(x.size, dtype=np.complex128)
    beta = _BETA_PER_WIDTH * width
    return x, np.ascontiguousarray(grid), width, beta, out


def test_es_interp_parity():
    rng = np.random.default_rng(707)
    for x, grid, width, beta, out in (
        _es_interp_case(rng, 40, 1.0e-12, 60),
        _es_interp_case(rng, 33, 1.0e-15, 25, j0=0),
    ):
        out_numba = out.copy()
        _es_interp(x, grid, width, beta, out_numba)
        for threads in THREAD_COUNTS:
            out_native = out.copy()
            _native.spectrum_es_interp(x, grid, width, beta, out_native, threads=threads)
            _assert_same_bits_c(out_native, out_numba)


# ---------------------------------------------------------------------------
# _direct_rectangles.
# ---------------------------------------------------------------------------
def test_direct_rectangles_parity():
    rng = np.random.default_rng(708)
    # Rectangles built the way ``_positive_modes`` builds them.
    counts = np.array([0, 3, 5, 9, 17, 33, 100], dtype=np.int64)
    rectangles = np.ascontiguousarray(cutoff_rectangle_array(counts))
    n = counts.size
    phase = np.ascontiguousarray(rng.uniform(-np.pi, np.pi, n))
    constant = np.ascontiguousarray(rng.uniform(-2.0, 2.0, n))
    linear = np.ascontiguousarray(rng.uniform(-2.0, 2.0, n))
    dt = 2.0 * np.pi / 257.0
    out0 = np.zeros(counts[-1] + 1, dtype=np.complex128)
    out_numba = out0.copy()
    _direct_rectangles(phase, constant, linear, rectangles, dt, out_numba)
    for threads in THREAD_COUNTS:
        out_native = out0.copy()
        _native.spectrum_direct_rectangles(
            phase, constant, linear, rectangles, dt, out_native, threads=threads
        )
        _assert_same_bits_c(out_native, out_numba)
    # Hand-built rectangles: a zero-width one and an empty line range, with a
    # non-zero initial out (in-place accumulation).
    rects = np.array([[1, 4, 0, 3], [4, 4, 1, 2], [5, 8, 2, 2]], dtype=np.int64)
    out0 = rng.normal(size=8) + 1j * rng.normal(size=8)
    out_numba = out0.copy()
    _direct_rectangles(phase[:3], constant[:3], linear[:3], rects, dt, out_numba)
    for threads in THREAD_COUNTS:
        out_native = out0.copy()
        _native.spectrum_direct_rectangles(
            phase[:3], constant[:3], linear[:3], rects, dt, out_native, threads=threads
        )
        _assert_same_bits_c(out_native, out_numba)


# ---------------------------------------------------------------------------
# _node_sum_blocks (via the ``_host_node_sums`` construction).
# ---------------------------------------------------------------------------
def _node_sums_case(rng, n_e, nodes, P=np.pi):
    """Arrays built the way ``_host_node_sums`` builds them (scale = pi/P)."""
    e = np.ascontiguousarray(rng.uniform(7900.0, 8100.0, n_e))
    e[0] = 0.0  # with scale 1, node 0.2 gives x == 0.2 exactly (switch edge)
    q = np.ascontiguousarray(rng.uniform(-1.0, 1.0, n_e))
    node_arr = np.ascontiguousarray(
        np.concatenate(
            (
                rng.uniform(7900.0, 8100.0, max(nodes - 3, 0)),
                [0.2, np.nextafter(0.2, 0.0), 0.0],
            )
        )[:nodes]
    )
    scale = np.pi / P
    partial = np.zeros(((e.size + 65535) // 65536, node_arr.size))
    return e, q, node_arr, scale, partial


def test_node_sum_blocks_parity():
    rng = np.random.default_rng(709)
    # One block, switch edge x == 0.2 and x == 0 (series with y == 0).
    e, q, nodes, scale, partial0 = _node_sums_case(rng, 40, 6)
    p_numba = partial0.copy()
    _node_sum_blocks(e, q, nodes, scale, p_numba)
    for threads in THREAD_COUNTS:
        p_native = partial0.copy()
        _native.spectrum_node_sum_blocks(e, q, nodes, scale, p_native, threads=threads)
        assert_same_bits(p_native, p_numba)
        # The caller's reduction, ``partial.sum(axis=0)``, agrees as well.
        assert_same_bits(p_native.sum(axis=0), p_numba.sum(axis=0))
    # Two blocks: E longer than _NODE_SUM_BLOCK (block loop, block-order sum).
    e, q, nodes, scale, partial0 = _node_sums_case(rng, 65536 + 17, 4)
    p_numba = partial0.copy()
    _node_sum_blocks(e, q, nodes, scale, p_numba)
    for threads in THREAD_COUNTS:
        p_native = partial0.copy()
        _native.spectrum_node_sum_blocks(e, q, nodes, scale, p_native, threads=threads)
        assert_same_bits(p_native, p_numba)
        assert_same_bits(p_native.sum(axis=0), p_numba.sum(axis=0))


# ---------------------------------------------------------------------------
# Binding input validation.
# ---------------------------------------------------------------------------
def test_fortran_order_2d_inputs_raise():
    rng = np.random.default_rng(710)
    args = _sincsq_hand_case(rng)
    e_r, a_width, weights, e_grid, node, lo, hi, mode, mu, step, bounds, out = args
    with pytest.raises(ValueError, match="weights"):
        _native.spectrum_sincsq_window_reduce(
            e_r,
            a_width,
            np.asfortranarray(weights),
            e_grid,
            node,
            lo,
            hi,
            mode,
            mu,
            step,
            bounds,
            out.copy(),
        )
    with pytest.raises(ValueError, match="mu"):
        _native.spectrum_sincsq_window_reduce(
            e_r,
            a_width,
            weights,
            e_grid,
            node,
            lo,
            hi,
            mode,
            np.asfortranarray(mu),
            step,
            bounds,
            out.copy(),
        )
    with pytest.raises(ValueError, match="out"):
        _native.spectrum_sincsq_window_reduce(
            e_r,
            a_width,
            weights,
            e_grid,
            node,
            lo,
            hi,
            mode,
            mu,
            step,
            bounds,
            np.asfortranarray(out.copy()),
        )
    with pytest.raises(ValueError, match="out"):
        _native.spectrum_sincsq_window_reduce_fast(
            e_r,
            a_width,
            weights,
            e_grid,
            node,
            lo,
            hi,
            mode,
            mu,
            step,
            bounds,
            np.asfortranarray(out.copy()),
        )
    gargs = _grouped_hand_case(rng)
    (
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
        dom,
        series_w2,
        gnode,
        glo,
        ghi,
        gmode,
        mom,
        gstep,
        gbounds,
        gout,
    ) = gargs
    with pytest.raises(ValueError, match="coefs"):
        _native.spectrum_grouped_window_reduce(
            e_vac,
            a_vac,
            half_dl,
            apb,
            bma,
            q,
            d,
            g_phase,
            l_esc,
            np.asfortranarray(coefs),
            starts,
            e_grid,
            omega_grid,
            dom,
            series_w2,
            gnode,
            glo,
            ghi,
            gmode,
            mom,
            gstep,
            gbounds,
            gout.copy(),
        )
    with pytest.raises(ValueError, match="mom"):
        _native.spectrum_grouped_window_reduce(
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
            dom,
            series_w2,
            gnode,
            glo,
            ghi,
            gmode,
            np.asfortranarray(mom),
            gstep,
            gbounds,
            gout.copy(),
        )
    with pytest.raises(ValueError, match="out"):
        _native.spectrum_grouped_window_reduce(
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
            dom,
            series_w2,
            gnode,
            glo,
            ghi,
            gmode,
            mom,
            gstep,
            gbounds,
            np.asfortranarray(gout.copy()),
        )
    phase, sources, n_fine, width, beta, grid = _es_spread_case(rng, 12, 16, 1.0e-12)
    with pytest.raises(ValueError, match="sources"):
        _native.spectrum_es_spread(
            phase, np.asfortranarray(sources), n_fine, width, beta, grid.copy()
        )
    with pytest.raises(ValueError, match="grid"):
        _native.spectrum_es_spread(
            phase, sources, n_fine, width, beta, np.asfortranarray(grid.copy())
        )
    counts = np.array([3, 5, 9], dtype=np.int64)
    rects = np.ascontiguousarray(cutoff_rectangle_array(counts))
    n = counts.size
    with pytest.raises(ValueError, match="rectangles"):
        _native.spectrum_direct_rectangles(
            rng.uniform(-1.0, 1.0, n),
            rng.uniform(-1.0, 1.0, n),
            rng.uniform(-1.0, 1.0, n),
            np.asfortranarray(rects),
            0.1,
            np.zeros(10, dtype=np.complex128),
        )
    e, q, nodes, scale, partial = _node_sums_case(rng, 65536 + 1, 4)  # two blocks
    with pytest.raises(ValueError, match="partial"):
        _native.spectrum_node_sum_blocks(e, q, nodes, scale, np.asfortranarray(partial.copy()))


def test_window_out_of_range_raises():
    rng = np.random.default_rng(711)
    args = list(_sincsq_hand_case(rng))
    args[6][0] = args[6][0] + 10_000  # hi far beyond E_grid on a scored window
    with pytest.raises(ValueError, match="window"):
        _native.spectrum_sincsq_window_reduce(*args[:-1], args[-1].copy())
    # A negative thread count is a ValueError, not a panic.
    with pytest.raises(ValueError, match="threads"):
        _native.spectrum_sincsq_window_reduce(*args[:-1], args[-1].copy(), threads=-1)
