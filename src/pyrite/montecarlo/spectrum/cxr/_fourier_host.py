"""Host (CPU) Fourier-domain bin-mean line reduction (#1230).

The NumPy-backend counterpart of ``_fourier_cuda.cuda_fourier_bin_mean_reduce``.
It uses the same per-line exact cutoff, period
(``fourier_period``), broad-line route (``_bin_broad``) and envelope-image
correction (``_bin_fourier``). Large rectangles go through a two-row type-1
NUFFT: the exponential-of-semicircle (ES) kernel of ``_fourier_spread``
(Barnett, Magland and af Klinteberg, SIAM J. Sci. Comput. 41 (2019) C479),
spread by a serial numba loop and transformed with ``scipy.fft``. Smaller
rectangles take a direct numba sum. Rectangles and (rectangle, mode) items run
in parallel, but their contributions are added in rectangle order, so a host
result does not depend on thread count.

Non-uniform axes (#1390, #1392) take :func:`host_segmented_bin_mean_reduce`:
the uniform runs of :func:`uniform_runs` share one line transform
(:func:`host_fourier_runs_reduce`), and the remaining bins are gathered onto
one axis (:func:`leftover_bins`) for one numba near/far call.

Without these routes, CPU bin-mean scoring builds a dense ``(line, bin)``
matrix, and its cost grows with lines × bins. With them, the cost grows
mainly with lines, as on the device.

Validation: cxr-line-fourier-reduction
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Lock

import numpy as np
import scipy.fft as sf
from numba import get_num_threads, njit, prange

from ...._native_cpu import load_native_cpu
from ...._util.env import env_value
from ...progress_spans import active, share, weighted_ticks
from ._bin_broad import broad_bin_mean_reduce, broad_width_for_axis
from ._bin_fourier import (
    FOURIER_MAX_LINE_MODES,
    FOURIER_MIN_RESIDUAL_TOL,
    FOURIER_RESIDUAL_TOL,
    _envelope_image_correction,
    fourier_period,
)
from ._bin_mean_jit import host_near_far_bin_mean_reduce
from ._fourier_host_setup import host_cutoff_rectangles, sorted_line_terms, stable_mode_order
from ._fourier_spread import _BETA_PER_WIDTH, _deconvolution, _fine_size, es_width

#: Lines queued per target before a host flush (three FP64 arrays each).
HOST_FOURIER_FLUSH_LINES = 4_000_000
#: A rectangle at least this large (sources × modes) takes the NUFFT; the
#: device route's threshold.
_NUFFT_MIN_WORK = 262_144
_NUFFT_MIN_SOURCES = 64
_NUFFT_MIN_MODES = 32
#: Direct-rectangle chunks per Numba thread (#1966): equal line work per chunk;
#: several per thread absorb uneven thread speed. Never changes results.
_DIRECT_CHUNKS_PER_THREAD = 4
#: Lines per direct-rectangle block and modes between exact phase anchors (#1978).
_DIRECT_BLOCK_LINES = 2048
_DIRECT_ANCHOR = 64


class _HostFactorCache:
    """Process-local, byte-bounded LRU of immutable ES deconvolution arrays.

    The lock protects retention and accounting, not expensive factor builds.
    Concurrent misses may build twice; the second insertion reuses the first.
    Evicted arrays held by an active transform remain valid.
    """

    def __init__(self, limit_bytes):
        self._limit = limit_bytes
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = Lock()

    def get(self, modes, n_fine, width):
        key = (modes, n_fine, width)
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        factors = _deconvolution(np, modes, n_fine, width)
        factors.flags.writeable = False
        if factors.nbytes > self._limit:
            return factors
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            while self._bytes + factors.nbytes > self._limit:
                _, old = self._items.popitem(last=False)
                self._bytes -= old.nbytes
            self._items[key] = factors
            self._bytes += factors.nbytes
        return factors


# Shared by both host transform types. The budget is retained array bytes
# per process, not a bound on temporary workspaces or live evicted arrays.
_HOST_FACTOR_CACHE = _HostFactorCache(128 << 20)


def _cached_deconvolution(modes, n_fine, width):
    return _HOST_FACTOR_CACHE.get(modes, n_fine, width)


@njit(cache=True, nogil=True)
def _es_spread(x, s0, s1, shift, n_fine, width, beta, grid):  # pragma: no cover - numba
    """Spread ``(s0, s1)[k] exp(-i shift x_k)`` onto the interleaved ``(n_fine, 2)`` grid.

    The shift modulation is applied per point here, and both rows of a fine
    point share one cache line (#1978; before it, a NumPy modulation pass and
    a ``(2, n_fine)`` grid).
    """
    two_pi = 2.0 * np.pi
    step = two_pi / n_fine
    half = 0.5 * width
    for k in range(x.shape[0]):
        angle = -shift * x[k]
        modulation = complex(np.cos(angle), np.sin(angle))
        v0 = s0[k] * modulation
        v1 = s1[k] * modulation
        u = (x[k] % two_pi) / step
        l0 = int(np.ceil(u - half))
        for p in range(width):
            index = l0 + p
            z = (index - u) / half
            arg = 1.0 - z * z
            if arg <= 0.0:
                continue
            phi = np.exp(beta * (np.sqrt(arg) - 1.0))
            index %= n_fine
            grid[index, 0] += phi * v0
            grid[index, 1] += phi * v1


def host_es_mode_transform(phase, strengths, j0, j1, *, eps=1e-12):
    """Two-row type-1 transform ``sum_k strengths[r, k] exp(-i j phase_k)``, ``j0 <= j < j1``.

    Host counterpart of ``_fourier_spread.es_mode_transform`` with the same
    kernel width, shape parameter, upsampling and deconvolution.
    ``strengths`` is any pair of real or complex rows, such as a tuple of two
    line-array views (no stacked copy).

    Validation: cxr-line-fourier-reduction
    """
    modes = j1 - j0
    width = es_width(eps)
    n_fine = _fine_size(modes, width)
    shift = j0 + modes // 2
    phase = np.ascontiguousarray(phase, dtype=np.float64)
    s0, s1 = (np.ascontiguousarray(row) for row in strengths)
    grid = np.zeros((n_fine, 2), dtype=np.complex128)
    _es_spread(phase, s0, s1, float(shift), n_fine, width, _BETA_PER_WIDTH * width, grid)
    spectrum = sf.fft(grid, axis=0, overwrite_x=True)
    centred = np.arange(-(modes // 2), modes - modes // 2) % n_fine
    factors = _cached_deconvolution(modes, n_fine, width)
    return spectrum[centred].T * factors


@njit(parallel=True, cache=True)
def _es_interp(x, grid, width, beta, out):  # pragma: no cover - numba
    """``out[k] = sum_l phi(l step - x_k) grid[l]``; one fixed-order sum per point."""
    n_fine = grid.shape[0]
    two_pi = 2.0 * np.pi
    step = two_pi / n_fine
    half = 0.5 * width
    for k in prange(x.shape[0]):
        u = (x[k] % two_pi) / step
        l0 = int(np.ceil(u - half))
        acc = 0.0j
        for p in range(width):
            index = l0 + p
            z = (index - u) / half
            arg = 1.0 - z * z
            if arg <= 0.0:
                continue
            acc += np.exp(beta * (np.sqrt(arg) - 1.0)) * grid[index % n_fine]
        out[k] = acc


def _type2_fine_size(modes, width):
    """Round up the ES fine grid to avoid large-prime FFT lengths (#1500)."""
    return sf.next_fast_len(_fine_size(modes, width))


def host_es_mode_evaluate(coeffs, j0, x, *, eps=1e-12, factors=None):
    """Type-2 transform ``sum_j coeffs[j - j0] exp(i j x_k)`` for ``j0 <= j < j0 + len(coeffs)``.

    Approximates the analytic adjoint of :func:`host_es_mode_transform` with
    the same ES kernel width and shape parameter. The type-2 fine grid rounds
    up to an FFT-friendly length (#1500), so its discrete operator need not
    be the exact adjoint of the type-1 grid. Deconvolve on the actual grid,
    inverse FFT, then interpolate at each point (#1392).
    Points are independent, so the result does not depend on thread count.
    ``factors`` reuses precomputed deconvolution factors for ``len(coeffs)``
    modes at :func:`_type2_fine_size` and this kernel width.

    Validation: cxr-line-fourier-reduction
    """
    coeffs = np.asarray(coeffs, dtype=np.complex128)
    x = np.ascontiguousarray(x, dtype=np.float64)
    modes = coeffs.size
    width = es_width(eps)
    n_fine = _type2_fine_size(modes, width)
    shift = j0 + modes // 2
    if factors is None:
        factors = _cached_deconvolution(modes, n_fine, width)
    grid = np.zeros(n_fine, dtype=np.complex128)
    grid[np.arange(-(modes // 2), modes - modes // 2) % n_fine] = coeffs * factors
    grid = n_fine * sf.ifft(grid)
    out = np.empty(x.size, dtype=np.complex128)
    _es_interp(x, grid, width, _BETA_PER_WIDTH * width, out)
    return out * np.exp(1j * shift * x)


@njit(cache=True, inline="always")
def _direct_blocks(rectangles):  # pragma: no cover - numba
    """Fixed line blocks of each rectangle: offsets, owners, scratch offsets, work.

    Blocks hold at most ``_DIRECT_BLOCK_LINES`` lines, independent of thread
    count, so the per-block partial sums are too.
    """
    n = rectangles.shape[0]
    first = np.zeros(n + 1, dtype=np.int64)
    for r in range(n):
        lines = rectangles[r, 3] - rectangles[r, 2]
        first[r + 1] = first[r] + max(1, (lines + _DIRECT_BLOCK_LINES - 1) // _DIRECT_BLOCK_LINES)
    blocks = first[n]
    owner = np.empty(blocks, dtype=np.int64)
    slots = np.zeros(blocks + 1, dtype=np.int64)
    work = np.zeros(blocks + 1, dtype=np.int64)
    for r in range(n):
        modes = rectangles[r, 1] - rectangles[r, 0]
        for b in range(first[r], first[r + 1]):
            lo = rectangles[r, 2] + (b - first[r]) * _DIRECT_BLOCK_LINES
            lines = min(lo + _DIRECT_BLOCK_LINES, rectangles[r, 3]) - lo
            owner[b] = r
            slots[b + 1] = slots[b] + modes
            work[b + 1] = work[b] + (lines + 1) * modes
    return first, owner, slots, work


@njit(cache=True, inline="always")
def _rotate_line(j0, modes, phase, c, lin, part, base):  # pragma: no cover - numba
    """Add ``(c, lin) exp(-i j phase)`` for ``j0 <= j < j0 + modes`` to ``part``.

    ``exp(-i j phase)`` advances by one complex rotation per mode and is
    re-evaluated exactly every ``_DIRECT_ANCHOR`` modes, which bounds the
    recurrence's rounding growth.
    """
    sr = np.cos(phase)
    si = -np.sin(phase)
    for t0 in range(0, modes, _DIRECT_ANCHOR):
        angle = -(j0 + t0) * phase
        zr = np.cos(angle)
        zi = np.sin(angle)
        for t in range(t0, min(t0 + _DIRECT_ANCHOR, modes)):
            q = base + t
            part[0, q] += c * zr
            part[1, q] += c * zi
            part[2, q] += lin * zr
            part[3, q] += lin * zi
            zr, zi = zr * sr - zi * si, zr * si + zi * sr


@njit(parallel=True, cache=True)
def _direct_rectangles(phase, constant, linear, rectangles, dt, out, n_chunks):  # pragma: no cover
    """Accumulate triangle moments of small rectangles in one parallel call.

    Each rectangle's lines are split into fixed blocks; every block sums its
    lines' modes into its own scratch slice by a rotation recurrence
    (:func:`_rotate_line`), and the slices are then added to ``out`` in
    rectangle and block order. The result does not depend on thread count or
    chunking (#1978; before it, one ``cos``/``sin`` pair per line and mode).

    The blocks run in ``n_chunks`` contiguous chunks of equal line work
    (#1966). Rectangles arrive sorted by mode count, so a static split would
    give the last threads most of the high-mode work. Any threading layer can
    run these chunks, unlike Numba's dynamic chunk size, which needs TBB.

    Validation: cxr-line-fourier-reduction
    """
    first, owner, slots, work = _direct_blocks(rectangles)
    blocks = owner.size
    part = np.zeros((4, slots[blocks]))
    n_chunks = max(1, min(blocks, n_chunks))
    targets = np.empty(n_chunks + 1, dtype=np.int64)
    for c in range(n_chunks + 1):
        targets[c] = (work[blocks] * c) // n_chunks
    bounds = np.searchsorted(work, targets)
    bounds[0], bounds[n_chunks] = 0, blocks
    for chunk in prange(n_chunks):
        for b in range(bounds[chunk], bounds[chunk + 1]):
            r = owner[b]
            j0, modes = rectangles[r, 0], rectangles[r, 1] - rectangles[r, 0]
            lo = rectangles[r, 2] + (b - first[r]) * _DIRECT_BLOCK_LINES
            for k in range(lo, min(lo + _DIRECT_BLOCK_LINES, rectangles[r, 3])):
                _rotate_line(j0, modes, phase[k], constant[k], linear[k], part, slots[b])
    for r in range(rectangles.shape[0]):
        j0 = rectangles[r, 0]
        for t in range(rectangles[r, 1] - j0):
            re0 = im0 = re1 = im1 = 0.0
            for b in range(first[r], first[r + 1]):
                q = slots[b] + t
                re0 += part[0, q]
                im0 += part[1, q]
                re1 += part[2, q]
                im1 += part[3, q]
            j = j0 + t
            out[j] += complex(re0 - dt * j * re1, im0 - dt * j * im1)


def _positive_modes(E, a, w, c0, period, eps):
    """Host exact-cutoff partition with small rectangles accumulated in one call.

    Same triangle moments as ``partitioned_positive_modes``. The dense host
    planner groups low cutoff bits to reduce repeated direct phase setup.
    Large rectangles retain the ES NUFFT.

    Validation: cxr-line-fourier-reduction
    """
    dt = 2.0 * np.pi / period
    counts = np.floor(2.0 * a / dt).astype(np.int64)
    order = stable_mode_order(counts)
    counts, phase, constant, linear = sorted_line_terms(
        *(np.ascontiguousarray(v, dtype=np.float64) for v in (E, a, w)), counts, order, c0, dt
    )
    del order
    rectangles = host_cutoff_rectangles(counts)
    positive = np.zeros(int(counts[-1]) + 1, dtype=np.complex128)
    del counts
    modes = rectangles[:, 1] - rectangles[:, 0]
    sources = rectangles[:, 3] - rectangles[:, 2]
    large = (
        (sources >= _NUFFT_MIN_SOURCES)
        & (modes >= _NUFFT_MIN_MODES)
        & (sources * modes >= _NUFFT_MIN_WORK)
    )
    direct = rectangles[~large]
    jobs = rectangles[large]
    chunks = _DIRECT_CHUNKS_PER_THREAD * get_num_threads()
    # Progress (#1955): direct rectangles in ordered chunks, then NUFFT jobs.
    reporting = active()
    if reporting and len(direct):
        with share(0.0, 0.5 if len(jobs) else 1.0):
            for part in _direct_chunks(direct):
                _direct_rectangles(phase, constant, linear, part, dt, positive, chunks)
    else:
        _direct_rectangles(phase, constant, linear, direct, dt, positive, chunks)
    if not len(jobs):
        return positive

    def transform(rect):
        j0, j1, lo, hi = rect
        strengths = (constant[lo:hi], linear[lo:hi])
        return host_es_mode_transform(phase[lo:hi], strengths, j0, j1, eps=eps)

    # The spreader releases the GIL and scipy.fft threads, so rectangles
    # transform concurrently (#1390); they are added in rectangle order, so the
    # sum does not depend on the worker count.
    scope = share(0.5 if len(direct) else 0.0, 1.0) if reporting else nullcontext()
    with scope:
        tick = weighted_ticks(_rectangle_work(jobs), "transforms") if reporting else None
        with ThreadPoolExecutor(max_workers=_transform_workers(len(jobs))) as pool:
            for done, ((j0, j1, _, _), moments) in enumerate(
                zip(jobs, pool.map(transform, jobs), strict=True), start=1
            ):
                positive[j0:j1] += moments[0] - dt * np.arange(j0, j1) * moments[1]
                if tick is not None:
                    tick(done)
    return positive


#: Ordered chunks of direct rectangles when progress is reported (#1955).
_DIRECT_PROGRESS_CHUNKS = 32


def _rectangle_work(rectangles):
    """Lines times modes of each ``(j0, j1, lo, hi)`` rectangle, a cost proxy."""
    return (rectangles[:, 1] - rectangles[:, 0]) * (rectangles[:, 3] - rectangles[:, 2])


def _direct_chunks(rectangles):
    """``rectangles`` whole, or in ordered equal-work chunks while reporting progress.

    :func:`_direct_rectangles` adds rectangles to ``out`` in their order and
    fills each (rectangle, mode) scratch slot independently, so consecutive
    chunks give the bit-identical sum.
    """
    if not len(rectangles):
        yield rectangles
        return
    weights = _rectangle_work(rectangles)
    tick = weighted_ticks(weights, "line rectangles")
    if tick is None:
        yield rectangles
        return
    work = np.cumsum(weights, dtype=np.float64)
    targets = work[-1] * np.arange(1, _DIRECT_PROGRESS_CHUNKS) / _DIRECT_PROGRESS_CHUNKS
    cuts = np.unique(np.searchsorted(work, targets, side="right"))
    start = 0
    for stop in (*cuts.tolist(), len(rectangles)):
        if stop > start:
            yield rectangles[start:stop]
            tick(stop)
            start = stop


def _transform_workers(n_jobs):
    """Worker threads for the host ES rectangles: numba's thread budget, at least one."""
    return max(1, min(int(n_jobs), get_num_threads()))


_NODE_SUM_BLOCK = 1 << 16


@njit(parallel=True, cache=True)
def _node_sum_blocks(E, q, nodes, scale, partial):  # pragma: no cover - numba
    """``partial[b, i] = sum_{l in block b} q_l g(scale (c_i - E_l))``, ``g = csc^2 - 1/x^2``."""
    for b in prange(partial.shape[0]):
        lo = b * _NODE_SUM_BLOCK
        hi = min(lo + _NODE_SUM_BLOCK, E.shape[0])
        for i in range(nodes.shape[0]):
            acc = 0.0
            for k in range(lo, hi):
                x = scale * (nodes[i] - E[k])
                y = x * x
                if abs(x) < 0.2:
                    tail = 2 / 10395 + y * (1382 / 58046625 + y * (4 / 1403325))
                    g = 1 / 3 + y * (1 / 15 + y * (2 / 189 + y * (1 / 675 + y * tail)))
                else:
                    sx = np.sin(x)
                    g = 1.0 / (sx * sx) - 1.0 / y
                acc += q[k] * g
            partial[b, i] = acc


def _host_node_sums(E_res, q, nodes, P):
    """Host ``_envelope_node_sums``: line blocks summed in block order (#1390).

    Same ``1/sin^2 x - 1/x^2`` series/closed-form split as
    ``_inv_sin_sq_minus_inv_sq``; FP64 summation order differs only.

    Validation: cxr-line-fourier-reduction
    """
    if env_value("PYRITE_FERRITE_FOURIER_NODE_SUMS") == "1":
        native = load_native_cpu(force=True)
        kernel = getattr(native, "spectrum_node_sum_blocks", None)
        if not callable(kernel):
            raise RuntimeError("Fourier node sums require a pyrite-ferrite wheel with the kernel.")
        E, q, nodes = (np.require(a, np.float64, ("C", "A")) for a in (E_res, q, nodes))
        partial = kernel(E, q, nodes, np.pi / P)
    else:
        E = np.ascontiguousarray(E_res, dtype=np.float64)
        nodes = np.ascontiguousarray(nodes, dtype=np.float64)
        partial = np.zeros(((E.size + _NODE_SUM_BLOCK - 1) // _NODE_SUM_BLOCK, nodes.size))
        _node_sum_blocks(E, np.ascontiguousarray(q, dtype=np.float64), nodes, np.pi / P, partial)
    return partial.sum(axis=0) if partial.shape[0] else np.zeros(nodes.size)


def host_fourier_bin_mean_reduce(
    E_res,
    a_width,
    weight,
    axis,
    *,
    residual_tol=FOURIER_RESIDUAL_TOL,
    broad_width_eV=1000.0,
    eps=1e-12,
    max_line_modes=FOURIER_MAX_LINE_MODES,
    _retry_over_cap=True,
):
    """``sum_l w_l mean_k(line l)`` on uniform bins ``axis = (c0, h, n_bins)``, host FP64.

    Same contract and bounds as ``cuda_fourier_bin_mean_reduce``: broad lines
    on the 64-node route, the rest from exact-cutoff coefficients (ES NUFFT
    using requested kernel accuracy ``eps`` on large rectangles, direct sums otherwise), the bin
    multiplier, ``j mod N`` folding, one inverse FFT and the closed-form
    envelope-image correction. Lines with more than ``max_line_modes``
    positive modes (default :data:`FOURIER_MAX_LINE_MODES`, #1320) get
    one retry at their own period (#1500); only lines still over the cap
    take the numba near/far evaluator. ``None`` keeps every line on Fourier.

    Validation: cxr-line-fourier-reduction, cxr-line-broad-interpolation
    """
    c0, h, n_bins = axis
    if not residual_tol >= FOURIER_MIN_RESIDUAL_TOL:
        raise ValueError(f"residual_tol must be >= {FOURIER_MIN_RESIDUAL_TOL:g}")
    E = np.asarray(E_res, dtype=np.float64).ravel()
    a = np.asarray(a_width, dtype=np.float64).ravel()
    w = np.asarray(weight, dtype=np.float64).ravel()
    if not (E.shape == a.shape == w.shape):
        raise ValueError("E_res, a_width and weight must have one shape")
    keep = w != 0.0
    if not keep.all():
        E, a, w = E[keep], a[keep], w[keep]
    del keep
    out = np.zeros(n_bins, dtype=np.float64)
    if E.size == 0:
        return out
    finite = np.isfinite(E).all() and np.isfinite(w).all() and np.isfinite(a).all()
    if not (finite and (a > 0.0).all()):
        raise ValueError("lines need finite E_res and weight and positive finite a_width")
    if broad_width_eV is not None:
        broad_width_eV = broad_width_for_axis(h, (n_bins - 1) * h, residual_tol, broad_width_eV)
        broad = a <= np.pi / broad_width_eV
        if broad.any():
            out += broad_bin_mean_reduce(
                E[broad], a[broad], w[broad], c0, h, n_bins, tolerance=residual_tol
            )
            E, a, w = E[~broad], a[~broad], w[~broad]
            if E.size == 0:
                return out
    n_fft, P, _ = fourier_period(
        np.array([E.min(), E.max()]), np.array([a.min()]), c0, h, n_bins, residual_tol=residual_tol
    )
    # Same count as ``_positive_modes``; removing lines only shrinks the span,
    # so P keeps its image bounds.
    if max_line_modes is not None:
        over = np.floor(2.0 * a / (2.0 * np.pi / P)) > max_line_modes
        if over.any():
            # #1500: replan only a strict subset. If every line is over,
            # its extrema (and hence its period) cannot change. Bound the
            # retry to one pass; remaining over-cap lines keep near/far.
            if _retry_over_cap and not over.all():
                with share(0.0, 0.0):  # a small subset; the main pass reports
                    out += host_fourier_bin_mean_reduce(
                        E[over],
                        a[over],
                        w[over],
                        axis,
                        residual_tol=residual_tol,
                        broad_width_eV=None,
                        eps=eps,
                        max_line_modes=max_line_modes,
                        _retry_over_cap=False,
                    )
            else:
                out += host_near_far_bin_mean_reduce(E[over], a[over], w[over], axis)
            E, a, w = E[~over], a[~over], w[~over]
            if E.size == 0:
                return out
    positive = _positive_modes(E, a, w, c0, P, eps)
    t = (2.0 * np.pi / P) * np.arange(positive.size, dtype=np.float64)
    positive *= np.sinc(t * (h / (2.0 * np.pi)))
    positive[0] = 0.0
    if positive.size <= n_fft:
        folded = np.zeros(n_fft, dtype=np.complex128)
        folded[: positive.size] = positive
    else:
        idx = np.arange(positive.size) % n_fft
        folded = np.bincount(idx, positive.real, minlength=n_fft) + 1j * np.bincount(
            idx, positive.imag, minlength=n_fft
        )
    g0 = float(np.sum(w * np.pi / a))
    # A multi-million-point inverse FFT, threaded on the caller's Numba team
    # size (#1978); its bits do not depend on the worker count (tested).
    spectrum = sf.ifft(folded, overwrite_x=True, workers=get_num_threads())
    out += (g0 + 2.0 * (n_fft * spectrum[:n_bins]).real) / P
    out -= _envelope_image_correction(E, a, w, c0, h, n_bins, P, node_sums=_host_node_sums)
    return out


def host_fourier_runs_reduce(
    E_res,
    a_width,
    weight,
    axes,
    *,
    residual_tol=FOURIER_RESIDUAL_TOL,
    broad_width_eV=1000.0,
    eps=1e-12,
    max_line_modes=FOURIER_MAX_LINE_MODES,
):
    """Per-run bin means on uniform ``axes``, one line transform for all (#1392).

    The shared-mode form of :func:`host_fourier_bin_mean_reduce` called once
    per axis: same exact-cutoff coefficients, broad route, over-cap retry (#1500),
    near/far fallback and envelope-image correction, at the largest run period and broad
    threshold, with an ES type-2 evaluation (:func:`host_es_mode_evaluate`)
    at each run's centres (``_fourier_runs``).

    Validation: cxr-line-fourier-reduction, cxr-line-broad-interpolation
    """
    from ._fourier_runs import fourier_runs_reduce

    E = np.asarray(E_res, dtype=np.float64).ravel()
    a = np.asarray(a_width, dtype=np.float64).ravel()
    w = np.asarray(weight, dtype=np.float64).ravel()
    if not (E.shape == a.shape == w.shape):
        raise ValueError("E_res, a_width and weight must have one shape")
    keep = w != 0.0
    E, a, w = E[keep], a[keep], w[keep]
    finite = np.isfinite(E).all() and np.isfinite(w).all() and np.isfinite(a).all()
    if not (finite and (a > 0.0).all()):
        raise ValueError("lines need finite E_res and weight and positive finite a_width")
    factors = {}

    def evaluate(coeffs, x):
        # One deconvolution per flush: every width group has the same modes.
        if coeffs.size not in factors:
            width = es_width(eps)
            factors[coeffs.size] = _cached_deconvolution(
                coeffs.size, _type2_fine_size(coeffs.size, width), width
            )
        return host_es_mode_evaluate(coeffs, 0, x, eps=eps, factors=factors[coeffs.size])

    return fourier_runs_reduce(
        E,
        a,
        w,
        list(axes),
        xp=np,
        to_host=np.asarray,
        positive_modes=lambda E, a, w, c0, P: _positive_modes(E, a, w, c0, P, eps),
        evaluate=evaluate,
        broad_reduce=lambda *args: broad_bin_mean_reduce(*args, tolerance=residual_tol),
        near_far=host_near_far_bin_mean_reduce,
        node_sums=_host_node_sums,
        residual_tol=residual_tol,
        broad_width_eV=broad_width_eV,
        max_line_modes=max_line_modes,
    )


#: Shortest uniform run of a non-uniform axis that takes its own Fourier
#: transform (#1390). Each run costs about one transform of every line, the
#: near/far evaluator about ``lines`` exact pairs per bin; on the #1320 flush
#: (4.2M lines) a 64-bin run costs about as much either way.
HOST_SEGMENT_MIN_BINS = 64


def uniform_runs(edges, *, min_bins=HOST_SEGMENT_MIN_BINS):
    """Split ``edges`` into ``(start, stop, axis)`` bin runs; ``axis`` is ``None`` off-Fourier.

    Maximal runs of equal bin widths (to ``1e-9`` relative) with at least
    ``min_bins`` bins carry their :func:`fourier_bin_axis`; every other bin is
    in a run with ``axis=None``. Runs are contiguous and cover every bin.
    """
    from ._bin_quadrature import fourier_bin_axis

    widths = np.diff(np.asarray(edges, dtype=np.float64))
    breaks = np.flatnonzero(np.abs(np.diff(widths)) > 1e-9 * np.abs(widths[1:])) + 1
    runs = []
    for start, stop in zip(np.r_[0, breaks], np.r_[breaks, widths.size], strict=True):
        start, stop = int(start), int(stop)
        axis = fourier_bin_axis(edges[start : stop + 1]) if stop - start >= min_bins else None
        if axis is None and runs and runs[-1][2] is None:
            runs[-1] = (runs[-1][0], stop, None)
        else:
            runs.append((start, stop, axis))
    return runs


def leftover_bins(edges, runs):
    """Every off-Fourier bin of ``runs`` on one ascending axis, or ``None`` (#1390).

    Returns ``(sub_edges, sub_bins, bins)``: the edges of each ``axis=None`` run
    concatenated, so the gap between two runs becomes one extra bin, with
    ``sub_bins`` the positions of the real bins on that axis and ``bins`` their
    indices on ``edges``. One near/far call then covers bins scattered between
    Fourier runs; a call per single bin leaves the device kernel one block and
    the host evaluator one thread.
    """
    pieces, sub_bins, bins, offset = [], [], [], 0
    for start, stop, axis in runs:
        if axis is None:
            pieces.append(edges[start : stop + 1])
            sub_bins.append(np.arange(offset, offset + stop - start))
            bins.append(np.arange(start, stop))
            offset += stop - start + 1
    if not pieces:
        return None
    return np.concatenate(pieces), np.concatenate(sub_bins), np.concatenate(bins)


def leftover_inv_width(sub_edges, sub_bins, bins, inv_width):
    """``1 / width`` on the :func:`leftover_bins` axis; real bins keep ``inv_width``."""
    sub_inv = 1.0 / np.diff(sub_edges)
    sub_inv[sub_bins] = np.asarray(inv_width, dtype=np.float64)[bins]
    return sub_inv


def host_segmented_bin_mean_reduce(E_res, a_width, weight, edges, inv_width, runs=None):
    """``sum_l w_l mean_k(line l)`` on any ascending ``edges``, host FP64 (#1390).

    A bin mean depends only on its own edges, so each uniform run of
    :func:`uniform_runs` takes :func:`host_fourier_bin_mean_reduce` on its
    sub-axis, and the remaining bins one numba near/far call
    (:func:`leftover_bins`). A
    piecewise-uniform axis (as built from resonance-local grids) then costs a
    few transforms instead of ``lines * bins`` pairs.

    Validation: cxr-line-fourier-reduction, sinc-bin-far-envelope
    """
    from ._bin_mean_jit import host_near_far_edges_reduce

    edges = np.asarray(edges, dtype=np.float64)
    inv_width = np.asarray(inv_width, dtype=np.float64)
    out = np.zeros(edges.size - 1, dtype=np.float64)
    runs = uniform_runs(edges) if runs is None else runs
    fourier = [(start, stop, axis) for start, stop, axis in runs if axis is not None]
    if fourier:
        parts = host_fourier_runs_reduce(E_res, a_width, weight, [r[2] for r in fourier])
        for (start, stop, _), part in zip(fourier, parts, strict=True):
            out[start:stop] = part
    leftover = leftover_bins(edges, runs)
    if leftover is not None:
        sub_edges, sub_bins, bins = leftover
        sub_inv = leftover_inv_width(sub_edges, sub_bins, bins, inv_width)
        out[bins] = host_near_far_edges_reduce(E_res, a_width, weight, sub_edges, sub_inv)[sub_bins]
    return out
