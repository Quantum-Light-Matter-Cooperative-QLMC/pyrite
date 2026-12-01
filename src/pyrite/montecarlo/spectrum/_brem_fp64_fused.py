"""Covered FP64 BremsLib spectrum reduction on CuPy GPUs.

The caller performs geometry, attenuation, coverage and fallback accounting
before dispatch. Fusion changes reduction order, not the cell model.
Uncovered, isotropic and non-CuPy paths retain the original scorer.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import numpy as np

from ._selection_zero_share import zero_share_spectrum

_TRIAL: ContextVar[dict | None] = ContextVar("brem_fp64_fused_trial", default=None)
_OBSERVE: ContextVar[dict | None] = ContextVar("brem_fp64_fused_observe", default=None)
_ROW_TILE = 65536
_THREADS = 128
# #1575 crossover (v3 kernel, CUDA 16752 / ROCm 16753): fused spectrum calls
# match or beat portable at every measured size, so the floor only skips
# sub-millisecond calls; band calls lose below ~1000 rows on CUDA and ~250 on
# ROCm, where staging and the ordered reduction dominate.
_MIN_CELLS = 250_000
_BAND_MIN_CELLS = 1_000_000
#: ``PYRITE_BREM_FP64_FUSED`` values; ``auto`` (the default) dispatches eligible calls.
FUSED_MODES = ("auto", "portable")
_BAND_MIN_ROWS_CUDA = 1024
_BAND_MIN_ROWS_ROCM = 256
# #1575: eight photon-node chunks per band row and precomputed reciprocals are
# the production FP64 route (1.1-1.3x on CUDA and ROCm, <2e-14 relative).
_BAND_CHUNKS = 8
_RECIPROCAL = True
# Launch geometry bounds keep every partial-sum buffer small and fixed-order.
_MAX_NODE_SPLIT = 256
_MAX_BAND_CHUNKS = 16


def _new_stats(
    row_tile,
    min_cells,
    *,
    threads=_THREADS,
    node_split=1,
    band_chunks=_BAND_CHUNKS,
    reciprocal=_RECIPROCAL,
):
    return dict(
        row_tile=int(row_tile), min_cells=int(min_cells), threads=int(threads),
        node_split=int(node_split), band_chunks=int(band_chunks),
        reciprocal=bool(reciprocal), launches=0,
        spectrum_launches=0, band_launches=0, reduce_launches=0, scored_rows=0, refusals={},
    )  # fmt: skip


@contextmanager
def fp64_fused_observe():
    """Observe production dispatch without forcing fusion or changing thresholds."""
    stats = _new_stats(_ROW_TILE, _MIN_CELLS)
    token = _OBSERVE.set(stats)
    try:
        yield stats
    finally:
        _OBSERVE.reset(token)


def _fused_mode():
    """Normalized ``PYRITE_BREM_FP64_FUSED``; strip/lowercase/empty-is-unset as in remote forwarding."""
    return os.environ.get("PYRITE_BREM_FP64_FUSED", "").strip().lower() or "auto"


def continuum_scoring_provenance():
    """Requested continuum execution policy, for run provenance (#1574).

    Records the process controls, not per-call dispatch: fusion still applies
    only to covered FP64 CuPy BremsLib calls above the workload thresholds.
    Neither control enters case identity; see the configuration inventory.
    """
    from ._selection_zero_share import zero_share_enabled

    return {
        "brem_fp64_fused": _fused_mode(),
        "brem_zero_share": zero_share_enabled(),
    }


def _production_stats():
    mode = _fused_mode()
    if mode == "portable":
        return None
    if mode not in FUSED_MODES:
        raise ValueError("PYRITE_BREM_FP64_FUSED must be auto or portable")
    stats = _OBSERVE.get()
    return _new_stats(_ROW_TILE, _MIN_CELLS) if stats is None else stats


def _production_limits(*, hip, band):
    """Per-call (minimum rows, minimum cells) for production fusion."""
    if not band:
        return 0, _MIN_CELLS
    return (_BAND_MIN_ROWS_ROCM if hip else _BAND_MIN_ROWS_CUDA), _BAND_MIN_CELLS


def _early_dispatch_refusal(rows, grid, band, row_ids, stats, xp, *, production, workload=None):
    """Reject small calls before staging band weights or doing device reductions.

    ``workload`` is the row count before absorption pruning, so pruning
    shrinks a fused call instead of moving it to the slower portable route.
    """
    if band is not None and row_ids is None:
        return "unsupported_estimator"
    workload = rows[0].size if workload is None else workload
    if production:
        min_rows, min_cells = _production_limits(hip=xp.cuda.runtime.is_hip, band=band is not None)
        stats["min_cells"] = min_cells
        if workload < min_rows:
            return "below_min_rows"
    if workload * grid.size < stats["min_cells"]:
        return "below_min_cells"
    return None


@contextmanager
def fp64_fused_trial(
    *,
    row_tile=_ROW_TILE,
    min_cells=_MIN_CELLS,
    threads=_THREADS,
    node_split=1,
    band_chunks=_BAND_CHUNKS,
    reciprocal=_RECIPROCAL,
):
    """Scope a benchmark-only reducer; report actual launch and refusal counts.

    ``threads`` is the block size (a power of two in [32, 1024]). The spectrum
    kernel uses ``node_split`` blocks per photon node and the band kernel
    ``band_chunks`` photon-node chunks per row. Values above one write bounded
    partial sums that a second kernel adds in a fixed order, so replay on one
    route stays deterministic; only the summation order differs from 1.
    ``reciprocal`` (the production default) multiplies by precomputed
    reciprocals of the nominal interval widths and of each photon energy;
    ``False`` restores the per-cell divisions, which differ only by rounding.
    Defaults match production geometry.
    """
    if not 1 <= row_tile <= 1048576:
        raise ValueError("FP64 fused row tile must be in [1, 1048576]")
    if min_cells < 0:
        raise ValueError("FP64 fused minimum cells must be nonnegative")
    if threads not in (32, 64, 128, 256, 512, 1024):
        raise ValueError("FP64 fused threads must be a power of two in [32, 1024]")
    if not 1 <= node_split <= _MAX_NODE_SPLIT:
        raise ValueError(f"FP64 fused node split must be in [1, {_MAX_NODE_SPLIT}]")
    if not 1 <= band_chunks <= _MAX_BAND_CHUNKS:
        raise ValueError(f"FP64 fused band chunks must be in [1, {_MAX_BAND_CHUNKS}]")
    stats = _new_stats(
        row_tile, min_cells, threads=threads, node_split=node_split, band_chunks=band_chunks,
        reciprocal=reciprocal,
    )  # fmt: skip
    token = _TRIAL.set(stats)
    try:
        yield stats
    finally:
        _TRIAL.reset(token)


_SOURCE = r"""
// Both reduced-energy rows share the nominal grid, so one bracket serves
// both; only the top interval's upper edge differs between them.
__device__ int bracket(const double* __restrict__ nominal, const double reduced, const int nr) {
    int lo = 0, hi = nr - 2;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (nominal[mid + 1] <= reduced) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
__device__ double lerp_row(const double* __restrict__ values, const int lo, const double f,
                           const long long row, const long long n) {
    const double v0 = values[(long long)lo * n + row];
    const double v1 = values[(long long)(lo + 1) * n + row];
    return v0 + f * (v1 - v0);
}
__device__ double weighted_cell(
    const double* __restrict__ t, const double* __restrict__ start,
    const double* __restrict__ end, const double* __restrict__ mu,
    const double* __restrict__ lower, const double* __restrict__ upper,
    const double* __restrict__ fraction, const double* __restrict__ top_lo,
    const double* __restrict__ top_hi, const double* __restrict__ nominal,
    const long long n, const int ne, const int nl,
    const int nr, const double z, const double plasma, const long long r,
    const int e, const double k, const double* __restrict__ inv_dx,
    const double* __restrict__ node_scale) {
    const double reduced = k / fmax(t[r] * 1000., 1.e-30);
    if (k <= 0. || reduced > 1.) return 0.;
    const int lo = bracket(nominal, reduced, nr);
    const double x0 = nominal[lo];
    double fa, fb;
    if (lo == nr - 2) {
        fa = fmin(1., fmax(0., (reduced - x0) / (top_lo[r] - x0)));
        fb = fmin(1., fmax(0., (reduced - x0) / (top_hi[r] - x0)));
    } else {
#ifdef PYRITE_RECIPROCAL
        // Reciprocal of the fixed nominal interval width, computed once per tile.
        fa = fmin(1., fmax(0., (reduced - x0) * inv_dx[lo]));
#else
        fa = fmin(1., fmax(0., (reduced - x0) / (nominal[lo + 1] - x0)));
#endif
        fb = fa;
    }
    const double a = lerp_row(lower, lo, fa, r, n);
    const double b = lerp_row(upper, lo, fb, r, n);
    const double scaled = a + fraction[r] * (b - a);
#ifdef PYRITE_RECIPROCAL
    // Per-node 1e-27 z^2 / k, computed once per element.
    double ds = (4. * 3.14159265358979323846) * (scaled * node_scale[e]);
#else
    double ds = (4. * 3.14159265358979323846) *
                (scaled * 1.e-27 * z * z / fmax(k, 1.e-30));
#endif
    if (plasma > 0.) {
        const double scale = (1. + t[r] * 1000. / 510998.95) * plasma;
        const double ratio = k / hypot(k, scale);
        ds *= ratio * ratio;
    }
    double tau0 = start[r * nl] * mu[e];
    double tau1 = end[r * nl] * mu[e];
    for (int l = 1; l < nl; ++l) {
        tau0 += start[r * nl + l] * mu[(long long)l * ne + e];
        tau1 += end[r * nl + l] * mu[(long long)l * ne + e];
    }
    const double d = fabs(tau1 - tau0);
    const double ratio = d > 1.e-4 ? -expm1(-d) / d : 1. - .5*d + d*d/6.;
    const double transmission = exp(-fmin(tau0, tau1)) * ratio;
    return ds * transmission;
}
extern "C" __global__ void fp64_spectrum(
    const double* t, const double* length, const double* start, const double* end,
    const double* mu, const double* grid, const double* lower, const double* upper,
    const double* fraction, const double* top_lo, const double* top_hi,
    const double* nominal, double* out, const long long n, const int ne,
    const int nl, const int nr, const double z, const double density,
    const double plasma, double* partial, const int split,
    const double* __restrict__ inv_dx, const double* __restrict__ node_scale) {
    // blockDim.x is a power of two; dynamic shared memory holds one double per thread.
    extern __shared__ double sums[];
    const int e = blockIdx.x, part = blockIdx.y, tid = threadIdx.x;
    const double k = grid[e];
    const long long step = (long long)blockDim.x * split;
    double acc = 0.;
    for (long long r = (long long)part * blockDim.x + tid; r < n; r += step) {
        const double cell = weighted_cell(t, start, end, mu, lower, upper, fraction,
            top_lo, top_hi, nominal, n, ne, nl, nr, z, plasma, r, e, k, inv_dx, node_scale);
        acc += (density * 1.e24 * (length[r] * 1.e-8)) * cell;
    }
    sums[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    if (tid != 0) return;
    if (split == 1) out[e] += sums[0];
    else partial[(long long)part * ne + e] = sums[0];
}
extern "C" __global__ void fp64_band(
    const double* t, const double* length, const double* start, const double* end,
    const double* mu, const double* grid, const double* lower, const double* upper,
    const double* fraction, const double* top_lo, const double* top_hi,
    const double* nominal, double* out, const long long n, const int ne,
    const int nl, const int nr, const double z, const double density,
    const double plasma, double* partial, const int chunks, const double* q,
    const int* active, const int na, const int ascending,
    const double* __restrict__ inv_dx, const double* __restrict__ node_scale) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    // Compacted nonzero-weight nodes, ascending: same order as skipping q == 0.
    // On an ascending grid, k / T > 1 is monotone in k (division is correctly
    // rounded), so every node from the first such one on scores exactly 0.
    int cut = na;
    if (ascending) {
        const double tm = fmax(t[r] * 1000., 1.e-30);
        int lo = 0, hi = na;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (grid[active[mid]] / tm > 1.) hi = mid;
            else lo = mid + 1;
        }
        cut = lo;
    }
    const int c = blockIdx.y;
    const int first = (int)(((long long)cut * c) / chunks);
    const int stop = (int)(((long long)cut * (c + 1)) / chunks);
    double acc = 0.;
    for (int i = first; i < stop; ++i) {
        const int e = active[i];
        const double cell = weighted_cell(t, start, end, mu, lower, upper, fraction,
            top_lo, top_hi, nominal, n, ne, nl, nr, z, plasma, r, e, grid[e], inv_dx,
            node_scale);
        acc += cell * q[e];
    }
    // Keep the unsplit update as one expression: HIPRTC contracts it into an
    // FMA with the running accumulator, and multi-element targets depend on it.
    if (chunks == 1) out[r] += (density * 1.e24 * (length[r] * 1.e-8)) * acc;
    else partial[(long long)c * n + r] = (density * 1.e24 * (length[r] * 1.e-8)) * acc;
}
extern "C" __global__ void ordered_partials(
    const double* partial, double* out, const long long count, const int parts) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double acc = 0.;
    for (int p = 0; p < parts; ++p) acc += partial[(long long)p * count + i];
    out[i] += acc;
}
"""


@lru_cache(maxsize=8)
def _kernel(xp, name, reciprocal=False):
    # CuPy maps RawKernel's default compiler to HIPRTC on ROCm. No fast math.
    options = ("-DPYRITE_RECIPROCAL",) if reciprocal else ()
    return xp.RawKernel(_SOURCE, name, options=options)


def _route_refusal(comp, staged, covers, rows, options, xp):
    model, _, _, isotropic, n, groove = options
    if xp.__name__ != "cupy" or rows[0].dtype != np.dtype(np.float64):
        return "backend_or_precision"
    if model != "bremslib" or isotropic is not None or groove is not None:
        return "unsupported_estimator"
    if not np.isfinite(n) or n <= 0 or not rows[0].size or not comp:
        return "empty_population"
    if any(element not in staged or not covers.get(element, False) for element, _ in comp):
        return "uncovered"
    return None


def _launch_tile(xp, table, rows, photons, out, density, plasma, band, first, stats):
    """Score one row tile; ``photons`` is (grid, mu by layer, per-node scale)."""
    from .brem_bremslib import bremslib_segment_state

    energy, length, cosine, start, end = rows
    grid, mu, node_scale = photons
    nominal = xp.ascontiguousarray(table.nominal_reduced_energy, xp.float64)
    inv_dx = 1.0 / (nominal[1:] - nominal[:-1])
    state = bremslib_segment_state(table, energy, cosine, bracket_slot=first)

    def contiguous(value):
        return xp.ascontiguousarray(value, dtype=xp.float64)

    # Node-major layout makes adjacent segment lanes coalesce their gathers.
    args = (
        contiguous(energy), contiguous(length), contiguous(start), contiguous(end), mu, grid,
        contiguous(state.lower_values.T), contiguous(state.upper_values.T),
        contiguous(state.energy_fraction), contiguous(table.top_reduced_energy[state.lower_row]),
        contiguous(table.top_reduced_energy[state.lower_row + 1]),
        nominal, out, np.int64(energy.size),
        np.int32(grid.size), np.int32(start.shape[1]), np.int32(table.nominal_reduced_energy.size),
        np.float64(table.table.atomic_number), np.float64(density), np.float64(plasma),
    )  # fmt: skip
    threads, reciprocal = stats["threads"], stats["reciprocal"]
    extra = (inv_dx, node_scale)
    if band is None:
        parts, count = stats["node_split"], int(grid.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        _kernel(xp, "fp64_spectrum", reciprocal)(
            (count, parts), (threads,), (*args, partial, np.int32(parts), *extra),
            shared_mem=threads * 8,
        )  # fmt: skip
    else:
        q, active, ascending = band
        parts, count = min(stats["band_chunks"], max(1, int(active.size))), int(energy.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        blocks = (count + threads - 1) // threads
        _kernel(xp, "fp64_band", reciprocal)(
            (blocks, parts), (threads,),
            (*args, partial, np.int32(parts), q, active, np.int32(active.size),
             np.int32(ascending), *extra),
        )  # fmt: skip
    if parts > 1:
        _kernel(xp, "ordered_partials")(
            ((count + 255) // 256,), (256,), (partial, out, np.int64(count), np.int32(parts))
        )
        stats["reduce_launches"] += 1


def _score(xp, comp, staged, rows, photons, options, stats, q):
    grid, mu, layer_mu = photons
    _, plasma, _, _, n, _ = options
    grid = xp.ascontiguousarray(grid, dtype=xp.float64)
    mu_by_layer = xp.ascontiguousarray(mu[None, :] if not layer_mu else xp.stack(layer_mu))
    out = xp.zeros(grid.size if q is None else rows[0].size, dtype=xp.float64)
    band = None
    if q is not None:
        active = xp.flatnonzero(q).astype(xp.int32)
        ascending = bool(xp.all(grid[active[1:]] > grid[active[:-1]]))
        band = (q, active, ascending)
    counter = "spectrum_launches" if q is None else "band_launches"
    for element, density in comp:
        z = float(staged[element].table.atomic_number)
        node_scale = 1.0e-27 * z * z / xp.maximum(grid, 1.0e-30)
        for first in range(0, rows[0].size, stats["row_tile"]):
            stop = first + stats["row_tile"]
            tile = tuple(a[first:stop] for a in rows)
            target = out if q is None else out[first:stop]
            _launch_tile(
                xp, staged[element], tile, (grid, mu_by_layer, node_scale), target, density,
                plasma, band,
                first, stats,
            )  # fmt: skip
            stats["launches"] += 1
            stats[counter] += 1
            stats["scored_rows"] += int(tile[0].size)
    return out / (4.0 * xp.pi) / n if q is None else out


def _band_weights(xp, band, grid):
    if band is None:
        return None
    q = xp.ascontiguousarray(xp.asarray(band, dtype=xp.float64))
    if q.shape != grid.shape:
        raise ValueError("electron_band_weights must match E_grid_eV")
    return q


def _dispatch_refusal(rows, grid, q, row_ids, stats, xp, *, workload=None):
    if q is not None:
        if row_ids is None:
            return "unsupported_estimator"
        if not bool(xp.all(xp.isfinite(q) & (q >= 0) & (q < 1e100))):
            return "unsafe_band_weights"
    nodes = grid.size if q is None else int(xp.count_nonzero(q))
    workload = rows[0].size if workload is None else workload
    if workload * nodes < stats["min_cells"]:
        return "below_min_cells"
    return None


def _refuse(stats, reason):
    refusals = stats["refusals"]
    refusals[reason] = refusals.get(reason, 0) + 1


def _finite_domain(rows, photons, xp):
    energy, length, cosine, start, end = rows
    return (
        bool(xp.all(xp.isfinite(cosine)))
        and bool(xp.all(xp.isfinite(energy) & (energy > 0)))
        and all(
            bool(xp.all(xp.isfinite(a) & (a >= 0) & (a < 1e100)))
            for a in (length, start, end, *photons)
        )
    )


def try_fp64_spectrum(
    comp,
    staged,
    covers,
    *,
    rows,
    photons,
    options,
    xp,
    row_ids=None,
    band_dtype=np.float64,
    dispatch_rows=None,
):
    """Try exact-zero support, then trial or production FP64 fusion.

    ``dispatch_rows`` is the unpruned row count of this call (default: the
    supplied rows); dispatch thresholds use it, never the pruned count.
    """
    zero = zero_share_spectrum(
        comp, staged, covers, rows=rows, photons=photons, options=options, xp=xp
    )
    stats = _TRIAL.get()
    if zero is not None:
        return zero
    production = stats is None
    if production:
        stats = _production_stats()
    if stats is None:
        return None
    reason = _route_refusal(comp, staged, covers, rows, options, xp)
    grid, mu, layer_mu = photons
    if reason is not None:
        _refuse(stats, reason)
        return None
    workload = max(int(rows[0].size), int(dispatch_rows or 0))
    reason = _early_dispatch_refusal(
        rows, grid, options[2], row_ids, stats, xp, production=production, workload=workload
    )
    if reason is not None:
        _refuse(stats, reason)
        return None
    q = _band_weights(xp, options[2], grid)
    reason = _dispatch_refusal(rows, grid, q, row_ids, stats, xp, workload=workload)
    if reason is not None:
        _refuse(stats, reason)
        return None
    if not _finite_domain(rows, (grid, mu, *layer_mu), xp):
        _refuse(stats, "unsafe_domain")
        return None
    # Compiler/launch errors propagate; caller owns retries.
    values = _score(xp, comp, staged, rows, photons, options, stats, q)
    if q is None:
        return values
    from ._ordered_bincount import ordered_bincount

    # Keep one ordered sum over all rows, independent of tile boundaries.
    # Unlike the spectrum, primary values are not divided by population size.
    assert row_ids is not None
    return ordered_bincount(row_ids(), values, minlength=int(options[4])).astype(band_dtype) / (
        4.0 * np.pi
    )
