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
_MIN_CELLS = 1_000_000
#: ``PYRITE_BREM_FP64_FUSED`` values; ``auto`` (the default) dispatches eligible calls.
FUSED_MODES = ("auto", "portable")


def _new_stats(row_tile, min_cells):
    return dict(
        row_tile=int(row_tile), min_cells=int(min_cells), launches=0,
        spectrum_launches=0, band_launches=0, scored_rows=0, refusals={},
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
    """Provisional thresholds calibrated per invocation, not per population."""
    if not band:
        return 0, _MIN_CELLS
    return (1024, _MIN_CELLS) if hip else (4096, 5_000_000)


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
def fp64_fused_trial(*, row_tile=_ROW_TILE, min_cells=_MIN_CELLS):
    """Scope a benchmark-only reducer; report actual launch and refusal counts."""
    if not 1 <= row_tile <= 1048576:
        raise ValueError("FP64 fused row tile must be in [1, 1048576]")
    if min_cells < 0:
        raise ValueError("FP64 fused minimum cells must be nonnegative")
    stats = _new_stats(row_tile, min_cells)
    token = _TRIAL.set(stats)
    try:
        yield stats
    finally:
        _TRIAL.reset(token)


_SOURCE = r"""
__device__ double blend(const double* values, const double* nominal,
                        const double top, const double reduced,
                        const long long row, const long long n, const int nr) {
    int lo = 0, hi = nr - 2;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (nominal[mid + 1] <= reduced) lo = mid + 1;
        else hi = mid;
    }
    const double x0 = nominal[lo];
    const double x1 = lo == nr - 2 ? top : nominal[lo + 1];
    const double f = fmin(1., fmax(0., (reduced - x0) / (x1 - x0)));
    const double v0 = values[(long long)lo * n + row];
    const double v1 = values[(long long)(lo + 1) * n + row];
    return v0 + f * (v1 - v0);
}
__device__ double weighted_cell(
    const double* t, const double* start, const double* end,
    const double* mu, const double* lower, const double* upper,
    const double* fraction, const double* top_lo, const double* top_hi,
    const double* nominal, const long long n, const int ne, const int nl,
    const int nr, const double z, const double plasma, const long long r,
    const int e, const double k) {
    const double reduced = k / fmax(t[r] * 1000., 1.e-30);
    if (k <= 0. || reduced > 1.) return 0.;
    const double a = blend(lower, nominal, top_lo[r], reduced, r, n, nr);
    const double b = blend(upper, nominal, top_hi[r], reduced, r, n, nr);
    const double scaled = a + fraction[r] * (b - a);
    double ds = (4. * 3.14159265358979323846) *
                (scaled * 1.e-27 * z * z / fmax(k, 1.e-30));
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
    const double plasma) {
    __shared__ double sums[128];
    const int e = blockIdx.x, tid = threadIdx.x;
    const double k = grid[e];
    double acc = 0.;
    for (long long r = tid; r < n; r += blockDim.x) {
        const double cell = weighted_cell(t, start, end, mu, lower, upper, fraction,
            top_lo, top_hi, nominal, n, ne, nl, nr, z, plasma, r, e, k);
        acc += (density * 1.e24 * (length[r] * 1.e-8)) * cell;
    }
    sums[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[e] += sums[0];
}
extern "C" __global__ void fp64_band(
    const double* t, const double* length, const double* start, const double* end,
    const double* mu, const double* grid, const double* lower, const double* upper,
    const double* fraction, const double* top_lo, const double* top_hi,
    const double* nominal, double* out, const long long n, const int ne,
    const int nl, const int nr, const double z, const double density,
    const double plasma, const double* q) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    double acc = 0.;
    for (int e = 0; e < ne; ++e) {
        if (q[e] == 0.) continue;
        const double cell = weighted_cell(t, start, end, mu, lower, upper, fraction,
            top_lo, top_hi, nominal, n, ne, nl, nr, z, plasma, r, e, grid[e]);
        acc += cell * q[e];
    }
    out[r] += (density * 1.e24 * (length[r] * 1.e-8)) * acc;
}
"""


@lru_cache(maxsize=2)
def _kernel(xp, name):
    # CuPy maps RawKernel's default compiler to HIPRTC on ROCm. No fast math.
    return xp.RawKernel(_SOURCE, name)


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


def _launch_tile(xp, table, rows, photons, out, density, plasma, q, first):
    from .brem_bremslib import bremslib_segment_state

    energy, length, cosine, start, end = rows
    grid, mu = photons
    state = bremslib_segment_state(table, energy, cosine, bracket_slot=first)

    def contiguous(value):
        return xp.ascontiguousarray(value, dtype=xp.float64)

    # Node-major layout makes adjacent segment lanes coalesce their gathers.
    args = (
        contiguous(energy), contiguous(length), contiguous(start), contiguous(end), mu, grid,
        contiguous(state.lower_values.T), contiguous(state.upper_values.T),
        contiguous(state.energy_fraction), contiguous(table.top_reduced_energy[state.lower_row]),
        contiguous(table.top_reduced_energy[state.lower_row + 1]),
        contiguous(table.nominal_reduced_energy), out, np.int64(energy.size),
        np.int32(grid.size), np.int32(start.shape[1]), np.int32(table.nominal_reduced_energy.size),
        np.float64(table.table.atomic_number), np.float64(density), np.float64(plasma),
    )  # fmt: skip
    if q is None:
        _kernel(xp, "fp64_spectrum")((int(grid.size),), (_THREADS,), args)
    else:
        blocks = (int(energy.size) + _THREADS - 1) // _THREADS
        _kernel(xp, "fp64_band")((blocks,), (_THREADS,), (*args, q))


def _score(xp, comp, staged, rows, photons, options, stats, q):
    grid, mu, layer_mu = photons
    _, plasma, _, _, n, _ = options
    grid = xp.ascontiguousarray(grid, dtype=xp.float64)
    mu_by_layer = xp.ascontiguousarray(mu[None, :] if not layer_mu else xp.stack(layer_mu))
    out = xp.zeros(grid.size if q is None else rows[0].size, dtype=xp.float64)
    counter = "spectrum_launches" if q is None else "band_launches"
    for element, density in comp:
        for first in range(0, rows[0].size, stats["row_tile"]):
            stop = first + stats["row_tile"]
            tile = tuple(a[first:stop] for a in rows)
            target = out if q is None else out[first:stop]
            _launch_tile(
                xp, staged[element], tile, (grid, mu_by_layer), target, density, plasma, q, first
            )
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
