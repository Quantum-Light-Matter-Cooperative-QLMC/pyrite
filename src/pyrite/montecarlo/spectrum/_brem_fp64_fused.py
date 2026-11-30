"""Opt-in covered FP64 BremsLib spectrum reduction on CuPy GPUs.

The caller performs geometry, attenuation, coverage and fallback accounting
before dispatch. This trial changes reduction order, not the cell model.
Uncovered, band, isotropic and non-CuPy paths retain the original scorer.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import numpy as np

from ._selection_zero_share import zero_share_spectrum

_TRIAL: ContextVar[dict | None] = ContextVar("brem_fp64_fused_trial", default=None)
_ROW_TILE = 65536
_THREADS = 128


@contextmanager
def fp64_fused_trial(*, row_tile=_ROW_TILE):
    """Scope a benchmark-only reducer; report actual launch and refusal counts."""
    if not 1 <= row_tile <= 1048576:
        raise ValueError("FP64 fused row tile must be in [1, 1048576]")
    stats = {"row_tile": int(row_tile), "launches": 0, "scored_rows": 0, "refusals": {}}
    token = _TRIAL.set(stats)
    try:
        yield stats
    finally:
        _TRIAL.reset(token)


_SOURCE = r"""
#include <math.h>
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
        const double reduced = k / fmax(t[r] * 1000., 1.e-30);
        if (k <= 0. || reduced > 1.) continue;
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
        acc += (density * 1.e24 * (length[r] * 1.e-8)) * (ds * transmission);
    }
    sums[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[e] += sums[0];
}
"""


@lru_cache(maxsize=1)
def _kernel(xp):
    # CuPy maps RawKernel's default compiler to HIPRTC on ROCm. No fast math.
    return xp.RawKernel(_SOURCE, "fp64_spectrum")


def _route_refusal(comp, staged, covers, rows, options, xp):
    model, _, band, isotropic, n, groove = options
    if xp.__name__ != "cupy" or rows[0].dtype != np.dtype(np.float64):
        return "backend_or_precision"
    if model != "bremslib" or band is not None or isotropic is not None or groove is not None:
        return "unsupported_estimator"
    if not np.isfinite(n) or n <= 0 or not rows[0].size or not comp:
        return "empty_population"
    if any(element not in staged or not covers.get(element, False) for element, _ in comp):
        return "uncovered"
    return None


def _launch_tile(xp, table, rows, photons, out, density, plasma):
    from .brem_bremslib import bremslib_segment_state

    energy, length, cosine, start, end = rows
    grid, mu = photons
    state = bremslib_segment_state(table, energy, cosine)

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
    _kernel(xp)((int(grid.size),), (_THREADS,), args)


def _score(xp, comp, staged, rows, photons, options, stats):
    grid, mu, layer_mu = photons
    _, plasma, _, _, n, _ = options
    grid = xp.ascontiguousarray(grid, dtype=xp.float64)
    mu_by_layer = xp.ascontiguousarray(mu[None, :] if not layer_mu else xp.stack(layer_mu))
    out = xp.zeros(grid.size, dtype=xp.float64)
    for element, density in comp:
        for first in range(0, rows[0].size, stats["row_tile"]):
            tile = tuple(a[first : first + stats["row_tile"]] for a in rows)
            _launch_tile(xp, staged[element], tile, (grid, mu_by_layer), out, density, plasma)
            stats["launches"] += 1
            stats["scored_rows"] += int(tile[0].size)
    return out / (4.0 * xp.pi) / n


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


def try_fp64_spectrum(comp, staged, covers, *, rows, photons, options, xp):
    """Try the exact-zero shortcut, then the separately opt-in FP64 reduction."""
    zero = zero_share_spectrum(
        comp, staged, covers, rows=rows, photons=photons, options=options, xp=xp
    )
    stats = _TRIAL.get()
    if zero is not None or stats is None:
        return zero
    reason = _route_refusal(comp, staged, covers, rows, options, xp)
    if reason is not None:
        refusals = stats["refusals"]
        refusals[reason] = refusals.get(reason, 0) + 1
        return None
    # Reject malformed inputs rather than changing NaN handling through C fmin/fmax.
    grid, mu, layer_mu = photons
    if not _finite_domain(rows, (grid, mu, *layer_mu), xp):
        refusals = stats["refusals"]
        refusals["unsafe_domain"] = refusals.get("unsafe_domain", 0) + 1
        return None
    # Deliberately propagate compiler/launch errors: do not silently benchmark
    # the old path or resume after partial accumulation. Caller owns retries.
    return _score(xp, comp, staged, rows, photons, options, stats)
