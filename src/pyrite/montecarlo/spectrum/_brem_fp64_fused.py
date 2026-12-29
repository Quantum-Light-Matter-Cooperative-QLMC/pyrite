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

from ..._backend import BACKEND
from ..._gpu_phases import phase
from . import _brem_fast_grid, _fast_scoring
from ._brem_rocm_aot import ARTIFACT_ENV, SINGLE_LAYER_FLAG, precompiled_kernel
from ._selection_share_batch import ShareBatchRefused, active_share_batch
from ._selection_zero_share import zero_share_spectrum

_TRIAL: ContextVar[dict | None] = ContextVar("brem_fp64_fused_trial", default=None)
_OBSERVE: ContextVar[dict | None] = ContextVar("brem_fp64_fused_observe", default=None)
_PREFIX: ContextVar[tuple[int, list[bool]] | None] = ContextVar("brem_fp64_prefix", default=None)
_ROW_TILE = 65536
#: Production compound mode (#1891); per-element scoring stays the trial default.
_PRODUCTION_COMPOUND = "shared_each"
#: Production ``auto`` P0 coefficient layout (#1890); trials default to none.
_PRODUCTION_COEFFICIENTS = "slope"
_THREADS = 128
# #1575 crossover (v3 kernel, CUDA 16752 / ROCm 16753): fused spectrum calls
# match or beat portable at every measured size, so the floor only skips
# sub-millisecond calls; band calls lose below ~1000 rows on CUDA and ~250 on
# ROCm, where staging and the ordered reduction dominate.
_MIN_CELLS = 250_000
_BAND_MIN_CELLS = 1_000_000
#: ``PYRITE_BREM_FP64_FUSED`` values. ``auto`` (the default) dispatches eligible calls
#: and contracts admitted shallow escape depths in FP32 (depth limit 32,
#: capped by layer count; #1634). ``fp64`` keeps the all-FP64 fused route.
FUSED_MODES = ("auto", "fp64", "portable")
_AUTO_DEPTH_LIMIT = 32.0
_BAND_MIN_ROWS_CUDA = 1024
_BAND_MIN_ROWS_ROCM = 256
# #1575: eight photon-node chunks per band row and precomputed reciprocals are
# the production FP64 route (1.1-1.3x on CUDA and ROCm, <2e-14 relative).
_BAND_CHUNKS = 8
_RECIPROCAL = True
# Launch geometry bounds keep every partial-sum buffer small and fixed-order.
_MAX_NODE_SPLIT = 256
_MAX_BAND_CHUNKS = 16
_SHARE_VALUE_BYTES = 36 * 1024**2
#: One kernel variant per supported escape geometry (#1892).
ESCAPE_FLAGS = {"general": (), "single": (SINGLE_LAYER_FLAG,)}


def _new_stats(
    row_tile,
    min_cells,
    *,
    threads=_THREADS,
    node_split=1,
    band_chunks=_BAND_CHUNKS,
    reciprocal=_RECIPROCAL,
    mixed_cells=False,
    mixed_attenuation=False,
    p0_attenuation=False,
    p0_inv_t=False,
    p0_control=False,
    p0_depth_limit=16.0,
    p0_restrict=False,
    compound=None,
    p0_coefficients="",
    escape_specialization=False,
):
    return dict(
        row_tile=int(row_tile), min_cells=int(min_cells), threads=int(threads),
        node_split=int(node_split), band_chunks=int(band_chunks),
        reciprocal=bool(reciprocal), launches=0,
        mixed_cells=bool(mixed_cells), mixed_attenuation=bool(mixed_attenuation),
        p0_attenuation=bool(p0_attenuation), p0_inv_t=bool(p0_inv_t),
        p0_control=bool(p0_control), p0_launches=0,
        p0_attenuation_launches=0, p0_attenuation_nodes=0, p0_attenuation_total_nodes=0,
        p0_attenuation_refused_tiles=0, p0_inv_t_launches=0, p0_baseline_tiles=0,
        p0_pair_baseline_calls=0,
        p0_depth_limit=float(p0_depth_limit), p0_restrict=bool(p0_restrict),
        p0_kernel_variants={}, compound=compound, compound_launches=0, compound_elements=0,
        compound_kernel_variants={}, compound_refusals={},
        p0_coefficients=str(p0_coefficients),
        escape_specialization=bool(escape_specialization),
        escape_geometry={"general": 0, "single": 0},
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
        _resolve_device_counts(stats)


def _resolve_device_counts(stats):
    # P0 depth admission counts on the device (#1634); resolve them once.
    stats["p0_attenuation_nodes"] = int(stats["p0_attenuation_nodes"])


@contextmanager
def observe_band_prefix(histories):
    """Check that a longer launch cannot change the prefix's tile arithmetic.

    A check starts false for every attempted call. Only the production
    band scorer can approve it, after coverage, dispatch and row selection.
    """
    checks = []
    token = _PREFIX.set((histories, checks))
    try:
        yield checks
    finally:
        _PREFIX.reset(token)


def _complete_tiles(ids, histories, xp):
    # Shallow-depth admission depends on every row in a tile. No electron
    # used in the stopping decision may have a piece in the partial tile.
    complete = ids.size // _ROW_TILE * _ROW_TILE
    return complete > 0 and bool(xp.all(ids[complete:] >= histories))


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
    """Production dispatch state; ``auto`` admits FP32 shallow escape (#1634).

    Both ``auto`` and ``fp64`` score 2-4 element compositions with one shared
    escape/dielectric factor per cell, multiplied into each element before the
    element sum (``shared_each``, #1891). ``fp64_fused_trial()`` keeps the
    per-element route as the reference. ``auto`` also scores per-element P0
    tiles from prepared incident-blended intercept/slope coefficients
    (``slope``, #1890); ``fp64`` keeps the unprepared all-FP64 kernel.

    Validation: fp32-escape-depth-admission
    """
    mode = _fused_mode()
    if mode == "portable":
        return None
    if mode not in FUSED_MODES:
        raise ValueError("PYRITE_BREM_FP64_FUSED must be one of " + ", ".join(FUSED_MODES))
    stats = _OBSERVE.get()
    stats = _new_stats(_ROW_TILE, _MIN_CELLS) if stats is None else stats
    # Set on every call: one observer dict may outlive a mode change.
    auto = mode == "auto"
    stats.update(
        p0_attenuation=auto,
        p0_depth_limit=_AUTO_DEPTH_LIMIT if auto else 16.0,
        p0_coefficients=_PRODUCTION_COEFFICIENTS if auto else "",
        compound=_PRODUCTION_COMPOUND,
        escape_specialization=True,
    )
    return stats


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


def _check_launch_geometry(row_tile, min_cells, threads, node_split, band_chunks):
    """Reject trial launch geometry outside the bounded partial-sum layout."""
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


@contextmanager
def fp64_fused_trial(
    *,
    row_tile=_ROW_TILE,
    min_cells=_MIN_CELLS,
    threads=_THREADS,
    node_split=1,
    band_chunks=_BAND_CHUNKS,
    reciprocal=_RECIPROCAL,
    mixed_cells=False,
    mixed_attenuation=False,
    p0_attenuation=False,
    p0_inv_t=False,
    p0_control=False,
    p0_depth_limit=16.0,
    p0_restrict=False,
    compound=None,
    p0_coefficients="",
    escape_specialization=False,
):
    """Scope a benchmark-only reducer; report actual launch and refusal counts.

    ``threads`` is the block size (a power of two in [32, 1024]). The spectrum
    kernel uses ``node_split`` blocks per photon node and the band kernel
    ``band_chunks`` photon-node chunks per row. Values above one write bounded
    partial sums that a second kernel adds in a fixed order, so replay on one
    route stays deterministic; only the summation order differs from 1.
    ``reciprocal`` (the production default) multiplies by precomputed
    reciprocals of the nominal interval widths, of each photon energy and
    (#1633) of each row's incident energy; ``False`` restores those per-cell
    divisions, which differ only by rounding. Every route cuts off at the exact
    comparison ``k > T`` and folds the dielectric ratio into the escape factor's
    single division.
    ``mixed_cells`` uses guarded FP32 DDCS interpolation and dielectric ratios;
    ``mixed_attenuation`` uses guarded FP32 transmission evaluation after FP64
    optical-depth contraction. Both retain FP64 support decisions, units and
    accumulators. Neither changes production defaults or claims qualification.
    P0 CUDA trials: ``p0_attenuation`` qualifies shallow nodes for FP32
    contraction (the FP32 DDCS ``p0_cells`` trials were dropped in #1635);
    ``p0_inv_t`` (#1625) is now part of the reciprocal route.
    ``p0_control`` runs the new scalar kernel with no precision changes.
    ``p0_depth_limit`` sweeps shallow-node bounds (default 16, maximum 32); the
    admitted depth is also capped per layer count by ``_brem_cuda_p0.depth_cap``.
    ``p0_restrict`` tests read-only alias annotations independently of precision.
    ``compound`` (#1891, one of ``_brem_compound_shared.COMPOUND_MODES``) scores
    2-4 element compositions with one shared escape/dielectric factor per cell;
    it follows ``p0_attenuation`` for the escape precision.
    ``p0_coefficients`` (#1890) prepares incident-blended reduced-energy
    coefficients once per row: ``"node"`` scores ordinary intervals with one
    lerp, ``"slope"`` with one intercept-slope product; the final interval
    keeps the original evaluator. Rounding-level difference only.
    Defaults match production geometry and score like ``fp64`` mode: the
    ``auto`` default also enables ``p0_attenuation`` at depth 32.
    ``escape_specialization`` enables the production single-layer path staging
    (#1892). Trials default to the general kernel for paired comparisons.
    Shell-pair scoring stays on baseline.
    """
    if not 0 < p0_depth_limit <= 32:
        raise ValueError("P0 depth limit must be in (0, 32]")
    if p0_restrict and not (p0_control or p0_attenuation or p0_inv_t):
        raise ValueError("P0 restrict requires an enabled P0 trial")
    from ._brem_cuda_p0 import check_coefficients

    check_coefficients(p0_coefficients, p0_control or p0_attenuation or p0_inv_t)
    if (p0_attenuation or p0_inv_t or p0_control) and (mixed_cells or mixed_attenuation):
        raise ValueError("P0 and first-round mixed trials cannot be combined")
    if compound is not None:
        from ._brem_compound_shared import COMPOUND_MODES

        if compound not in COMPOUND_MODES or mixed_cells or mixed_attenuation:
            raise ValueError("compound trial must be one of " + ", ".join(COMPOUND_MODES))
    _check_launch_geometry(row_tile, min_cells, threads, node_split, band_chunks)
    stats = _new_stats(
        row_tile, min_cells, threads=threads, node_split=node_split, band_chunks=band_chunks,
        reciprocal=reciprocal, mixed_cells=mixed_cells, mixed_attenuation=mixed_attenuation,
        p0_attenuation=p0_attenuation, p0_inv_t=p0_inv_t,
        p0_control=p0_control, p0_depth_limit=p0_depth_limit, p0_restrict=p0_restrict,
        escape_specialization=escape_specialization,
        compound=compound,
        p0_coefficients=p0_coefficients,
    )  # fmt: skip
    token = _TRIAL.set(stats)
    try:
        yield stats
    finally:
        _TRIAL.reset(token)
        _resolve_device_counts(stats)


_SOURCE = r"""
// Both reduced-energy rows share the nominal grid, so one bracket serves
// both; only the top interval's upper edge differs between them.
__device__ int bracket(const double* __restrict__ nominal, const double reduced, const int nr) {
    int lo = 0, hi = nr - 2;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (nominal[mid + 1] <= reduced) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
// Band rows visit ascending nodes, so the reduced energy is nondecreasing and
// the interval can be walked forward from the previous node's (#1633). The
// result equals bracket(): the count of interior nodes <= reduced.
__device__ __forceinline__ int bracket_from(
    const double* __restrict__ nominal, const double reduced, const int nr, int lo) {
    if (lo < 0) return bracket(nominal, reduced, nr);
    while (lo < nr - 2 && nominal[lo + 1] <= reduced) ++lo;
    return lo;
}
#ifdef PYRITE_MIXED_CELLS
// Interpolate the scaled millibarn DDCS, never the cm^2 cell. Positive,
// normal endpoints and interior weights make the convex blend well conditioned.
// Round both weights independently: 1-f in float can erase the smaller weight.
// Keep the original operation order for zero, extreme, or endpoint cells.
__device__ __forceinline__ double mixed_blend(double a, double b, double f) {
    const float af = (float)a, bf = (float)b, ff = (float)f;
    if (af >= 1.e-25f && af <= 1.e25f && bf >= 1.e-25f && bf <= 1.e25f &&
        ff >= 1.e-6f && ff <= 0.999999f) {
        const float gf = (float)(1. - f);
        return (double)(af * gf + bf * ff);
    }
    return a + f * (b - a);
}
__device__ __forceinline__ double mixed_dielectric_ratio(double k, double scale) {
    const float kf = (float)k, sf = (float)scale;
    // These bounds keep the norm and ratio normal even at opposite extremes.
    // The ratio is squared in FP64 by the caller.
    if (kf >= 1.e-15f && kf <= 1.e15f && sf >= 1.e-15f && sf <= 1.e15f)
        return (double)(kf / hypotf(kf, sf));
    return k / hypot(k, scale);
}
#endif
__device__ double lerp_row(const double* __restrict__ values, const int lo, const double f,
                           const long long row, const long long n) {
    const double v0 = values[(long long)lo * n + row];
    const double v1 = values[(long long)(lo + 1) * n + row];
#ifdef PYRITE_MIXED_CELLS
    return mixed_blend(v0, v1, f);
#else
    return v0 + f * (v1 - v0);
#endif
}
__device__ double node_fraction(
    const double* nominal, const double reduced, const double top,
    const int lo, const int nr, const double* __restrict__ inv_dx) {
    const double x0 = nominal[lo];
    if (lo == nr - 2) return fmin(1., fmax(0., (reduced - x0) / (top - x0)));
#ifdef PYRITE_RECIPROCAL
    return fmin(1., fmax(0., (reduced - x0) * inv_dx[lo]));
#else
    return fmin(1., fmax(0., (reduced - x0) / (nominal[lo + 1] - x0)));
#endif
}
#ifdef PYRITE_MIXED_ATTENUATION
// Optical-depth subtraction is still FP64. For 0 <= lo <= 64, d <= 1e6,
// exp(-lo) * (1-exp(-d))/d stays in the normal FP32 range (>= ~1.6e-34).
// The rounding of lo contributes at most ~2e-6 relative transmission error.
// Very deep paths and nonfinite optical depths retain the FP64 implementation.
__device__ __forceinline__ double mixed_transmission(double lo, double d) {
    if (lo >= 0. && lo <= 64. && d >= 0. && d <= 1.e6) {
        const float x = (float)d;
        const float ratio = x <= 0.01f ? 1.f - 0.5f*x + x*x/6.f
                                      : -expm1f(-x) / x;
        return (double)(expf(-(float)lo) * ratio);
    }
    const double ratio = d > 1.e-4 ? -expm1(-d) / d : 1. - .5*d + d*d/6.;
    return exp(-lo) * ratio;
}
#endif
// Escape factor as a quotient num / den so the caller can fold the dielectric
// ratio into the same division (#1633): one FP64 division per cell.
// PYRITE_ESCAPE_SINGLE takes one layer staged per row as start = min(L0, L1)
// and end = |L1 - L0|; min commutes with the monotone rounded product, so
// exp(-lo) is unchanged and only d = mu |L1 - L0| rounds differently.
struct Quotient { double num, den; };
__device__ Quotient escape_transmission(
    const double* start, const double* end, const double* mu,
    const int nl, const int ne, const long long r, const int e) {
#ifdef PYRITE_ESCAPE_SINGLE
    const double lo = start[r] * mu[e];
    const double d = end[r] * mu[e];
#else
    double tau0 = start[r * nl] * mu[e];
    double tau1 = end[r * nl] * mu[e];
    for (int l = 1; l < nl; ++l) {
        tau0 += start[r * nl + l] * mu[(long long)l * ne + e];
        tau1 += end[r * nl + l] * mu[(long long)l * ne + e];
    }
    const double lo = fmin(tau0, tau1);
    const double d = fabs(tau1 - tau0);
#endif
#ifdef PYRITE_MIXED_ATTENUATION
    return {mixed_transmission(lo, d), 1.};
#else
    // exp(-lo) (1 - exp(-d)) / d, with the d -> 0 series below 1e-4.
    const double attenuated = exp(-lo);
    if (d > 1.e-4) return {attenuated * -expm1(-d), d};
    return {attenuated * (1. - .5*d + d*d/6.), 1.};
#endif
}
// Row invariants (#1633): reduced-energy cutoff tm = max(T[eV], 1e-30), its
// reciprocal, squared dielectric scale s = (1 + T/m_e c^2) * plasma, and the
// track factor n_atoms * length[cm]. Band kernels compute them once per
// thread; spectrum and share-pair kernels read per-tile arrays.
#define PYRITE_INV_MEC2_KEV (1. / 510.99895)
struct Row { double tm, inv_tm, s2; };
__device__ __forceinline__ Row row_values(const double t, const double plasma) {
    const double tm = fmax(t * 1000., 1.e-30);
    const double scale = (1. + t * PYRITE_INV_MEC2_KEV) * plasma;
    return {tm, 1. / tm, scale * scale};
}
__device__ __forceinline__ double track_factor(const double length, const double density) {
    return density * 1.e24 * (length * 1.e-8);
}
extern "C" __global__ void row_invariants(
    const double* __restrict__ t, const double* __restrict__ length, const long long n,
    const double plasma, const double density, double* __restrict__ tm,
    double* __restrict__ inv_tm, double* __restrict__ s2, double* __restrict__ track) {
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const Row row = row_values(t[r], plasma);
    tm[r] = row.tm;
    inv_tm[r] = row.inv_tm;
    s2[r] = row.s2;
    track[r] = track_factor(length[r], density);
}
__device__ __forceinline__ Row load_row(
    const double* tm, const double* inv_tm, const double* s2, const long long r) {
    return {tm[r], inv_tm[r], s2[r]};
}
// Reduced energy k/T in [0, 1], or -1 above the tip. The exact comparison
// k > tm is the cutoff in every build, so band node cuts and cells agree.
__device__ __forceinline__ double reduced_energy(const double k, const Row row) {
    if (k <= 0. || k > row.tm) return -1.;
#ifdef PYRITE_RECIPROCAL
    return fmin(1., k * row.inv_tm);
#else
    return fmin(1., k / row.tm);
#endif
}
// Dielectric suppression (k^2 / (k^2 + s^2)) times escape, one division.
__device__ __forceinline__ double dielectric_escape(
    const double k, const Row row, const double plasma, const Quotient escape) {
    double num = escape.num, den = escape.den;
    if (plasma > 0.) {
#ifdef PYRITE_MIXED_CELLS
        const double ratio = mixed_dielectric_ratio(k, sqrt(row.s2));
        num *= ratio * ratio;
#else
        const double k2 = k * k;
        num *= k2;
        den *= k2 + row.s2;
#endif
    }
    return den == 1. ? num : num / den;
}
__device__ double weighted_cell(
    const Row row, const double* __restrict__ start,
    const double* __restrict__ end, const double* __restrict__ mu,
    const double* __restrict__ lower, const double* __restrict__ upper,
    const double* __restrict__ fraction, const double* __restrict__ top_lo,
    const double* __restrict__ top_hi, const double* __restrict__ nominal,
    const long long n, const int ne, const int nl,
    const int nr, const double z, const double plasma, const long long r,
    const int e, const double k, const double* __restrict__ inv_dx,
    const double* __restrict__ node_scale, int& hint) {
    const double reduced = reduced_energy(k, row);
    if (reduced < 0.) return 0.;
    const int lo = bracket_from(nominal, reduced, nr, hint);
    hint = lo;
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
#ifdef PYRITE_MIXED_CELLS
    const double scaled = mixed_blend(a, b, fraction[r]);
#else
    const double scaled = a + fraction[r] * (b - a);
#endif
#ifdef PYRITE_RECIPROCAL
    // Per-node 4 pi 1e-27 z^2 / k, computed once per element.
    const double ds = scaled * node_scale[e];
#else
    const double ds = (4. * 3.14159265358979323846) *
                      (scaled * 1.e-27 * z * z / fmax(k, 1.e-30));
#endif
    return ds * dielectric_escape(
        k, row, plasma, escape_transmission(start, end, mu, nl, ne, r, e));
}
extern "C" __global__ void fp64_spectrum(
    const double* t, const double* length, const double* start, const double* end,
    const double* mu, const double* grid, const double* lower, const double* upper,
    const double* fraction, const double* top_lo, const double* top_hi,
    const double* nominal, double* out, const long long n, const int ne,
    const int nl, const int nr, const double z, const double density,
    const double plasma, double* partial, const int split,
    const double* __restrict__ inv_dx, const double* __restrict__ node_scale,
    const double* __restrict__ tms, const double* __restrict__ inv_tms,
    const double* __restrict__ s2s, const double* __restrict__ track) {
    // blockDim.x is a power of two; dynamic shared memory holds one double per thread.
    // ``t``, ``length`` and ``density`` enter through the row-invariant arrays.
    extern __shared__ double sums[];
    const int e = blockIdx.x, part = blockIdx.y, tid = threadIdx.x;
    const double k = grid[e];
    const long long step = (long long)blockDim.x * split;
    double acc = 0.;
    for (long long r = (long long)part * blockDim.x + tid; r < n; r += step) {
        int hint = -1;  // rows vary here: always a fresh binary search
        const double cell = weighted_cell(load_row(tms, inv_tms, s2s, r), start, end, mu,
            lower, upper, fraction, top_lo, top_hi, nominal, n, ne, nl, nr, z, plasma, r, e,
            k, inv_dx, node_scale, hint);
        acc += track[r] * cell;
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
    // On an ascending grid the cutoff k > tm is monotone in k, so every node
    // from the first such one on scores exactly 0.
    const Row row = row_values(t[r], plasma);
    int cut = na;
    if (ascending) {
        int lo = 0, hi = na;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (grid[active[mid]] > row.tm) hi = mid;
            else lo = mid + 1;
        }
        cut = lo;
    }
    const int c = blockIdx.y;
    const int first = (int)(((long long)cut * c) / chunks);
    const int stop = (int)(((long long)cut * (c + 1)) / chunks);
    double acc = 0.;
    int hint = -1;
    for (int i = first; i < stop; ++i) {
        const int e = active[i];
        if (!ascending) hint = -1;
        const double cell = weighted_cell(row, start, end, mu, lower, upper, fraction,
            top_lo, top_hi, nominal, n, ne, nl, nr, z, plasma, r, e, grid[e], inv_dx,
            node_scale, hint);
        acc += cell * q[e];
    }
    // Keep the unsplit update as one expression: HIPRTC contracts it into an
    // FMA with the running accumulator, and multi-element targets depend on it.
    if (chunks == 1) out[r] += track_factor(length[r], density) * acc;
    else partial[(long long)c * n + r] = track_factor(length[r], density) * acc;
}
extern "C" __global__ void ordered_partials(
    const double* partial, double* out, const long long count, const int parts) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double acc = 0.;
    for (int p = 0; p < parts; ++p) acc += partial[(long long)p * count + i];
    out[i] += acc;
}
// The two shells share the same incident and angular grids. Write node-major
// buffers directly, avoiding separate advanced-index gathers and transposes.
extern "C" __global__ void gather_share_pair(
    const double* first, const double* second, const long long* row,
    const long long* angle, const double* weight, double* values,
    const long long n, const int angles, const int nr) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * nr) return;
    const long long r = i % n;
    const long long lower = (row[r] * angles + angle[r]) * nr + i / n;
    const long long upper = lower + (long long)angles * nr;
    const double f = weight[r];
    const long long stride = n * nr;
    values[i] = first[lower] + f * (first[lower + nr] - first[lower]);
    values[i + stride] = first[upper] + f * (first[upper + nr] - first[upper]);
    values[i + 2 * stride] = second[lower] + f * (second[lower + nr] - second[lower]);
    values[i + 3 * stride] = second[upper] + f * (second[upper + nr] - second[upper]);
}
__device__ double interpolate_pair_member(
    const double* values, const long long i, const long long n,
    const long long stride, const double f0, const double f1, const double fT) {
    const double left0 = values[i], left1 = values[i + stride];
#ifdef PYRITE_MIXED_CELLS
    const double a = mixed_blend(left0, values[i + n], f0);
    const double b = mixed_blend(left1, values[i + stride + n], f1);
    return mixed_blend(a, b, fT);
#else
    const double a = left0 + f0 * (values[i + n] - left0);
    const double b = left1 + f1 * (values[i + stride + n] - left1);
    return a + fT * (b - a);
#endif
}
extern "C" __global__ void fp64_share_pair(
    const double* t, const double* length, const double* start, const double* end,
    const double* mu, const double* grid, const double* values, const double* fraction,
    const double* top_lo, const double* top_hi, const double* nominal, double* out,
    const long long n, const int ne, const int nl, const int nr,
    const double z, const double density, const double plasma,
    const double* __restrict__ inv_dx, const double* __restrict__ node_scale,
    const double* __restrict__ tms, const double* __restrict__ inv_tms,
    const double* __restrict__ s2s, const double* __restrict__ track) {
    __shared__ double first[128], second[128];
    const int e = blockIdx.x, tid = threadIdx.x;
    const double k = grid[e];
    double acc0 = 0., acc1 = 0.;
    const long long stride = n * nr;
    for (long long r = tid; r < n; r += blockDim.x) {
        const Row row = load_row(tms, inv_tms, s2s, r);
        const double reduced = reduced_energy(k, row);
        if (reduced < 0.) continue;
        const int lo = bracket(nominal, reduced, nr);
        const double f0 = node_fraction(nominal, reduced, top_lo[r], lo, nr, inv_dx);
        const double f1 = node_fraction(nominal, reduced, top_hi[r], lo, nr, inv_dx);
        const long long i = (long long)lo * n + r;
        double a = interpolate_pair_member(values, i, n, stride, f0, f1, fraction[r]);
        double b = interpolate_pair_member(
            values + 2 * stride, i, n, stride, f0, f1, fraction[r]);
#ifdef PYRITE_RECIPROCAL
        // Same per-node 4 pi 1e-27 z^2 / k as the scalar reciprocal route.
        a *= node_scale[e];
        b *= node_scale[e];
#else
        a = (4. * 3.14159265358979323846) * (a * 1.e-27 * z * z / fmax(k, 1.e-30));
        b = (4. * 3.14159265358979323846) * (b * 1.e-27 * z * z / fmax(k, 1.e-30));
#endif
        const double factor = dielectric_escape(
            k, row, plasma, escape_transmission(start, end, mu, nl, ne, r, e));
        acc0 += track[r] * (a * factor);
        acc1 += track[r] * (b * factor);
    }
    first[tid] = acc0;
    second[tid] = acc1;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            first[tid] += first[tid + stride];
            second[tid] += second[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[2LL * e] += first[0];
        out[2LL * e + 1] += second[0];
    }
}

"""


def _kernel(
    xp, name, reciprocal=False, mixed_cells=False, mixed_attenuation=False, escape="general"
):
    # CuPy maps RawKernel's default compiler to HIPRTC on ROCm. No fast math.
    options = (
        tuple(
            flag
            for enabled, flag in (
                (reciprocal, "-DPYRITE_RECIPROCAL"),
                (mixed_cells, "-DPYRITE_MIXED_CELLS"),
                (mixed_attenuation, "-DPYRITE_MIXED_ATTENUATION"),
            )
            if enabled
        )
        + ESCAPE_FLAGS[escape]
    )
    if directory := os.environ.get(ARTIFACT_ENV):
        kernel = precompiled_kernel(xp, directory, _SOURCE, name, options)
        if kernel is not None:
            return kernel
    return _jit_kernel(xp, name, options)


@lru_cache(maxsize=32)
def _jit_kernel(xp, name, options):
    return xp.RawKernel(_SOURCE, name, options=options)


def row_invariants(xp, energy, length, plasma, density):
    """Per-row cutoff, its reciprocal, squared dielectric scale and track factor (#1633).

    Spectrum-style kernels iterate rows inside each photon node; reading these
    replaces per-(row, node) divisions and products with one evaluation per row.
    """
    n = int(energy.size)
    out = tuple(xp.empty(n, dtype=xp.float64) for _ in range(4))
    _kernel(xp, "row_invariants")(
        ((n + 255) // 256,), (256,),
        (xp.ascontiguousarray(energy, dtype=xp.float64),
         xp.ascontiguousarray(length, dtype=xp.float64), np.int64(n), np.float64(plasma),
         np.float64(density), *out),
    )  # fmt: skip
    return out


def _scoring_kernel(xp, name, stats, escape="general"):
    return _kernel(
        xp, name, stats["reciprocal"], stats["mixed_cells"], stats["mixed_attenuation"], escape
    )


def single_layer_paths(xp, start, end):
    """Stage one layer's escape paths as (min(L0, L1), |L1 - L0|) per row (#1892)."""
    return (
        xp.ascontiguousarray(xp.minimum(start, end), dtype=xp.float64),
        xp.ascontiguousarray(xp.abs(end - start), dtype=xp.float64),
    )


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


def _launch_tile(
    xp, table, rows, photons, out, density, plasma, band, first, stats, escape="general"
):
    """Score one row tile; ``photons`` is (grid, mu by layer, per-node scale)."""
    from .brem_bremslib import bremslib_segment_state

    energy, length, cosine, start, end = rows
    grid, mu, node_scale = photons
    if escape == "single":
        start, end = single_layer_paths(xp, start, end)
    nominal = xp.ascontiguousarray(table.nominal_reduced_energy, xp.float64)
    inv_dx = 1.0 / (nominal[1:] - nominal[:-1])
    with phase("brems.row_tile.angular_gather"):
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
    threads = stats["threads"]
    extra = (inv_dx, node_scale)
    if band is None:
        parts, count = stats["node_split"], int(grid.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        invariants = row_invariants(xp, energy, length, plasma, density)
        with phase("brems.fused_kernel", kernel="fp64_spectrum"):
            _scoring_kernel(xp, "fp64_spectrum", stats, escape)(
                (count, parts), (threads,), (*args, partial, np.int32(parts), *extra, *invariants),
                shared_mem=threads * 8,
            )  # fmt: skip
    else:
        q, active, ascending = band
        parts, count = min(stats["band_chunks"], max(1, int(active.size))), int(energy.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        blocks = (count + threads - 1) // threads
        with phase("brems.fused_kernel", kernel="fp64_band"):
            _scoring_kernel(xp, "fp64_band", stats, escape)(
                (blocks, parts), (threads,),
                (*args, partial, np.int32(parts), q, active, np.int32(active.size),
                 np.int32(ascending), *extra),
            )  # fmt: skip
    if parts > 1:
        with phase("brems.partial_reduce", kernel="ordered_partials"):
            _kernel(xp, "ordered_partials")(
                ((count + 255) // 256,), (256,), (partial, out, np.int64(count), np.int32(parts))
            )
        stats["reduce_launches"] += 1


def _score(xp, comp, staged, rows, photons, options, stats, q, *, dense_positive_band=False):
    grid, mu, layer_mu = photons
    _, plasma, _, _, n, _ = options
    grid = xp.ascontiguousarray(grid, dtype=xp.float64)
    mu_by_layer = xp.ascontiguousarray(mu[None, :] if not layer_mu else xp.stack(layer_mu))
    out = xp.zeros(grid.size if q is None else rows[0].size, dtype=xp.float64)
    band = None
    if dense_positive_band:
        band = (q, xp.arange(grid.size, dtype=xp.int32), True)
    elif q is not None:
        active = xp.flatnonzero(q).astype(xp.int32)
        ascending = bool(xp.all(grid[active[1:]] > grid[active[:-1]]))
        band = (q, active, ascending)
    from . import _brem_cuda_p0 as p0

    counter = "spectrum_launches" if q is None else "band_launches"
    escape = "single" if stats["escape_specialization"] and mu_by_layer.shape[0] == 1 else "general"
    if stats["compound"] is not None:
        from ._brem_compound_shared import try_score

        photons = (grid, mu_by_layer)
        if try_score(xp, comp, staged, rows, photons, out, plasma, band, stats, escape):
            comp = ()  # every element scored with one shared factor per cell (#1891)
    for element, density in comp:
        table = staged[element]
        with phase("brems.element_prep"):
            z = float(table.table.atomic_number)
            node_scale = _node_scale(xp, grid, z)
            plan = p0.prepare_element(xp, table, mu_by_layer, stats) if p0.enabled(stats) else None
        for first in range(0, rows[0].size, stats["row_tile"]):
            stop = first + stats["row_tile"]
            tile = tuple(a[first:stop] for a in rows)
            target = out if q is None else out[first:stop]
            photon_args = (grid, mu_by_layer, node_scale)
            with phase("brems.row_tile"):
                if plan is None or not p0.launch_tile(
                    xp,
                    table,
                    tile,
                    photon_args,
                    target,
                    density,
                    plasma,
                    band,
                    first,
                    stats,
                    plan,
                    escape,
                ):
                    _launch_tile(
                        xp, table, tile, photon_args, target, density, plasma, band, first, stats,
                        escape,
                    )  # fmt: skip
            stats["escape_geometry"][escape] += 1
            stats["launches"] += 1
            stats[counter] += 1
            stats["scored_rows"] += int(tile[0].size)
    return out / (4.0 * xp.pi) / n if q is None else out


def _score_prevalidated_positive_band(xp, comp, staged, rows, grid, mu, plasma, weights, stats):
    """Return fused per-ray-piece FP64 yields on device for a host-validated dense band.

    The caller supplies covered FP64 tables, a strictly ascending positive grid,
    finite nonnegative paths and attenuation, and finite strictly positive
    quadrature weights. The dense plan avoids device-side admission reads.
    """
    options = ("bremslib", plasma, weights, None, None, None)
    values = _score(
        xp, comp, staged, rows, (grid, mu, ()), options, stats, weights, dense_positive_band=True
    )
    return values / (4.0 * np.pi)


def _node_scale(xp, grid, z):
    """Per-node ``4 pi 1e-27 z^2 / k`` for the reciprocal route (once per element)."""
    return (4.0 * np.pi * 1.0e-27 * z * z) / xp.maximum(grid, 1.0e-30)


def _launch_share_pair(xp, table, extra_ddcs, rows, photons, out, density, plasma, stats):
    from .brem_bremslib import _angular_brackets

    energy, length, cosine, start, end = rows
    grid, mu, node_scale = photons
    nominal = xp.ascontiguousarray(table.nominal_reduced_energy, xp.float64)
    inv_dx = 1.0 / (nominal[1:] - nominal[:-1])
    _, _, row, fraction, angle, weight = _angular_brackets(table, energy, cosine)
    row_count = int(energy.size)
    angle_count, node_count = table.scaled_ddcs_mb_sr.shape[1:]
    cells = row_count * node_count

    def contiguous(value):
        return xp.ascontiguousarray(value, dtype=xp.float64)

    values = xp.empty(4 * cells, dtype=xp.float64)
    # Outside the scoring-kernel phase, as in _launch_tile and the P0 route.
    invariants = row_invariants(xp, energy, length, plasma, density)
    with phase("brems.row_tile.angular_gather", kernel="gather_share_pair"):
        _kernel(xp, "gather_share_pair")(
            ((cells + _THREADS - 1) // _THREADS,), (_THREADS,),
            (table.scaled_ddcs_mb_sr, extra_ddcs, row.astype(xp.int64, copy=False),
             angle.astype(xp.int64, copy=False), weight, values, np.int64(row_count),
             np.int32(angle_count), np.int32(node_count)),
        )  # fmt: skip
    with phase("brems.fused_kernel", kernel="fp64_share_pair"):
        _scoring_kernel(xp, "fp64_share_pair", stats)(
            (int(grid.size),), (_THREADS,),
            (contiguous(energy), contiguous(length), contiguous(start), contiguous(end),
             mu, grid, values,
             fraction, table.top_reduced_energy[row], table.top_reduced_energy[row + 1],
             nominal, out, np.int64(row_count), np.int32(grid.size),
             np.int32(start.shape[1]), np.int32(node_count), np.float64(table.table.atomic_number),
             np.float64(density), np.float64(plasma), inv_dx, node_scale, *invariants),
        )  # fmt: skip


def _score_share_pair(xp, comp, staged, extra, rows, photons, options, stats, counts):
    grid, mu, layer_mu = photons
    grid = xp.ascontiguousarray(grid, dtype=xp.float64)
    mu_by_layer = xp.ascontiguousarray(mu[None, :] if not layer_mu else xp.stack(layer_mu))
    out = xp.zeros((grid.size, 2), dtype=xp.float64)
    for element, density in comp:
        extra_ddcs = xp.asarray(
            np.ascontiguousarray(extra[element].scaled_ddcs_mb_sr.swapaxes(1, 2)), dtype=xp.float64
        )
        z = float(staged[element].table.atomic_number)
        node_scale = _node_scale(xp, grid, z)
        # Four FP64 planes of reduced-energy nodes per row.
        row_bytes = 4 * 8 * extra_ddcs.shape[2]
        tile_size = max(1, min(stats["row_tile"], _SHARE_VALUE_BYTES // row_bytes))
        for first in range(0, rows[0].size, tile_size):
            tile = tuple(a[first : first + tile_size] for a in rows)
            with phase("brems.row_tile"):
                _launch_share_pair(
                    xp, staged[element], extra_ddcs, tile, (grid, mu_by_layer, node_scale), out,
                    density, options[1], stats,
                )  # fmt: skip
            counts["launches"] += 1
            counts["gather_launches"] += 1
    return out / (4.0 * xp.pi) / options[4]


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


def _try_share_pair(batch, xp, comp, staged, covers, rows, photons, options, stats):
    try:
        extra = batch.candidate(
            comp, staged, covers, rows=rows, photons=photons, options=options, xp=xp
        )
        if extra is not None:
            from ._brem_cuda_p0 import enabled

            if enabled(stats):
                stats["p0_pair_baseline_calls"] += 1
            return _score_share_pair(
                xp, comp, staged, extra, rows, photons, options, stats, batch.stats
            )
    except Exception as error:
        if not BACKEND.is_oom_error(error):
            raise
        raise ShareBatchRefused from error
    return None


def _spectrum(xp, comp, staged, covers, rows, photons, options, stats, batch):
    """Share selection work, or sample an eligible final spectrum in fast mode."""

    def evaluate(nodes):
        return _score(xp, comp, staged, rows, nodes, options, stats, None)

    if batch is not None:
        paired = _try_share_pair(batch, xp, comp, staged, covers, rows, photons, options, stats)
        if paired is not None:
            return paired
    elif _fast_scoring.enabled("continuum") and _TRIAL.get() is None and _fused_mode() == "auto":
        values = _brem_fast_grid.try_device_spectrum(xp, rows[0], photons, evaluate)
        if values is not None:
            return values
    return evaluate(photons)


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
    probe = _PREFIX.get()
    if probe is not None:
        probe[1].append(False)
    batch = active_share_batch()
    zero = zero_share_spectrum(
        comp, staged, covers, rows=rows, photons=photons, options=options, xp=xp
    )
    stats = _TRIAL.get()
    if zero is not None:
        if batch is not None:
            batch.disallow()
        return zero
    production = stats is None
    if production:
        stats = _production_stats()
    if stats is None:
        if batch is not None:
            batch.disallow()
        return None
    grid, mu, layer_mu = photons
    reason = _route_refusal(comp, staged, covers, rows, options, xp)
    if reason is None:
        workload = max(int(rows[0].size), int(dispatch_rows or 0))
        reason = _early_dispatch_refusal(
            rows, grid, options[2], row_ids, stats, xp, production=production, workload=workload
        )
    q = None
    if reason is None:
        q = _band_weights(xp, options[2], grid)
        reason = _dispatch_refusal(rows, grid, q, row_ids, stats, xp, workload=workload)
    if reason is None and not _finite_domain(rows, (grid, mu, *layer_mu), xp):
        reason = "unsafe_domain"
    if reason is not None:
        _refuse(stats, reason)
        if batch is not None:
            batch.disallow()
        return None
    # Compiler/launch errors propagate; caller owns retries.
    with phase("brems.fused_score"):
        if q is None:
            return _spectrum(xp, comp, staged, covers, rows, photons, options, stats, batch)
        if batch is not None:
            # The band route returns one value per row, never a shell pair.
            batch.disallow()
        values = _score(xp, comp, staged, rows, photons, options, stats, q)
    from ._ordered_bincount import ordered_bincount

    # Keep one ordered sum over all rows, independent of tile boundaries.
    # Unlike the spectrum, primary values are not divided by population size.
    assert row_ids is not None
    with phase("brems.ordered_accumulate"):
        ids = row_ids()
        if probe is not None and production:
            probe[1][-1] = _complete_tiles(ids, probe[0], xp)
        totals = ordered_bincount(ids, values, minlength=int(options[4]))
    return totals.astype(band_dtype) / (4.0 * np.pi)
