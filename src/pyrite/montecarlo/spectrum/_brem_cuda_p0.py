"""Precision-specialized fused BremsLib kernels (CUDA and HIP).

The default ``PYRITE_BREM_FP64_FUSED=auto`` route dispatches the FP32
attenuation kernel on CUDA and ROCm (#1634); the other switches are benchmark
trials.

Keep kinematic decisions, bracket searches, physical units, DDCS
interpolation and reductions in binary64; only eligible optical-depth operands
are staged in FP32. The FP32 DDCS storage/chain trials (``p0_cells``) were
removed in #1635: they never beat the FP64 route on an FP64-pipe-bound kernel.
"""

from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

from ..._gpu_phases import phase
from ._brem_fp64_fused import ESCAPE_FLAGS, row_invariants, single_layer_paths

_DIELECTRIC_SOURCE = r"""
#ifdef P0_DIELECTRIC
// #1888 B9 trial: normal positive squares, a normal sum and a normal ratio.
// The bounds exclude overflow/underflow without relying on FTZ behavior;
// at the opposite extremes the ratio is still at least ~1e-30.
// Conversion, addition and division contribute < 5u relative error under
// round-to-nearest. Depth admission reserves a conservative 16u log-relative
// allowance, shared with the shallow escape's existing 1e-5 budget.
__device__ __forceinline__ double admitted_dielectric(double k2, double s2) {
    const float a = (float)k2, b = (float)s2;
    if (a >= 1.e-15f && a <= 1.e15f && b >= 1.e-15f && b <= 1.e15f)
        return (double)(a / (a + b));
    return -1.;  // nonfinite, subnormal and extreme operands keep FP64
}
// An approximate positive factor must not create/erase an underflowed cell
// or weighted contribution. Check the actual multiplication order, including
// the band weight and final row track factor; exceptional cells keep FP64.
__device__ __forceinline__ bool dielectric_normal(double value) {
    return value >= 2.2250738585072014e-308 && value <= 1.7976931348623157e308;
}
__device__ __forceinline__ bool dielectric_products_normal(
    double cell, double q_weight=1., double track_weight=1.) {
    if (!dielectric_normal(cell)) return false;
    const double weighted = cell*q_weight;
    if (q_weight == 0.) return track_weight >= 0. && track_weight <= 1.7976931348623157e308;
    if (!dielectric_normal(weighted)) return false;
    return track_weight == 0. || dielectric_normal(weighted*track_weight);
}
__device__ __forceinline__ double dielectric_cell(
    double ds, double num, double den, double k2, double s2, bool shallow,
    double q_weight=1., double track_weight=1.) {
    if (shallow && den == 1.) {
        const double ratio = admitted_dielectric(k2,s2);
        if (ratio > 0.) {
            const double candidate = ds*(num*ratio);
            if (ds == 0. || dielectric_products_normal(candidate,q_weight,track_weight))
                return candidate;
        }
    }
    // Same FP64 products/division as the non-trial cell, including extreme
    // squares and subnormal DDCS; the caller keeps its reduction order.
    num *= k2;
    den *= k2+s2;
    return ds*(den == 1. ? num : num/den);
}
#endif
"""

_SOURCE = (
    _DIELECTRIC_SOURCE
    + r"""
__device__ __forceinline__ int bracket(const double* nominal, double x, int nr) {
    int lo = 0, hi = nr - 2;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (nominal[mid + 1] <= x) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
// Forward walk for ascending band nodes; equals bracket() (#1633).
__device__ __forceinline__ int bracket_from(const double* nominal, double x, int nr, int lo) {
    if (lo < 0) return bracket(nominal,x,nr);
    while (lo < nr-2 && nominal[lo+1] <= x) ++lo;
    return lo;
}
struct Quotient { double num, den; };
__device__ __forceinline__ Quotient transmission(
    const double* start, const double* end, const double* mu,
    const float* start32, const float* end32, const float* mu32,
    const unsigned char* shallow, int nl, int ne, long long r, int e) {
// The single-layer variant reads min(L0, L1) and |L1 - L0| (#1892).
#ifdef P0_ATTENUATION
    // One node-wide qualification, independent of the scored cell. No
    // FP64 contraction for eligible nodes; deep nodes retain the reference.
    if (shallow[e]) {
#ifdef PYRITE_ESCAPE_SINGLE
        const float lo = start32[r] * mu32[e];
        const float d = end32[r] * mu32[e];
#else
        float a = start32[r*nl] * mu32[e];
        float b = end32[r*nl] * mu32[e];
        for (int l = 1; l < nl; ++l) {
            const float m = mu32[(long long)l*ne+e];
            a += start32[r*nl+l] * m;
            b += end32[r*nl+l] * m;
        }
        const float lo = fminf(a,b), d = fabsf(b-a);
#endif
        const float ratio = d <= .01f ? 1.f-.5f*d+d*d/6.f : -expm1f(-d)/d;
        return {(double)(expf(-lo)*ratio), 1.};
    }
#endif
#ifdef PYRITE_ESCAPE_SINGLE
    const double lo = start[r] * mu[e], d = end[r] * mu[e];
#else
    double a = start[r*nl] * mu[e], b = end[r*nl] * mu[e];
    for (int l = 1; l < nl; ++l) {
        const double m = mu[(long long)l*ne+e];
        a += start[r*nl+l]*m;
        b += end[r*nl+l]*m;
    }
    const double lo = fmin(a,b), d = fabs(b-a);
#endif
    // Same quotient form as the production escape factor (#1633).
    const double attenuated = exp(-lo);
    if (d > 1.e-4) return {attenuated*-expm1(-d), d};
    return {attenuated*(1.-.5*d+d*d/6.), 1.};
}
// Production row invariants (#1633); see the reference _brem_fp64_fused source.
struct Row { double tm, inv_tm, s2; };
__device__ __forceinline__ Row row_values(double t, double plasma) {
    const double tm = fmax(t*1000.,1.e-30);
    const double scale = (1.+t*(1./510.99895))*plasma;
    return {tm, 1./tm, scale*scale};
}
// Shared signatures keep the spectrum and band estimators on the same cell.
#ifdef P0_RESTRICT
#define R __restrict__
#else
#define R
#endif
#define CELL_ARGS const double* R t, const double* R start, const double* R end, \
    const double* R mu, const double* R lower, const double* R upper, \
    const double* R fraction, const double* R top_lo, const double* R top_hi, \
    const double* R nominal, const double* R inv_dx, const double* R node_scale, \
    const float* R start32, const float* R end32, \
    const float* R mu32, const unsigned char* R shallow, \
    long long n, int ne, int nl, int nr, double z, double plasma
#define CELL_PASS t,start,end,mu,lower,upper,fraction,top_lo,top_hi,nominal, \
    inv_dx,node_scale,start32,end32,mu32,shallow,n,ne,nl,nr,z,plasma
// ``row`` holds the row invariants (#1633): band computes them per thread,
// spectrum reads the reference row_invariants arrays. The exact cutoff
// k > tm matches the reference; P0_INV_T is now the reciprocal route.
__device__ __forceinline__ double cell(CELL_ARGS, long long r, int e, double k,
    Row row, int& hint, double q_weight=1., double track_weight=1.) {
    if (k <= 0. || k > row.tm) return 0.;
#if defined(P0_FIXED_RECIP) || defined(P0_INV_T)
    const double x = fmin(1., k*row.inv_tm);
#else
    const double x = fmin(1., k/row.tm);
#endif
    const int lo = bracket_from(nominal,x,nr,hint);
    hint = lo;
    const double x0 = nominal[lo];
#if defined(P0_PREPARED) || defined(P0_SLOPE)
    // #1890: ``lower`` holds incident-blended coefficients C_j (node-major),
    // then the final interval's L/U node values; ``upper`` holds slopes.
    double scaled;
    if (lo == nr-2) {
        const double fa = fmin(1.,fmax(0.,(x-x0)/(top_lo[r]-x0)));
        const double fb = fmin(1.,fmax(0.,(x-x0)/(top_hi[r]-x0)));
#ifdef P0_SLOPE
        const long long i = (long long)(nr-2)*n+r;
#else
        const long long i = (long long)(nr-1)*n+r;
#endif
        const double a = lower[i] + fa*(lower[i+n]-lower[i]);
        const double b = lower[i+2*n] + fb*(lower[i+3*n]-lower[i+2*n]);
        scaled = a + fraction[r]*(b-a);
    } else {
        const long long i = (long long)lo*n+r;
#ifdef P0_SLOPE
        // C_j + (x-x_j) s_j; fmax(0) only absorbs the slope's rounding when
        // C_(j+1) = 0 (|undershoot| <= ~2 ulp of C_j; #1890).
        scaled = fmax(0., lower[i] + fmax(0.,x-x0)*upper[i]);
#else
#ifdef P0_FIXED_RECIP
        const double f = fmin(1.,fmax(0.,(x-x0)*inv_dx[lo]));
#else
        const double f = fmin(1.,fmax(0.,(x-x0)/(nominal[lo+1]-x0)));
#endif
        scaled = lower[i] + f*(lower[i+n]-lower[i]);
#endif
    }
#else
    double fa, fb;
    if (lo == nr-2) {
        fa = fmin(1.,fmax(0.,(x-x0)/(top_lo[r]-x0)));
        fb = fmin(1.,fmax(0.,(x-x0)/(top_hi[r]-x0)));
    } else {
#ifdef P0_FIXED_RECIP
        fa = fmin(1.,fmax(0.,(x-x0)*inv_dx[lo]));
#else
        fa = fmin(1.,fmax(0.,(x-x0)/(nominal[lo+1]-x0)));
#endif
        fb = fa;
    }
    const long long i = (long long)lo*n+r;
    const double a = lower[i] + fa*(lower[i+n]-lower[i]);
    const double b = upper[i] + fb*(upper[i+n]-upper[i]);
    const double scaled = a + fraction[r]*(b-a);
#endif
#ifdef P0_FIXED_RECIP
    const double ds = scaled*node_scale[e];  // node_scale carries 4 pi
#else
    const double ds = (4.*3.14159265358979323846)*(scaled*1.e-27*z*z/fmax(k,1.e-30));
#endif
    // Dielectric k^2/(k^2+s^2) shares the escape factor's single division.
    Quotient q = transmission(start,end,mu,start32,end32,mu32,shallow,nl,ne,r,e);
    if (plasma > 0.) {
        const double k2 = k*k;
#ifdef P0_DIELECTRIC
        // Only the admitted FP32 escape has no remaining FP64 denominator.
        // Guard downstream underflow before changing the dielectric factor.
        return dielectric_cell(ds,q.num,q.den,k2,row.s2,shallow[e],q_weight,track_weight);
#endif
        q.num *= k2;
        q.den *= k2+row.s2;
    }
    return ds*(q.den == 1. ? q.num : q.num/q.den);
}
extern "C" __global__ void spectrum(CELL_ARGS, const double* length,
    const double* grid, double* out, double density, double* partial, int split,
    const double* R tms, const double* R inv_tms, const double* R s2s,
    const double* R track
#ifdef P0_KINEMATIC_SKIP
    , const double* R row_group_max
#endif
    ) {
    extern __shared__ double sums[];
    const int e = blockIdx.x, part = blockIdx.y, tid = threadIdx.x;
    const long long step = (long long)blockDim.x*split;
    double acc = 0.;
#ifdef P0_KINEMATIC_SKIP
    int group = part;
#endif
    for (long long r = (long long)part*blockDim.x+tid; r < n; r += step) {
#ifdef P0_KINEMATIC_SKIP
        // The group's lanes share the ceiling. Keep equality and preserve
        // every retained lane's original accumulation and tree position.
        const double ceiling = row_group_max[group];
        group += split;
        if (grid[e] > ceiling) continue;
#endif
        const Row row = {tms[r], inv_tms[r], s2s[r]};
        int hint = -1;
#ifdef P0_DIELECTRIC
        acc += track[r]*cell(CELL_PASS,r,e,grid[e],row,hint,1.,track[r]);
#else
        acc += track[r]*cell(CELL_PASS,r,e,grid[e],row,hint);
#endif
    }
    sums[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid+stride];
        __syncthreads();
    }
    if (tid == 0) {
        if (split == 1) out[e] += sums[0];
        else partial[(long long)part*ne+e] = sums[0];
    }
}
extern "C" __global__ void row_group_maxima(const double* tms, double* maxima, long long n) {
    extern __shared__ double energies[];
    const int tid = threadIdx.x;
    const long long r = (long long)blockIdx.x*blockDim.x+tid;
    energies[tid] = r < n ? tms[r] : 0.;
    __syncthreads();
    for (int stride = blockDim.x/2; stride > 0; stride /= 2) {
        if (tid < stride) energies[tid] = fmax(energies[tid], energies[tid+stride]);
        __syncthreads();
    }
    if (tid == 0) maxima[blockIdx.x] = energies[0];
}
extern "C" __global__ void band(CELL_ARGS, const double* length,
    const double* grid, double* out, double density, double* partial, int chunks,
    const double* q, const int* active, int na, int ascending) {
    const long long r = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (r >= n) return;
    const Row row = row_values(t[r], plasma);
#ifdef P0_DIELECTRIC
    const double track_weight = density*1.e24*(length[r]*1.e-8);
#endif
    int cut = na;
    if (ascending) {
        int lo = 0, hi = na;
        while (lo < hi) {
            const int mid = (lo+hi)/2;
            if (grid[active[mid]] > row.tm) hi = mid;
            else lo = mid+1;
        }
        cut = lo;
    }
    const int c = blockIdx.y;
    const int first = (int)(((long long)cut*c)/chunks);
    const int stop = (int)(((long long)cut*(c+1))/chunks);
    double acc = 0.;
    int hint = -1;
    for (int i = first; i < stop; ++i) {
        const int e = active[i];
        if (!ascending) hint = -1;
#ifdef P0_DIELECTRIC
        acc += cell(CELL_PASS,r,e,grid[e],row,hint,q[e],track_weight)*q[e];
#else
        acc += cell(CELL_PASS,r,e,grid[e],row,hint)*q[e];
#endif
    }
    // Same track factor expression as the reference row_invariants kernel.
    if (chunks == 1) out[r] += (density*1.e24*(length[r]*1.e-8))*acc;
    else partial[(long long)c*n+r] = (density*1.e24*(length[r]*1.e-8))*acc;
}
// #1890 trial: blend the two incident rows once per row and node,
// C_j = L_j + g (U_j - L_j), from row-major (n, nr) node values into
// node-major ``coeff``: ``ordinary`` coefficients then L/U at nr-2 and nr-1
// for the unchanged final-interval evaluator. ``slopes`` also writes
// s_j = (C_(j+1) - C_j) / dx_j for j < nr-2.
extern "C" __global__ void prepare_coefficients(const double* R lower,
    const double* R upper, const double* R g, const double* R inv_dx,
    double* R coeff, double* R slope, long long n, int nr, int slopes) {
    const long long i = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    const int ordinary = slopes ? nr-2 : nr-1;
    if (i >= (long long)(ordinary+4)*n) return;
    const long long r = i % n;
    const int j = (int)(i / n);
    const double* R lr = lower + r*nr;
    const double* R ur = upper + r*nr;
    if (j >= ordinary) {
        const int t = j-ordinary;
        coeff[i] = (t < 2 ? lr : ur)[nr-2+(t & 1)];
        return;
    }
    const double f = g[r];
    const double c0 = lr[j] + f*(ur[j]-lr[j]);
    coeff[i] = c0;
    if (slopes) slope[i] = (lr[j+1] + f*(ur[j+1]-lr[j+1]) - c0)*inv_dx[j];
}
"""
)


#: #1890 trial coefficient layouts: ``node`` blends the incident rows once
#: per row (one lerp per ordinary cell); ``slope`` also prepares interval slopes.
COEFFICIENT_MODES = ("", "node", "slope")


def check_coefficients(mode, p0_enabled):
    """Reject unknown coefficient layouts and use outside a P0 trial."""
    if mode not in COEFFICIENT_MODES:
        raise ValueError("P0 coefficients must be '', 'node' or 'slope'")
    if mode and not p0_enabled:
        raise ValueError("P0 coefficients require an enabled P0 trial")


@lru_cache(maxsize=32)
def _kernel(
    xp,
    name,
    attenuation,
    inv_t,
    reciprocal,
    restrict=False,
    coefficients="",
    escape="general",
    dielectric=False,
    kinematic_skip=False,
):
    options = (
        tuple(
            flag
            for enabled, flag in (
                (attenuation, "-DP0_ATTENUATION"),
                (dielectric, "-DP0_DIELECTRIC"),
                (kinematic_skip, "-DP0_KINEMATIC_SKIP"),
                (inv_t, "-DP0_INV_T"),
                (reciprocal, "-DP0_FIXED_RECIP"),
                (restrict, "-DP0_RESTRICT"),
                (coefficients == "node", "-DP0_PREPARED"),
                (coefficients == "slope", "-DP0_SLOPE"),
            )
            if enabled
        )
        + ESCAPE_FLAGS[escape]
    )
    return xp.RawKernel(_SOURCE, name, options=options)


def enabled(stats):
    return bool(stats["p0_attenuation"] or stats["p0_inv_t"] or stats["p0_control"])


class _ElementPlan(NamedTuple):
    mu32: Any


def prepare_element(xp, table, mu, stats):
    """Stage once per element per scorer invocation; never cache user arrays."""
    mu32 = None
    if stats["p0_attenuation"] and mu.shape[0] <= 8:
        if _representable(xp, mu):
            mu32 = xp.ascontiguousarray(mu, dtype=xp.float32)
    return _ElementPlan(mu32)


def _representable(xp, a):
    # A tiny factor times a large factor could otherwise lose finite depth.
    return bool(xp.all(_representable_mask(xp, a)))


def _representable_mask(xp, a):
    return (a == 0) | ((a >= 1e-30) & (a <= 1e30))


#: FP32 unit roundoff (round to nearest).
_U32 = 2.0**-24
#: Relative transmission budget per cell (the qualification screen).
_TRANSMISSION_BUDGET = 1e-5
#: expf (2 ulp), expm1f (1 ulp), the division and the product; 1 ulp <= 2u.
_INTRINSIC_ERROR = 8 * _U32
#: B9 reserves ample margin beyond the <5u rounded normal dielectric ratio.
_DIELECTRIC_LOG_ERROR = 16 * _U32


def depth_cap(layers, *, dielectric=False):
    """Largest admitted optical depth for ``layers`` FP32 contraction terms (#1634).

    The FP32 escape factor is f(a, b) = (e^-a - e^-b) / (b - a), the mean of
    e^-x over [a, b]. Each depth a, b <= D is a contraction of n nonnegative
    terms whose operands are rounded to FP32, so |da|, |db| <= (n + 2) u D.
    Both partials of ln f lie in [-1, 0] and sum to -1, so
    |d ln f| <= max(|da|, |db|). The FP32 subtraction b - a adds u d / 2 <= u D / 2
    through |d ln r / dd| <= 1/2, and expf (2 ulp), expm1f (1 ulp), the division
    and the product add at most 8 u (1 ulp <= 2 u); the d <= 0.01 series branch
    stays below that. Hence |d ln f| <= (n + 2.5) u D + 8 u, and nonnegative
    cell sums inherit the bound. Solving for the 1e-5 budget gives 45.6 for
    one layer, 29.0 for three and 15.2 for eight.

    The staged single-layer form (#1892) contracts a = min(L0, L1) mu and
    d = |L1 - L0| mu from FP64-staged paths, so |da| <= 2 u D and
    |dd| <= 2 u d <= 2 u D without the subtraction term: with
    ln f = -a + ln r(d), |d ln f| <= 3 u D + 8 u, inside the one-layer bound.

    The B9 trial additionally rounds k^2 and s^2 to normal FP32 operands,
    adds them and divides in FP32. For a/(a+b), the positive weighted input
    errors, the sum and the quotient give |delta ln ratio| < 5u. Reserving
    16u also covers rounding in the final FP64 products. Subtract that
    allowance from log(1 + 1e-5), so the multiplicative escape/dielectric
    error stays within the original relative budget. Default admission is
    unchanged; deep and nonrepresentable dielectric cells retain FP64.

    Validation: fp32-escape-depth-admission
    """
    budget = _TRANSMISSION_BUDGET
    if dielectric:
        budget = np.log1p(budget) - _DIELECTRIC_LOG_ERROR
    return (budget - _INTRINSIC_ERROR) / ((layers + 2.5) * _U32)


def _attenuation_inputs(xp, start, end, mu, mu32, stats, staged=None):
    """Admit nodes whose depth bound keeps FP32 transmission within the budget.

    The bound is an upper bound over the tile's rows and both endpoints,
    separately per node; the admitted depth is the trial limit capped by
    :func:`depth_cap` for this layer count. Representability of the tile's
    depths is folded into the device mask, so admission never synchronizes
    with the host (#1634); node counts stay on the device until the trial
    exits. Cancellation in the depth difference is handled by the small-d
    polynomial, not division. ``staged`` replaces the FP32 path operands
    (the single-layer (min, |difference|) paths, #1892); admission still
    bounds the original endpoint depths.

    Validation: fp32-escape-depth-admission
    """
    stats["p0_attenuation_total_nodes"] += int(mu.shape[1])
    if mu32 is None:
        stats["p0_attenuation_refused_tiles"] += 1
        return False, (start, end, mu, mu)
    limit = min(
        stats["p0_depth_limit"],
        depth_cap(int(mu.shape[0]), dielectric=stats["p0_dielectric"]),
    )
    maximum = xp.maximum(start.max(axis=0), end.max(axis=0))
    bound = xp.sum(maximum[:, None] * mu, axis=0)
    ok = xp.all(_representable_mask(xp, start)) & xp.all(_representable_mask(xp, end))
    shallow = xp.ascontiguousarray((bound <= limit) & ok, dtype=xp.uint8)
    stats["p0_attenuation_nodes"] = stats["p0_attenuation_nodes"] + xp.count_nonzero(shallow)
    if staged is not None:
        start, end = staged
    return True, (
        xp.ascontiguousarray(start, dtype=xp.float32),
        xp.ascontiguousarray(end, dtype=xp.float32),
        mu32,
        shallow,
    )


def launch_tile(
    xp, table, rows, photons, out, density, plasma, band, first, stats, plan, escape="general"
):
    """Score one row tile on the P0 kernel; False leaves it to the reference."""
    from ._brem_fp64_fused import _kernel as reference_kernel
    from .brem_bremslib import bremslib_segment_state

    energy, length, cosine, start, end = rows
    grid, mu, node_scale = photons
    staged = single_layer_paths(xp, start, end) if escape == "single" else None
    attenuation, extra = False, (start, end, mu, mu)
    if stats["p0_attenuation"]:
        with phase("brems.p0.depth_admission"):
            attenuation, extra = _attenuation_inputs(xp, start, end, mu, plan.mu32, stats, staged)
    if staged is not None:
        start, end = staged  # the FP64 cells read the staged paths too
    inv_t = stats["p0_inv_t"]
    dielectric = bool(attenuation and stats["p0_dielectric"] and plasma > 0.0)
    if not (attenuation or inv_t or stats["p0_control"] or stats["p0_restrict"]):
        stats["p0_baseline_tiles"] += 1
        return False
    with phase("brems.row_tile.angular_gather"):
        state = bremslib_segment_state(table, energy, cosine, bracket_slot=first)
    row = state.lower_row
    nominal = xp.ascontiguousarray(table.nominal_reduced_energy, dtype=xp.float64)
    inv_dx = 1.0 / (nominal[1:] - nominal[:-1])

    def contiguous(a):
        return xp.ascontiguousarray(a, dtype=xp.float64)

    if stats["p0_coefficients"]:
        with phase("brems.p0.prepare_coefficients"):
            lower, upper = _prepare_coefficients(xp, state, inv_dx, stats)
    else:
        lower, upper = contiguous(state.lower_values.T), contiguous(state.upper_values.T)
    args = (
        contiguous(energy), contiguous(start), contiguous(end), mu, lower, upper,
        contiguous(state.energy_fraction), contiguous(table.top_reduced_energy[row]),
        contiguous(table.top_reduced_energy[row + 1]), nominal, inv_dx, node_scale,
        *extra, np.int64(energy.size), np.int32(grid.size),
        np.int32(start.shape[1]), np.int32(nominal.size), np.float64(table.table.atomic_number),
        np.float64(plasma), contiguous(length), grid, out, np.float64(density),
    )  # fmt: skip
    row_args = () if band is not None else row_invariants(xp, energy, length, plasma, density)
    _launch_reduction(
        xp, args, row_args, energy, grid, band, out, (attenuation, inv_t, escape, dielectric), stats,
        reference_kernel,
    )  # fmt: skip
    stats["p0_launches"] += 1
    if attenuation:
        stats["p0_attenuation_launches"] += 1
    if inv_t:
        stats["p0_inv_t_launches"] += 1
    if dielectric:
        stats["p0_dielectric_launches"] += 1
    return True


def _prepare_coefficients(xp, state, inv_dx, stats):
    """Node-major incident-blended coefficients (and slopes) for one row tile (#1890).

    Replaces the two transposed 18-node copies: ``node`` stages 21 values per
    row, ``slope`` 36 (the current layout also stages 36).
    """
    lower = xp.ascontiguousarray(state.lower_values, dtype=xp.float64)
    upper = xp.ascontiguousarray(state.upper_values, dtype=xp.float64)
    n, nr = lower.shape
    slopes = stats["p0_coefficients"] == "slope"
    ordinary = nr - 2 if slopes else nr - 1
    coeff = xp.empty((ordinary + 4) * n, dtype=xp.float64)
    slope = xp.empty(ordinary * n if slopes else 1, dtype=xp.float64)
    size = coeff.size
    _kernel(xp, "prepare_coefficients", False, False, False)(
        ((size + 255) // 256,), (256,),
        (lower, upper, xp.ascontiguousarray(state.energy_fraction, dtype=xp.float64), inv_dx,
         coeff, slope, np.int64(n), np.int32(nr), np.int32(slopes)),
    )  # fmt: skip
    return coeff, slope if slopes else coeff


def _launch_reduction(xp, args, rows, energy, grid, band, out, route, stats, reference_kernel):
    threads = stats["threads"]
    attenuation, inv_t, escape, dielectric = route
    flags = (attenuation, inv_t, stats["reciprocal"], stats["p0_restrict"], escape)
    name = "spectrum" if band is None else "band"
    key = ":".join((name, *(str(int(flag)) for flag in flags[:-1]), escape))
    if stats["p0_coefficients"]:
        key += ":" + stats["p0_coefficients"]
    if dielectric:
        key += ":dielectric"
    kinematic_skip = band is None and stats["p0_kinematic_skip"]
    if kinematic_skip:
        key += ":kinematic"
        rows = (*rows, _row_group_maxima(xp, rows[0], threads))
    flags = (*flags[:-1], stats["p0_coefficients"], escape, dielectric)
    variants = stats["p0_kernel_variants"]
    variants[key] = variants.get(key, 0) + 1
    if band is None:
        parts, count = stats["node_split"], int(grid.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        with phase("brems.fused_kernel", kernel="spectrum"):
            _kernel(xp, "spectrum", *flags, kinematic_skip=kinematic_skip)(
                (count, parts), (threads,), (*args, partial, np.int32(parts), *rows),
                shared_mem=threads * 8,
            )  # fmt: skip
    else:
        q, active, ascending = band
        parts, count = min(stats["band_chunks"], max(1, int(active.size))), int(energy.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        with phase("brems.fused_kernel", kernel="band"):
            _kernel(xp, "band", *flags)(
                ((count + threads - 1) // threads, parts), (threads,),
                (*args, partial, np.int32(parts), q, active, np.int32(active.size),
                 np.int32(ascending)),
            )  # fmt: skip
    if parts > 1:
        with phase("brems.partial_reduce", kernel="ordered_partials"):
            reference_kernel(xp, "ordered_partials")(
                ((count + 255) // 256,), (256,), (partial, out, np.int64(count), np.int32(parts))
            )
        stats["reduce_launches"] += 1


def _row_group_maxima(xp, tms, threads):
    count = (tms.size + threads - 1) // threads
    maxima = xp.empty(count, dtype=xp.float64)
    with phase("brems.p0.kinematic_ceilings", kernel="row_group_maxima"):
        _kernel(xp, "row_group_maxima", False, False, False)(
            (count,), (threads,), (tms, maxima, np.int64(tms.size)), shared_mem=threads * 8
        )
    return maxima
