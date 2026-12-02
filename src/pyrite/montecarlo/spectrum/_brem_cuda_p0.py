"""CUDA-only precision-specialized BremsLib trials (not production dispatch).

Keep kinematic decisions, bracket searches, physical units and reductions in
binary64. Stage scaled DDCS and eligible optical-depth operands separately.
"""

from functools import lru_cache

import numpy as np

_SOURCE = r"""
#ifdef P0_CELLS
using Cell = float;
#else
using Cell = double;
#endif
#ifdef P0_CHAIN
using Blend = float;
#else
using Blend = double;
#endif
__device__ __forceinline__ Blend blend(Blend a, Blend b, double f) {
    // Round the complement independently, including near the upper endpoint.
    return a * (Blend)(1. - f) + b * (Blend)f;
}
extern "C" __global__ void gather(
    const float* ddcs, const long long* row, const long long* angle,
    const double* weight, float* lower, float* upper,
    long long n, int na, int nr) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * nr) return;
    const long long r = i % n;
    const long long j = (row[r] * na + angle[r]) * nr + i / n;
    const long long u = j + (long long)na * nr;
    const double f = weight[r];
    #ifdef P0_CHAIN
    lower[i] = blend(ddcs[j], ddcs[j + nr], f);
    upper[i] = blend(ddcs[u], ddcs[u + nr], f);
#else
    const double a = ddcs[j], b = ddcs[u];
    lower[i] = (float)(a + f * ((double)ddcs[j + nr] - a));
    upper[i] = (float)(b + f * ((double)ddcs[u + nr] - b));
#endif
}
__device__ __forceinline__ int bracket(const double* nominal, double x, int nr) {
    int lo = 0, hi = nr - 2;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (nominal[mid + 1] <= x) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
__device__ __forceinline__ Blend interp(
    const Cell* v, long long i, long long n, double f) {
#ifdef P0_CHAIN
    return blend(v[i], v[i+n], f);
#else
    const double a = v[i], b = v[i+n];
    return a + f * (b - a);
#endif
}
__device__ __forceinline__ double transmission(
    const double* start, const double* end, const double* mu,
    const float* start32, const float* end32, const float* mu32,
    const unsigned char* shallow, int nl, int ne, long long r, int e) {
#ifdef P0_ATTENUATION
    // One node-wide qualification, independent of the scored cell. No
    // FP64 contraction for eligible nodes; deep nodes retain the reference.
    if (shallow[e]) {
        float a = start32[r*nl] * mu32[e];
        float b = end32[r*nl] * mu32[e];
        for (int l = 1; l < nl; ++l) {
            const float m = mu32[(long long)l*ne+e];
            a += start32[r*nl+l] * m;
            b += end32[r*nl+l] * m;
        }
        const float d = fabsf(b-a);
        const float ratio = d <= .01f ? 1.f-.5f*d+d*d/6.f : -expm1f(-d)/d;
        return (double)(expf(-fminf(a,b))*ratio);
    }
#endif
    double a = start[r*nl] * mu[e], b = end[r*nl] * mu[e];
    for (int l = 1; l < nl; ++l) {
        const double m = mu[(long long)l*ne+e];
        a += start[r*nl+l]*m;
        b += end[r*nl+l]*m;
    }
    const double d = fabs(b-a);
    const double ratio = d > 1.e-4 ? -expm1(-d)/d : 1.-.5*d+d*d/6.;
    return exp(-fmin(a,b))*ratio;
}
// Shared signatures keep the spectrum and band estimators on the same cell.
#define CELL_ARGS const double* t, const double* start, const double* end, \
    const double* mu, const Cell* lower, const Cell* upper, \
    const double* fraction, const double* top_lo, const double* top_hi, \
    const double* nominal, const double* inv_dx, const double* node_scale, \
    const double* inv_t, const float* start32, const float* end32, \
    const float* mu32, const unsigned char* shallow, \
    long long n, int ne, int nl, int nr, double z, double plasma
#define CELL_PASS t,start,end,mu,lower,upper,fraction,top_lo,top_hi,nominal, \
    inv_dx,node_scale,inv_t,start32,end32,mu32,shallow,n,ne,nl,nr,z,plasma
__device__ __forceinline__ double cell(CELL_ARGS, long long r, int e, double k) {
    const double tm = fmax(t[r]*1000.,1.e-30);
    if (k <= 0.) return 0.;
#ifdef P0_INV_T
    // Keep the reference's correctly rounded division at/above the tip.
    // Multiplication can otherwise admit or exclude a boundary cell.
    const double x = k >= tm ? k/tm : fmin(1., k*inv_t[r]);
#else
    const double x = k/tm;
#endif
    if (x > 1.) return 0.;
    const int lo = bracket(nominal,x,nr);
    const double x0 = nominal[lo];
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
    const Blend a = interp(lower,i,n,fa), b = interp(upper,i,n,fb);
#ifdef P0_CHAIN
    const double scaled = (double)blend(a,b,fraction[r]);
#else
    const double scaled = a + fraction[r]*(b-a);
#endif
#ifdef P0_FIXED_RECIP
    double ds = (4.*3.14159265358979323846)*(scaled*node_scale[e]);
#else
    double ds = (4.*3.14159265358979323846)*(scaled*1.e-27*z*z/fmax(k,1.e-30));
#endif
    if (plasma > 0.) {
        const double scale = (1.+t[r]*1000./510998.95)*plasma;
        const double ratio = k/hypot(k,scale);
        ds *= ratio*ratio;
    }
    return ds*transmission(start,end,mu,start32,end32,mu32,shallow,nl,ne,r,e);
}
extern "C" __global__ void spectrum(CELL_ARGS, const double* length,
    const double* grid, double* out, double density, double* partial, int split) {
    extern __shared__ double sums[];
    const int e = blockIdx.x, part = blockIdx.y, tid = threadIdx.x;
    const long long step = (long long)blockDim.x*split;
    double acc = 0.;
    for (long long r = (long long)part*blockDim.x+tid; r < n; r += step) {
        const double v = cell(CELL_PASS,r,e,grid[e]);
        acc += (density*1.e24*(length[r]*1.e-8))*v;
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
extern "C" __global__ void band(CELL_ARGS, const double* length,
    const double* grid, double* out, double density, double* partial, int chunks,
    const double* q, const int* active, int na, int ascending) {
    const long long r = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (r >= n) return;
    int cut = na;
    if (ascending) {
        const double tm = fmax(t[r]*1000.,1.e-30);
        int lo = 0, hi = na;
        while (lo < hi) {
            const int mid = (lo+hi)/2;
            if (grid[active[mid]]/tm > 1.) hi = mid;
            else lo = mid+1;
        }
        cut = lo;
    }
    const int c = blockIdx.y;
    const int first = (int)(((long long)cut*c)/chunks);
    const int stop = (int)(((long long)cut*(c+1))/chunks);
    double acc = 0.;
    for (int i = first; i < stop; ++i) {
        const int e = active[i];
        acc += cell(CELL_PASS,r,e,grid[e])*q[e];
    }
    if (chunks == 1) out[r] += (density*1.e24*(length[r]*1.e-8))*acc;
    else partial[(long long)c*n+r] = (density*1.e24*(length[r]*1.e-8))*acc;
}
"""


@lru_cache(maxsize=32)
def _kernel(xp, name, cells, attenuation, inv_t, reciprocal):
    options = tuple(
        flag
        for enabled, flag in (
            (cells != 0, "-DP0_CELLS"),
            (cells == 2, "-DP0_CHAIN"),
            (attenuation, "-DP0_ATTENUATION"),
            (inv_t, "-DP0_INV_T"),
            (reciprocal, "-DP0_FIXED_RECIP"),
        )
        if enabled
    )
    return xp.RawKernel(_SOURCE, name, options=options)


def enabled(stats):
    return bool(
        stats["p0_cells"] or stats["p0_attenuation"] or stats["p0_inv_t"] or stats["p0_control"]
    )


def prepare_element(xp, table, mu, stats):
    """Stage once per element per scorer invocation; never cache user arrays."""
    if xp.cuda.runtime.is_hip:
        raise ValueError("P0 precision trials are CUDA-only")
    cells = stats["p0_cells"]
    ddcs = None
    if cells:
        source = table.scaled_ddcs_mb_sr
        # Positive, normal scaled cells only. Zero/malformed/extreme tables
        # keep the original FP64 gather and interpolation for the entire call.
        if bool(xp.all((source >= 1e-25) & (source <= 1e25))):
            ddcs = xp.ascontiguousarray(source, dtype=xp.float32)
            stats["p0_staged_bytes"] += int(ddcs.nbytes)
        else:
            stats["p0_table_refusals"] += 1
            cells = 0
    mu32 = None
    if stats["p0_attenuation"] and mu.shape[0] <= 8:
        if _representable(xp, mu):
            mu32 = xp.ascontiguousarray(mu, dtype=xp.float32)
    return cells, ddcs, mu32


def _representable(xp, a):
    # A tiny factor times a large factor could otherwise lose finite depth.
    return bool(xp.all((a == 0) | ((a >= 1e-30) & (a <= 1e30))))


def _attenuation_inputs(xp, start, end, mu, mu32, stats):
    """Conservative upper bound across both endpoints, separately per node.

    Nonnegative contractions with at most eight terms and depth <= 16 have
    ample margin for the 1e-5 relative transmission screen. Cancellation in
    the depth difference is handled by the small-d polynomial, not division.
    """
    dummy = (start, end, mu, mu)
    stats["p0_attenuation_total_nodes"] += int(mu.shape[1])
    if mu32 is None or not (_representable(xp, start) and _representable(xp, end)):
        stats["p0_attenuation_refused_tiles"] += 1
        return False, dummy
    maximum = xp.maximum(start.max(axis=0), end.max(axis=0))
    bound = xp.sum(maximum[:, None] * mu, axis=0)
    shallow = xp.ascontiguousarray(bound <= 16.0, dtype=xp.uint8)
    count = int(xp.count_nonzero(shallow))
    stats["p0_attenuation_nodes"] += count
    if not count:
        stats["p0_attenuation_refused_tiles"] += 1
        return False, dummy
    return True, (
        xp.ascontiguousarray(start, dtype=xp.float32),
        xp.ascontiguousarray(end, dtype=xp.float32),
        mu32,
        shallow,
    )


def _gather(xp, table, energy, cosine, first, plan, stats):
    from .brem_bremslib import _angular_brackets, bremslib_segment_state

    cells, ddcs, _ = plan
    if not cells:
        state = bremslib_segment_state(table, energy, cosine, bracket_slot=first)
        return (
            state.lower_row,
            state.energy_fraction,
            (
                xp.ascontiguousarray(state.lower_values.T),
                xp.ascontiguousarray(state.upper_values.T),
            ),
        )
    _, _, row, fraction, angle, weight = _angular_brackets(table, energy, cosine)
    n = int(energy.size)
    na, nr = ddcs.shape[1:]
    lower = xp.empty((nr, n), dtype=xp.float32)
    upper = xp.empty_like(lower)
    _kernel(xp, "gather", cells, False, False, False)(
        ((n * nr + 127) // 128,), (128,),
        (ddcs, row.astype(xp.int64, copy=False), angle.astype(xp.int64, copy=False),
         weight, lower, upper, np.int64(n), np.int32(na), np.int32(nr)),
    )  # fmt: skip
    stats["p0_gather_launches"] += 1
    return row, fraction, (lower, upper)


def launch_tile(xp, table, rows, photons, out, density, plasma, band, first, stats, plan):
    """Return False if no P0 experiment is eligible; caller runs baseline."""
    from ._brem_fp64_fused import _kernel as reference_kernel

    energy, length, cosine, start, end = rows
    grid, mu, node_scale = photons
    cells, _, mu32 = plan
    attenuation, extra = False, (start, end, mu, mu)
    if stats["p0_attenuation"]:
        attenuation, extra = _attenuation_inputs(xp, start, end, mu, mu32, stats)
    inv_t = stats["p0_inv_t"]
    if not (cells or attenuation or inv_t or stats["p0_control"]):
        stats["p0_baseline_tiles"] += 1
        return False
    row, fraction, values = _gather(xp, table, energy, cosine, first, plan, stats)
    nominal = xp.ascontiguousarray(table.nominal_reduced_energy, dtype=xp.float64)
    inv_dx = 1.0 / (nominal[1:] - nominal[:-1])
    inverse = xp.ascontiguousarray(1.0 / xp.maximum(energy * 1000.0, 1e-30)) if inv_t else energy

    def contiguous(a):
        return xp.ascontiguousarray(a, dtype=xp.float64)

    args = (
        contiguous(energy), contiguous(start), contiguous(end), mu, *values,
        contiguous(fraction), contiguous(table.top_reduced_energy[row]),
        contiguous(table.top_reduced_energy[row + 1]), nominal, inv_dx, node_scale,
        inverse, *extra, np.int64(energy.size), np.int32(grid.size),
        np.int32(start.shape[1]), np.int32(nominal.size), np.float64(table.table.atomic_number),
        np.float64(plasma), contiguous(length), grid, out, np.float64(density),
    )  # fmt: skip
    _launch_reduction(
        xp, args, energy, grid, band, out, cells, attenuation, inv_t, stats, reference_kernel
    )
    stats["p0_launches"] += 1
    if cells:
        stats["p0_cell_launches"] += 1
    if attenuation:
        stats["p0_attenuation_launches"] += 1
    if inv_t:
        stats["p0_inv_t_launches"] += 1
    return True


def _launch_reduction(
    xp, args, energy, grid, band, out, cells, attenuation, inv_t, stats, reference_kernel
):
    threads = stats["threads"]
    flags = (cells, attenuation, inv_t, stats["reciprocal"])
    if band is None:
        parts, count = stats["node_split"], int(grid.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        _kernel(xp, "spectrum", *flags)(
            (count, parts), (threads,), (*args, partial, np.int32(parts)),
            shared_mem=threads * 8,
        )  # fmt: skip
    else:
        q, active, ascending = band
        parts, count = min(stats["band_chunks"], max(1, int(active.size))), int(energy.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        _kernel(xp, "band", *flags)(
            ((count + threads - 1) // threads, parts), (threads,),
            (*args, partial, np.int32(parts), q, active, np.int32(active.size), np.int32(ascending)),
        )  # fmt: skip
    if parts > 1:
        reference_kernel(xp, "ordered_partials")(
            ((count + 255) // 256,), (256,), (partial, out, np.int64(count), np.int32(parts))
        )
        stats["reduce_launches"] += 1
