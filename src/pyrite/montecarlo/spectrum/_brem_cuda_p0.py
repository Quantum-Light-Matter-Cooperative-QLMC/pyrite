"""CUDA-only precision-specialized BremsLib trials (not production dispatch).

Keep kinematic decisions, bracket searches, physical units and reductions in
binary64. Stage scaled DDCS and eligible optical-depth operands separately.
"""

from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

from ..._gpu_phases import phase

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
// FP32 interpolation weights (1-f, f). Round the complement independently in
// FP64, including near the upper endpoint: 1-(float)f can erase the smaller
// weight. #1635: convert each FP64 fraction once per cell (fa, fb) or once
// per row (fraction[r]) and reuse it, so the FP64 pipe sees no repeated
// F2F/DADD work inside blend().
struct Weights { float g, f; };
__device__ __forceinline__ Weights weights(double f) { return {(float)(1. - f), (float)f}; }
__device__ __forceinline__ Blend blend(Blend a, Blend b, Weights w) {
    return a * (Blend)w.g + b * (Blend)w.f;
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
    const Weights w = weights(f);
    lower[i] = blend(ddcs[j], ddcs[j + nr], w);
    upper[i] = blend(ddcs[u], ddcs[u + nr], w);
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
// Forward walk for ascending band nodes; equals bracket() (#1633).
__device__ __forceinline__ int bracket_from(const double* nominal, double x, int nr, int lo) {
    if (lo < 0) return bracket(nominal,x,nr);
    while (lo < nr-2 && nominal[lo+1] <= x) ++lo;
    return lo;
}
#ifdef P0_CHAIN
__device__ __forceinline__ Blend interp(const Cell* v, long long i, long long n, Weights w) {
    return blend(v[i], v[i+n], w);
}
#else
__device__ __forceinline__ Blend interp(const Cell* v, long long i, long long n, double f) {
    const double a = v[i], b = v[i+n];
    return a + f * (b - a);
}
#endif
struct Quotient { double num, den; };
__device__ __forceinline__ Quotient transmission(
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
        return {(double)(expf(-fminf(a,b))*ratio), 1.};
    }
#endif
    double a = start[r*nl] * mu[e], b = end[r*nl] * mu[e];
    for (int l = 1; l < nl; ++l) {
        const double m = mu[(long long)l*ne+e];
        a += start[r*nl+l]*m;
        b += end[r*nl+l]*m;
    }
    // Same quotient form as the production escape factor (#1633).
    const double d = fabs(b-a), attenuated = exp(-fmin(a,b));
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
    const double* R mu, const Cell* R lower, const Cell* R upper, \
    const double* R fraction, const double* R top_lo, const double* R top_hi, \
    const double* R nominal, const double* R inv_dx, const double* R node_scale, \
    const float* R start32, const float* R end32, \
    const float* R mu32, const unsigned char* R shallow, \
    long long n, int ne, int nl, int nr, double z, double plasma
#define CELL_PASS t,start,end,mu,lower,upper,fraction,top_lo,top_hi,nominal, \
    inv_dx,node_scale,start32,end32,mu32,shallow,n,ne,nl,nr,z,plasma
// ``row`` holds the row invariants (#1633): band computes them per thread,
// spectrum reads the reference row_invariants arrays. ``w`` holds FP32
// weights of fraction[r]; only the chain build reads it. The exact cutoff
// k > tm matches the reference; P0_INV_T is now the reciprocal route.
__device__ __forceinline__ double cell(CELL_ARGS, long long r, int e, double k,
    Row row, Weights w, int& hint) {
    if (k <= 0. || k > row.tm) return 0.;
#if defined(P0_FIXED_RECIP) || defined(P0_INV_T)
    const double x = fmin(1., k*row.inv_tm);
#else
    const double x = fmin(1., k/row.tm);
#endif
    const int lo = bracket_from(nominal,x,nr,hint);
    hint = lo;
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
#ifdef P0_CHAIN
    const Weights wa = weights(fa);
    const Weights wb = lo == nr-2 ? weights(fb) : wa;
    const Blend a = interp(lower,i,n,wa), b = interp(upper,i,n,wb);
    const double scaled = (double)blend(a,b,w);
#else
    const Blend a = interp(lower,i,n,fa), b = interp(upper,i,n,fb);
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
        q.num *= k2;
        q.den *= k2+row.s2;
    }
    return ds*(q.den == 1. ? q.num : q.num/q.den);
}
extern "C" __global__ void spectrum(CELL_ARGS, const double* length,
    const double* grid, double* out, double density, double* partial, int split,
    const double* R tms, const double* R inv_tms, const double* R s2s,
    const double* R track, const float* R row_g, const float* R row_f) {
    extern __shared__ double sums[];
    const int e = blockIdx.x, part = blockIdx.y, tid = threadIdx.x;
    const long long step = (long long)blockDim.x*split;
    double acc = 0.;
    for (long long r = (long long)part*blockDim.x+tid; r < n; r += step) {
#ifdef P0_CHAIN
        const Weights w = {row_g[r], row_f[r]};
#else
        const Weights w = {0.f, 0.f};
#endif
        const Row row = {tms[r], inv_tms[r], s2s[r]};
        int hint = -1;
        acc += track[r]*cell(CELL_PASS,r,e,grid[e],row,w,hint);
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
    const Row row = row_values(t[r], plasma);
#ifdef P0_CHAIN
    const Weights w = weights(fraction[r]);
#else
    const Weights w = {0.f, 0.f};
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
        acc += cell(CELL_PASS,r,e,grid[e],row,w,hint)*q[e];
    }
    // Same track factor expression as the reference row_invariants kernel.
    if (chunks == 1) out[r] += (density*1.e24*(length[r]*1.e-8))*acc;
    else partial[(long long)c*n+r] = (density*1.e24*(length[r]*1.e-8))*acc;
}
"""


@lru_cache(maxsize=32)
def _kernel(xp, name, cells, attenuation, inv_t, reciprocal, restrict=False):
    options = tuple(
        flag
        for enabled, flag in (
            (cells != 0, "-DP0_CELLS"),
            (cells == 2, "-DP0_CHAIN"),
            (attenuation, "-DP0_ATTENUATION"),
            (inv_t, "-DP0_INV_T"),
            (reciprocal, "-DP0_FIXED_RECIP"),
            (restrict, "-DP0_RESTRICT"),
        )
        if enabled
    )
    return xp.RawKernel(_SOURCE, name, options=options)


def enabled(stats):
    return bool(
        stats["p0_cells"] or stats["p0_attenuation"] or stats["p0_inv_t"] or stats["p0_control"]
    )


class _ElementPlan(NamedTuple):
    cells: int
    ddcs: Any
    mu32: Any
    eligible: Any


def _corner_extrema(xp, values):
    """Extrema over the eight corners of each T/theta/k interpolation cell."""
    lo = xp.minimum(values[:-1], values[1:])
    hi = xp.maximum(values[:-1], values[1:])
    lo = xp.minimum(lo[:, :-1], lo[:, 1:])
    hi = xp.maximum(hi[:, :-1], hi[:, 1:])
    return xp.minimum(lo[..., :-1], lo[..., 1:]), xp.maximum(hi[..., :-1], hi[..., 1:])


def _stage_cells(xp, source):
    """Qualify local stencils, not a whole element's table.

    Exact all-zero cells are safe. A zero/positive transition, unsafe cast,
    or very ill-conditioned subtraction is not: those rows use reference
    interpolation, including at the reduced-energy endpoints. Bound the
    positive values away from FP32 under/overflow and screen roundtrip error.
    """
    zero = source == 0
    positive = xp.isfinite(source) & (source > 0)
    in_range = positive & (source >= 1e-30) & (source <= 1e30)
    rounded = xp.ascontiguousarray(xp.where(in_range, source, 0), dtype=xp.float32)
    delta = xp.abs(rounded.astype(xp.float64) - xp.where(in_range, source, 0))
    accurate = delta <= 1e-7 * xp.where(in_range, source, 0)
    valid = zero | (in_range & accurate)
    # A negative sentinel prevents invalid entries (including NaN) from
    # qualifying, even if the float staging replaced them by zero.
    lo, hi = _corner_extrema(xp, xp.where(valid, source, -1.0))
    all_zero = (lo == 0) & (hi == 0)
    well_conditioned = (lo > 0) & (hi <= 1e8 * lo)
    safe = all_zero | well_conditioned
    eligible = xp.all(safe, axis=-1)
    relative = delta / xp.where(in_range, source, 1.0)
    counts = xp.stack(
        (
            xp.count_nonzero(zero),
            xp.count_nonzero(positive & (source < 1e-30)),
            xp.count_nonzero(positive & (source > 1e30)),
            xp.count_nonzero(~(zero | positive)),
            xp.count_nonzero(in_range & ~accurate),
            xp.count_nonzero(all_zero),
            xp.count_nonzero((lo == 0) & (hi > 0)),
            xp.count_nonzero((lo > 0) & ~well_conditioned),
            xp.count_nonzero(safe),
            xp.count_nonzero(eligible),
        )
    ).tolist()
    names = (
        "zero_entries",
        "tiny_entries",
        "large_entries",
        "invalid_entries",
        "rounding_refusals",
        "zero_intervals",
        "mixed_zero_intervals",
        "ill_conditioned_intervals",
        "eligible_intervals",
        "eligible_stencils",
    )
    diagnostics: dict[str, int | float] = dict(zip(names, map(int, counts), strict=True))
    diagnostics.update(
        entries=int(source.size),
        intervals=int(safe.size),
        stencils=int(eligible.size),
        max_in_range_roundtrip_relative=float(relative.max()),
    )
    return rounded, eligible, diagnostics


def prepare_element(xp, table, mu, stats):
    """Stage once per element per scorer invocation; never cache user arrays."""
    if xp.cuda.runtime.is_hip:
        raise ValueError("P0 precision trials are CUDA-only")
    cells = stats["p0_cells"]
    ddcs = eligible = None
    if cells:
        with phase("brems.p0.stage_cells"):
            ddcs, eligible, diagnostics = _stage_cells(xp, table.scaled_ddcs_mb_sr)
        diagnostics["atomic_number"] = int(table.table.atomic_number)
        stats["p0_table_diagnostics"].append(diagnostics)
        count = diagnostics["eligible_stencils"]
        if not count:
            stats["p0_table_refusals"] += 1
            cells, ddcs, eligible = 0, None, None
        else:
            stats["p0_staged_bytes"] += int(ddcs.nbytes)
            if count == diagnostics["stencils"]:
                eligible = None  # no per-tile lookup needed
    mu32 = None
    if stats["p0_attenuation"] and mu.shape[0] <= 8:
        if _representable(xp, mu):
            mu32 = xp.ascontiguousarray(mu, dtype=xp.float32)
    return _ElementPlan(cells, ddcs, mu32, eligible)


def _representable(xp, a):
    # A tiny factor times a large factor could otherwise lose finite depth.
    return bool(xp.all((a == 0) | ((a >= 1e-30) & (a <= 1e30))))


def _attenuation_inputs(xp, start, end, mu, mu32, stats):
    """Conservative upper bound across both endpoints, separately per node.

    Nonnegative contractions with at most eight terms and the default depth limit of 16
    have margin for the 1e-5 relative transmission screen. Larger trial
    limits require separate numerical qualification. Cancellation in
    the depth difference is handled by the small-d polynomial, not division.
    """
    dummy = (start, end, mu, mu)
    stats["p0_attenuation_total_nodes"] += int(mu.shape[1])
    if mu32 is None or not (_representable(xp, start) and _representable(xp, end)):
        stats["p0_attenuation_refused_tiles"] += 1
        return False, dummy
    maximum = xp.maximum(start.max(axis=0), end.max(axis=0))
    bound = xp.sum(maximum[:, None] * mu, axis=0)
    shallow = xp.ascontiguousarray(bound <= stats["p0_depth_limit"], dtype=xp.uint8)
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

    cells, ddcs = plan.cells, plan.ddcs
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


def _launch_subset(
    xp, indices, table, rows, photons, out, density, plasma, band, first, stats, plan
):
    from ._brem_fp64_fused import _launch_tile as reference_tile

    subset = tuple(a[indices] for a in rows)
    # For band scoring retain the previous elements' accumulated values and
    # scatter back to their original row positions before ordered_bincount.
    target = out if band is None else out[indices]
    if not _launch_group(
        xp, table, subset, photons, target, density, plasma, band, first, stats, plan
    ):
        reference_tile(xp, table, subset, photons, target, density, plasma, band, first, stats)
    if band is not None:
        out[indices] = target


def launch_tile(xp, table, rows, photons, out, density, plasma, band, first, stats, plan):
    """Split exceptional rows before scoring; untouched stencils stay FP32.

    Spectrum sums good then exceptional rows, deterministically. Band
    scoring scatters the disjoint groups back to original row order.
    """
    from .brem_bremslib import _angular_brackets

    size = int(rows[0].size)
    if not stats["p0_cells"]:
        return _launch_group(
            xp, table, rows, photons, out, density, plasma, band, first, stats, plan
        )
    count = size if plan.cells else 0
    good = None
    if plan.eligible is not None:
        _, _, row, _, angle, _ = _angular_brackets(table, rows[0], rows[2])
        good = plan.eligible[row, angle]
        count = int(xp.count_nonzero(good))
    stats["p0_cell_rows"] += count
    stats["p0_exception_rows"] += size - count
    if count == size:
        return _launch_group(
            xp, table, rows, photons, out, density, plasma, band, first, stats, plan
        )
    fallback = plan._replace(cells=0, ddcs=None, eligible=None)
    if not count:
        return _launch_group(
            xp, table, rows, photons, out, density, plasma, band, first, stats, fallback
        )
    assert good is not None
    stats["p0_split_tiles"] += 1
    _launch_subset(
        xp,
        xp.flatnonzero(good),
        table,
        rows,
        photons,
        out,
        density,
        plasma,
        band,
        first,
        stats,
        plan,
    )
    _launch_subset(
        xp,
        xp.flatnonzero(~good),
        table,
        rows,
        photons,
        out,
        density,
        plasma,
        band,
        first,
        stats,
        fallback,
    )
    return True


def _launch_group(xp, table, rows, photons, out, density, plasma, band, first, stats, plan):
    """Score a homogeneous group with no per-cell DDCS precision test."""
    from ._brem_fp64_fused import _kernel as reference_kernel

    energy, length, cosine, start, end = rows
    grid, mu, node_scale = photons
    cells, mu32 = plan.cells, plan.mu32
    attenuation, extra = False, (start, end, mu, mu)
    if stats["p0_attenuation"]:
        with phase("brems.p0.depth_admission"):
            attenuation, extra = _attenuation_inputs(xp, start, end, mu, mu32, stats)
    inv_t = stats["p0_inv_t"]
    if not (cells or attenuation or inv_t or stats["p0_control"] or stats["p0_restrict"]):
        stats["p0_baseline_tiles"] += 1
        return False
    with phase("brems.row_tile.angular_gather", kernel="gather" if plan.cells else None):
        row, fraction, values = _gather(xp, table, energy, cosine, first, plan, stats)
    nominal = xp.ascontiguousarray(table.nominal_reduced_energy, dtype=xp.float64)
    inv_dx = 1.0 / (nominal[1:] - nominal[:-1])

    def contiguous(a):
        return xp.ascontiguousarray(a, dtype=xp.float64)

    args = (
        contiguous(energy), contiguous(start), contiguous(end), mu, *values,
        contiguous(fraction), contiguous(table.top_reduced_energy[row]),
        contiguous(table.top_reduced_energy[row + 1]), nominal, inv_dx, node_scale,
        *extra, np.int64(energy.size), np.int32(grid.size),
        np.int32(start.shape[1]), np.int32(nominal.size), np.float64(table.table.atomic_number),
        np.float64(plasma), contiguous(length), grid, out, np.float64(density),
    )  # fmt: skip
    row_args = (
        () if band is not None else _spectrum_rows(xp, rows, fraction, plasma, density, cells)
    )
    _launch_reduction(
        xp,
        args,
        row_args,
        energy,
        grid,
        band,
        out,
        cells,
        attenuation,
        inv_t,
        stats,
        reference_kernel,
    )
    stats["p0_launches"] += 1
    if cells:
        stats["p0_cell_launches"] += 1
    if attenuation:
        stats["p0_attenuation_launches"] += 1
    if inv_t:
        stats["p0_inv_t_launches"] += 1
    return True


def _spectrum_rows(xp, rows, fraction, plasma, density, cells):
    """Per-row spectrum operands: T invariants (#1633), FP32 chain weights (#1635)."""
    from ._brem_fp64_fused import row_invariants

    invariants = row_invariants(xp, rows[0], rows[1], plasma, density)
    if cells != 2:
        placeholder = xp.empty(1, dtype=xp.float32)
        return *invariants, placeholder, placeholder
    # Same roundings as the device weights(): FP64 complement, then RN to FP32.
    fraction = xp.ascontiguousarray(fraction, dtype=xp.float64)
    return *invariants, (1.0 - fraction).astype(xp.float32), fraction.astype(xp.float32)


def _launch_reduction(
    xp, args, rows, energy, grid, band, out, cells, attenuation, inv_t, stats, reference_kernel
):
    threads = stats["threads"]
    flags = (cells, attenuation, inv_t, stats["reciprocal"], stats["p0_restrict"])
    name = "spectrum" if band is None else "band"
    key = ":".join((name, *(str(int(flag)) for flag in flags)))
    variants = stats["p0_kernel_variants"]
    variants[key] = variants.get(key, 0) + 1
    if band is None:
        parts, count = stats["node_split"], int(grid.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        with phase("brems.fused_kernel", kernel="spectrum"):
            _kernel(xp, "spectrum", *flags)(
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
