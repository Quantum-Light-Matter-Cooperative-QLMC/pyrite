"""Compound BremsLib scoring with one shared escape factor per cell (#1891).

Every element of one emitting composition sees the same row (incident energy,
direction, path endpoints), the same photon node and the same layer
attenuation and plasma energy, so escape transmission and dielectric
suppression are common to all elements of a ``(row, node)`` cell. The compound
kernels compute that factor once and loop elements only for the
element-specific DDCS, ``4 pi 1e-27 z^2 / k`` scale and number density.

Algebraically equal to the per-element fused route; only the floating-point
association of the element sum changes. Production ``auto`` and ``fp64``
dispatch use ``shared_each``, which keeps per-element zero support at extreme
escape depth; ``fp64_fused_trial(compound=...)`` selects any mode, and
``compound=None`` keeps the per-element reference. ``shared``/``shared_each``
compare sum-then-multiply with multiply-per-element-then-sum; ``generic`` is a bounded runtime element loop;
``split`` launches the compound kernel once per element (the per-element
control in this code generation) and the ``*_nofactor`` probes replace the
shared factor by one to attribute its cost (their values are not physical).
"""

from functools import lru_cache

import numpy as np

from ..._gpu_phases import phase
from . import _brem_cuda_p0 as p0
from ._brem_fp64_fused import ESCAPE_FLAGS, _node_scale, single_layer_paths

#: Trial values of ``fp64_fused_trial(compound=...)``.
COMPOUND_MODES = (
    "shared",
    "shared_each",
    "generic",
    "split",
    "split_nofactor",
    "shared_nofactor",
)
#: Specialized element counts; larger compositions keep the per-element route.
MAX_ELEMENTS = 4


def check_mode(mode, coefficients, mixed_cells, mixed_attenuation):
    """Validate compound variants at the owner of their supported layouts."""
    if coefficients and mode != "shared_each":
        raise ValueError("compound coefficients require compound='shared_each'")
    if mode is not None and (mode not in COMPOUND_MODES or mixed_cells or mixed_attenuation):
        raise ValueError("compound trial must be one of " + ", ".join(COMPOUND_MODES))


_COMPOUND = r"""
#ifndef COMPOUND_J
#define COMPOUND_J 2
#endif
// Element-stacked inputs: lower/upper are (J, nr, n) node-major, fraction and
// tip edges (J, n), node scales (J, ne), densities (J). One bracket serves
// every element: the caller proves the nominal grids identical.
#define COMPOUND_ARGS \
    const double* __restrict__ start, const double* __restrict__ end, \
    const double* __restrict__ mu, const float* __restrict__ start32, \
    const float* __restrict__ end32, const float* __restrict__ mu32, \
    const unsigned char* __restrict__ shallow, const double* __restrict__ lower, \
    const double* __restrict__ upper, const double* __restrict__ fraction, \
    const double* __restrict__ top_lo, const double* __restrict__ top_hi, \
    const unsigned char* __restrict__ coefficient_rows, \
    const double* __restrict__ intercept, const double* __restrict__ slope, \
    const double* __restrict__ nominal, const double* __restrict__ inv_dx, \
    const double* __restrict__ node_scale, const double* __restrict__ density, \
    const long long n, const int ne, const int nl, const int nr, const int nj, \
    const double plasma
#define COMPOUND_PASS start,end,mu,start32,end32,mu32,shallow,lower,upper,fraction, \
    top_lo,top_hi,coefficient_rows,intercept,slope,nominal,inv_dx,node_scale,density, \
    n,ne,nl,nr,nj,plasma
__device__ __forceinline__ double shared_factor(COMPOUND_ARGS, long long r, int e,
    double k, Row row, bool allow_dielectric=true) {
#ifdef COMPOUND_NO_FACTOR
    return 1.;
#else
    Quotient q = transmission(start,end,mu,start32,end32,mu32,shallow,nl,ne,r,e);
    if (plasma > 0.) {
        const double k2 = k*k;
#ifdef P0_DIELECTRIC
        if (allow_dielectric && shallow[e] && q.den == 1.) {
            const double ratio = admitted_dielectric(k2,row.s2);
            if (ratio > 0.) return q.num*ratio;
        }
#endif
        q.num *= k2;
        q.den *= k2+row.s2;
    }
    return q.den == 1. ? q.num : q.num/q.den;
#endif
}
// Sum over elements of (density_j 1e24 path) * DDCS_j * scale_j, times the
// shared factor. ``path`` is length * 1e-8 cm (spectrum) or 1 (band, which
// applies the row's path once after the node sum).
__device__ __forceinline__ double compound_cell(COMPOUND_ARGS, long long r, int e,
    double k, Row row, double path, int& hint, double q_weight=1., double track_weight=1.) {
    if (k <= 0. || k > row.tm) return 0.;
    const double x = fmin(1., k*row.inv_tm);
    const int lo = bracket_from(nominal,x,nr,hint);
    hint = lo;
    const double x0 = nominal[lo];
    const bool tip = lo == nr-2;
    const double mid = tip ? 0. : fmin(1.,fmax(0.,(x-x0)*inv_dx[lo]));
#ifdef COMPOUND_EACH
    const double factor = shared_factor(COMPOUND_PASS,r,e,k,row);
#endif
    double sum = 0.;
#ifdef COMPOUND_GENERIC
#pragma unroll 1
    for (int j = 0; j < nj; ++j) {
#else
#pragma unroll
    for (int j = 0; j < COMPOUND_J; ++j) {
#endif
        const long long jr = (long long)j*n+r;
#ifdef COMPOUND_COEFFICIENTS
        const long long i = ((long long)j*nr+lo)*n+r;
        const bool prepared = !tip && coefficient_rows[jr];
        double scaled;
        if (prepared) {
            // #1888 B14: admitted rows hold C_j and its interval slope.
            scaled = fmax(0., intercept[i] + fmax(0.,x-x0)*slope[i]);
        } else {
            double fa = mid, fb = mid;
            if (tip) {
                fa = fmin(1.,fmax(0.,(x-x0)/(top_lo[jr]-x0)));
                fb = fmin(1.,fmax(0.,(x-x0)/(top_hi[jr]-x0)));
            }
            const double a = lower[i] + fa*(lower[i+n]-lower[i]);
            const double b = upper[i] + fb*(upper[i+n]-upper[i]);
            scaled = a + fraction[jr]*(b-a);
        }
        double ds = scaled*node_scale[(long long)j*ne+e];
#else
        double fa = mid, fb = mid;
        if (tip) {
            fa = fmin(1.,fmax(0.,(x-x0)/(top_lo[jr]-x0)));
            fb = fmin(1.,fmax(0.,(x-x0)/(top_hi[jr]-x0)));
        }
        const long long i = ((long long)j*nr+lo)*n+r;
        const double a = lower[i] + fa*(lower[i+n]-lower[i]);
        const double b = upper[i] + fb*(upper[i+n]-upper[i]);
        const double ds = (a + fraction[jr]*(b-a))*node_scale[(long long)j*ne+e];
#endif
        const double weight = density[j]*1.e24*path;
#ifdef COMPOUND_EACH
#ifdef COMPOUND_COEFFICIENTS
        const double escaped = ds*factor;
        double contribution = weight*escaped;
        const double band_product = contribution*q_weight;
        const double final_product = band_product*track_weight;
        // Reassociation must not move any intermediate through underflow.
        // Keep a wide margin above DBL_MIN (and below overflow); band callers
        // include their later quadrature and path scales in this admission.
        if (prepared && !(ds >= 1.e-280 && ds <= 1.e280 &&
                          escaped >= 1.e-280 && escaped <= 1.e280 &&
                          contribution >= 1.e-280 && contribution <= 1.e280 &&
                          band_product >= 1.e-280 && band_product <= 1.e280 &&
                          final_product >= 1.e-280 && final_product <= 1.e280)) {
            const double a = lower[i] + mid*(lower[i+n]-lower[i]);
            const double b = upper[i] + mid*(upper[i+n]-upper[i]);
            ds = (a + fraction[jr]*(b-a))*node_scale[(long long)j*ne+e];
            contribution = weight*(ds*factor);
        }
#endif
#ifdef P0_DIELECTRIC
        // The shared approximate factor must preserve each element's
        // support, including the band weights applied after this cell.
        double chosen_factor = factor;
        const double dielectric_value = ds*factor;
        if (shallow[e] && ds != 0. &&
            (!dielectric_normal(dielectric_value) ||
             !dielectric_products_normal(weight*dielectric_value,q_weight,track_weight)))
            chosen_factor = shared_factor(COMPOUND_PASS,r,e,k,row,false);
        sum += weight*(ds*chosen_factor);
#else
        sum += weight*(ds*factor);
#endif
#else
        sum += weight*ds;
#endif
    }
#ifdef COMPOUND_EACH
    return sum;
#else
    // Exact zero needs no escape factor: it is finite, so the product is 0.
    if (sum == 0.) return 0.;
    const double factor = shared_factor(COMPOUND_PASS,r,e,k,row);
#ifdef P0_DIELECTRIC
    if (shallow[e] && !dielectric_products_normal(sum*factor,q_weight,track_weight))
        return sum*shared_factor(COMPOUND_PASS,r,e,k,row,false);
#endif
    return sum*factor;
#endif
}
extern "C" __global__ void compound_spectrum(COMPOUND_ARGS, const double* __restrict__ length,
    const double* __restrict__ grid, double* out, double* partial, const int split,
    const double* __restrict__ tms, const double* __restrict__ inv_tms,
    const double* __restrict__ s2s) {
    extern __shared__ double sums[];
    const int e = blockIdx.x, part = blockIdx.y, tid = threadIdx.x;
    const long long step = (long long)blockDim.x*split;
    double acc = 0.;
    for (long long r = (long long)part*blockDim.x+tid; r < n; r += step) {
        const Row row = {tms[r], inv_tms[r], s2s[r]};
        int hint = -1;
        acc += compound_cell(COMPOUND_PASS,r,e,grid[e],row,length[r]*1.e-8,hint);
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
extern "C" __global__ void compound_band(COMPOUND_ARGS, const double* __restrict__ t,
    const double* __restrict__ length, const double* __restrict__ grid, double* out,
    double* partial, const int chunks, const double* __restrict__ q,
    const int* __restrict__ active, const int na, const int ascending) {
    const long long r = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (r >= n) return;
    const Row row = row_values(t[r], plasma);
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
        acc += compound_cell(COMPOUND_PASS,r,e,grid[e],row,1.,hint,q[e],length[r]*1.e-8)*q[e];
    }
    if (chunks == 1) out[r] += (length[r]*1.e-8)*acc;
    else partial[(long long)c*n+r] = (length[r]*1.e-8)*acc;
}
"""


@lru_cache(maxsize=64)
def _kernel(
    xp, name, elements, attenuation, mode, escape="general", dielectric=False, coefficients=False
):
    options = [f"-DCOMPOUND_J={int(elements)}"]
    options += ["-DP0_ATTENUATION"] if attenuation else []
    options += ["-DP0_DIELECTRIC"] if dielectric else []
    options += ["-DCOMPOUND_COEFFICIENTS"] if coefficients else []
    options += ["-DCOMPOUND_EACH"] if mode == "shared_each" else []
    options += ["-DCOMPOUND_GENERIC"] if mode == "generic" else []
    options += ["-DCOMPOUND_NO_FACTOR"] if mode.endswith("_nofactor") else []
    # Escape geometry (#1892): the shared factor reads p0's transmission().
    options += ESCAPE_FLAGS[escape]
    return xp.RawKernel(p0._SOURCE + _COMPOUND, name, options=tuple(options))


def refusal(comp, staged, stats):
    """Why ``comp`` stays on the per-element route under the trial, or None."""
    mode = stats["compound"]
    if not stats["reciprocal"] or stats["mixed_cells"] or stats["mixed_attenuation"]:
        return "unsupported_variant"
    split = mode.startswith("split")
    if not (1 if split else 2) <= len(comp) <= MAX_ELEMENTS:
        return "element_count"
    grids = [np.asarray(staged[element].table.nominal_reduced_energy) for element, _ in comp]
    if not all(np.array_equal(grids[0], grid) for grid in grids[1:]):
        return "nominal_grid_mismatch"
    return None


def try_score(xp, comp, staged, rows, photons, out, plasma, band, stats, escape="general"):
    """Score ``comp`` into ``out`` on the compound kernel; False keeps the per-element route.

    ``escape`` is the call's proven escape geometry (#1892).
    """
    reason = refusal(comp, staged, stats)
    if reason is not None:
        refusals = stats["compound_refusals"]
        refusals[reason] = refusals.get(reason, 0) + 1
        return False
    grid, mu = photons
    split = stats["compound"].startswith("split")
    groups = [[item] for item in comp] if split else [list(comp)]
    attenuation = bool(stats["p0_attenuation"])
    mu32 = p0.prepare_element(xp, None, mu, stats).mu32 if attenuation else None
    for group in groups:
        with phase("brems.element_prep"):
            scale = xp.stack(
                [_node_scale(xp, grid, float(staged[e].table.atomic_number)) for e, _ in group]
            )
            density = xp.asarray([float(value) for _, value in group], dtype=xp.float64)
        for first in range(0, rows[0].size, stats["row_tile"]):
            tile = tuple(a[first : first + stats["row_tile"]] for a in rows)
            target = out if band is None else out[first : first + tile[0].size]
            with phase("brems.row_tile"):
                _launch_tile(
                    xp, group, staged, tile, (grid, mu, mu32, scale, density), target, plasma,
                    band, first, stats, escape,
                )  # fmt: skip
            stats["escape_geometry"][escape] += 1
            stats["launches"] += 1
            stats["spectrum_launches" if band is None else "band_launches"] += 1
            stats["compound_launches"] += 1
            stats["compound_elements"] += len(group)
            stats["scored_rows"] += int(tile[0].size)
    return True


def _stack_states(xp, group, staged, energy, cosine, first, inv_dx, stats):
    from .brem_bremslib import bremslib_segment_state

    n = int(energy.size)
    nr = int(staged[group[0][0]].nominal_reduced_energy.size)
    lower = xp.empty((len(group), nr, n), dtype=xp.float64)
    upper = xp.empty_like(lower)
    edges = xp.empty((3, len(group), n), dtype=xp.float64)
    # The control kernel never reads this argument; reuse a live allocation.
    admitted = (
        xp.empty((len(group), n), dtype=xp.uint8) if stats["compound_coefficients"] else edges
    )
    intercept = xp.empty_like(lower) if stats["compound_coefficients"] else lower
    slope = xp.empty_like(upper) if stats["compound_coefficients"] else upper
    for j, (element, _) in enumerate(group):
        table = staged[element]
        with phase("brems.row_tile.angular_gather"):
            state = bremslib_segment_state(table, energy, cosine, bracket_slot=first)
        lower[j] = state.lower_values.T
        upper[j] = state.upper_values.T
        if stats["compound_coefficients"]:
            from ._brem_compound_coefficients import prepare_into

            with phase("brems.compound.prepare_coefficients"):
                prepare_into(xp, state, inv_dx, intercept[j], slope[j], admitted[j])
            stats["compound_coefficient_launches"] += 1
            stats["compound_coefficient_total_rows"] += n
            stats["compound_coefficient_rows"] += xp.count_nonzero(admitted[j])
        edges[0, j] = state.energy_fraction
        edges[1, j] = table.top_reduced_energy[state.lower_row]
        edges[2, j] = table.top_reduced_energy[state.lower_row + 1]
    return lower, upper, edges, admitted, intercept, slope


def _launch_tile(xp, group, staged, rows, photons, out, plasma, band, first, stats, escape):
    from ._brem_fp64_fused import _kernel as reference_kernel
    from ._brem_fp64_fused import row_invariants

    energy, length, cosine, start, end = rows
    grid, mu, mu32, scale, density = photons
    nominal = xp.ascontiguousarray(staged[group[0][0]].nominal_reduced_energy, xp.float64)
    inv_dx = 1.0 / (nominal[1:] - nominal[:-1])
    lower, upper, edges, admitted, intercept, slope = _stack_states(
        xp, group, staged, energy, cosine, first, inv_dx, stats
    )
    start = xp.ascontiguousarray(start, dtype=xp.float64)
    end = xp.ascontiguousarray(end, dtype=xp.float64)
    # Single layer (#1892): stage (min(L0, L1), |L1 - L0|); admission still
    # bounds the original endpoints.
    staged_paths = single_layer_paths(xp, start, end) if escape == "single" else None
    attenuation, extra = False, (*(staged_paths or (start, end)), mu, mu)
    if stats["p0_attenuation"]:
        # One depth admission per tile, shared by every element.
        with phase("brems.p0.depth_admission"):
            attenuation, extra = p0._attenuation_inputs(
                xp, start, end, mu, mu32, stats, staged_paths
            )
    if staged_paths is not None:
        start, end = staged_paths
    n = int(energy.size)
    args = (
        start, end, mu, *extra, lower, upper, edges[0], edges[1], edges[2],
        admitted, intercept, slope,
        nominal, inv_dx, scale, density, np.int64(n), np.int32(grid.size),
        np.int32(start.shape[1]), np.int32(nominal.size), np.int32(len(group)),
        np.float64(plasma),
    )  # fmt: skip
    mode, threads = stats["compound"], stats["threads"]
    dielectric = bool(
        attenuation and stats["p0_dielectric"] and plasma > 0.0 and not mode.endswith("_nofactor")
    )
    key = ":".join(("spectrum" if band is None else "band", mode, str(len(group)),
                    str(int(attenuation)), escape))  # fmt: skip
    if dielectric:
        key += ":dielectric"
        stats["p0_dielectric_launches"] += 1
    coefficients = stats["compound_coefficients"]
    if coefficients:
        key += ":coefficients"
    variants = stats["compound_kernel_variants"]
    variants[key] = variants.get(key, 0) + 1
    length = xp.ascontiguousarray(length, dtype=xp.float64)
    if band is None:
        parts, count = stats["node_split"], int(grid.size)
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        tms, inv_tms, s2s, _ = row_invariants(xp, energy, length, plasma, 0.0)
        with phase("brems.fused_kernel", kernel="compound_spectrum"):
            _kernel(
                xp, "compound_spectrum", len(group), attenuation, mode, escape, dielectric, coefficients
            )(
                (count, parts), (threads,),
                (*args, length, grid, out, partial, np.int32(parts), tms, inv_tms, s2s),
                shared_mem=threads * 8,
            )  # fmt: skip
    else:
        q, active, ascending = band
        parts, count = min(stats["band_chunks"], max(1, int(active.size))), n
        partial = xp.empty(parts * count if parts > 1 else 1, dtype=xp.float64)
        t = xp.ascontiguousarray(energy, dtype=xp.float64)
        with phase("brems.fused_kernel", kernel="compound_band"):
            _kernel(
                xp, "compound_band", len(group), attenuation, mode, escape, dielectric, coefficients
            )(
                ((count + threads - 1) // threads, parts), (threads,),
                (*args, t, length, grid, out, partial, np.int32(parts), q, active,
                 np.int32(active.size), np.int32(ascending)),
            )  # fmt: skip
    if parts > 1:
        with phase("brems.partial_reduce", kernel="ordered_partials"):
            reference_kernel(xp, "ordered_partials")(
                ((count + 255) // 256,), (256,), (partial, out, np.int64(count), np.int32(parts))
            )
        stats["reduce_launches"] += 1
