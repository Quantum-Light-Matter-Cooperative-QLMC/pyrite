"""CUDA/HIP kernels for the experimental absorption envelope (#1939).

Only nonnegative sums are atomic. Their rounding is padded by the caller.
Compilation deliberately ignores the scorer's fast-math policy.

Validation: absorption-pruning-escape-bound
"""

from functools import cache

import numpy as np

_SOURCE = r"""
#ifdef __CUDACC_RTC__
// NVRTC provides device math intrinsics without host headers.
#ifndef INFINITY
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
#endif
#else
#include <math.h>
#endif

__device__ double transmission_upper(double depth) {
    const double x = fmin(depth, 700.0);
    const double ln2_hi = 0x1.62e42fefa39f0p-1;
    const int n = (int)ceil(x / ln2_hi);
    const double r = fmax(0.0, nextafter(nextafter(n * ln2_hi, INFINITY) - x, INFINITY));
    if (!(r <= 1.0)) return INFINITY;
    double term = 1.0, sum = 1.0;
    for (int j = 1; j <= 16; ++j) {
        term = nextafter(nextafter(term * r, INFINITY) / j, INFINITY);
        sum = nextafter(sum + term, INFINITY);
    }
    // e^r Taylor remainder <= 3/17! < 8.5e-15 for 0 <= r <= 1.
    return ldexp(nextafter(sum + 8.5e-15, INFINITY), -n);
}

extern "C" __global__ void certificate_axes(
    const double* logs, const double* angles, const double* inner,
    const double* top, const double* nominal, const int rows,
    const int n_angles, const int knots, int* invalid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = true;
    if (i < rows) {
        valid = isfinite(logs[i]) && (i == 0 || logs[i] > logs[i - 1]) &&
            isfinite(top[i]) && top[i] > inner[knots - 3] && top[i] <= 1.0;
    }
    if (i < n_angles) valid = valid && isfinite(angles[i]) &&
        (i == 0 || angles[i] > angles[i - 1]);
    if (i < knots) valid = valid && isfinite(nominal[i]) &&
        (i == 0 || nominal[i] > nominal[i - 1]);
    if (i < knots - 2) valid = valid && inner[i] == nominal[i + 1];
    if (i == 0) valid = valid && nominal[0] == 0.0 && nominal[knots - 1] == 1.0;
    if (!valid) atomicExch(invalid, 1);
}

extern "C" __global__ void certificate_corners(
    const double* values, const int rows, const int angles, const int knots,
    const int row_group, const int angle_group, const int angle_groups,
    const int cells, double* corners, int* invalid) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells * knots) return;
    const int c = i / knots, k = i % knots;
    const int r0 = (c / angle_groups) * row_group;
    const int a0 = (c % angle_groups) * angle_group;
    double bound = 0.0;
    for (int r = r0; r <= r0 + row_group && r < rows; ++r) {
        for (int a = a0; a <= a0 + angle_group && a < angles; ++a) {
            const double v = values[((long long)r * angles + a) * knots + k];
            if (!(isfinite(v) && v >= 0.0)) atomicExch(invalid, 1);
            bound = fmax(bound, v);
        }
    }
    corners[i] = bound;
}

extern "C" __global__ void certificate_ranges(
    const double* corners, const int cells, const int knots, double* maxima) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cells * knots) return;
    const int c = i / knots, lo = i % knots;
    double bound = 0.0;
    for (int hi = lo; hi < knots; ++hi) {
        bound = fmax(bound, corners[c * knots + hi]);
        maxima[((long long)c * knots + lo) * knots + hi] = bound;
    }
}

__device__ void positive_min(double* address, double value) {
    atomicMin((unsigned long long*)address, __double_as_longlong(value));
}
__device__ void positive_max(double* address, double value) {
    atomicMax((unsigned long long*)address, __double_as_longlong(value));
}

extern "C" __global__ void certificate_histogram(
    const double* energy, const double* cosine, const double* length,
    const bool* keep, const double* depth, const long long* row,
    const long long* angle, const long long count, const int row_group,
    const int angle_group, const int angle_groups, const int cells,
    const double depth_divisor, double* weight, double* t_min, double* t_max,
    int* invalid) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count || keep[p]) return;
    const double t = energy[p] * 1000.0, w = length[p], d = depth[p];
    const long long c = (row[p] / row_group) * angle_groups + angle[p] / angle_group;
    // Normal reciprocal domain; subnormal 1/T needs wider interval arithmetic.
    if (!(isfinite(t) && t >= 1e-30 && t <= 0x1p1022 && isfinite(w) && w >= 0.0 &&
          isfinite(d) && d >= 0.0 && isfinite(cosine[p]) && c >= 0 && c < cells)) {
        atomicExch(invalid, 1);
        return;
    }
    if (w == 0.0) return;
    const double lower = fmax(0.0, nextafter(d / depth_divisor, -INFINITY));
    // Cap deep attenuation to avoid an exactly zero certificate by underflow.
    const double weighted = nextafter(w * transmission_upper(lower), INFINITY);
    if (!isfinite(weighted)) { atomicExch(invalid, 1); return; }
    atomicAdd(weight + c, weighted);
    positive_min(t_min + c, nextafter(t, 0.0));
    positive_max(t_max + c, nextafter(t, INFINITY));
}

__device__ int right_index(const double* inner, int n, double value) {
    int first = 0, last = n;
    while (first < last) {
        const int mid = first + (last - first) / 2;
        if (value < inner[mid]) last = mid; else first = mid + 1;
    }
    return first;
}

extern "C" __global__ void certificate_envelope(
    const double* maxima, const double* inner, const double* weight,
    const double* t_min, const double* t_max, const int* invalid,
    const double* photon, const int nodes, const int cells, const int knots,
    const double padding, const double scale, const int normalize,
    const int accumulate, double* output) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nodes) return;
    const double e = photon[k];
    if (*invalid || !(isfinite(e) && e > 0.0)) { output[k] = INFINITY; return; }
    double sum = 0.0;
    for (int c = 0; c < cells; ++c) {
        const double w = weight[c];
        if (w == 0.0 || e > t_max[c]) continue;
        // Adjacent-knot padding encloses both division and reciprocal products.
        int lo = right_index(inner, knots - 2, nextafter(e / t_max[c], 0.0));
        int hi = right_index(inner, knots - 2, nextafter(e / t_min[c], INFINITY)) + 1;
        lo = lo > 0 ? lo - 1 : 0;
        hi = hi + 1 < knots ? hi + 1 : knots - 1;
        const double bound = maxima[((long long)c * knots + lo) * knots + hi];
        if (bound > 0.0) sum += nextafter(w * bound, INFINITY);
    }
    double value = sum == 0.0 ? 0.0 : nextafter(sum * padding, INFINITY);
    if (normalize) {
        value = value > 0.0 && scale > 0.0 ?
            nextafter(nextafter(value * scale, INFINITY) / e, INFINITY) : 0.0;
    }
    if (accumulate) value += output[k];
    output[k] = value > 0.0 ? nextafter(value, INFINITY) : value;
}
"""


@cache
def _kernels(device_id):
    import cupy as cp

    from ..._backend import exact_rawkernel_options

    names = (
        "certificate_histogram",
        "certificate_envelope",
        "certificate_corners",
        "certificate_ranges",
        "certificate_axes",
    )
    module = cp.RawModule(code=_SOURCE, options=exact_rawkernel_options(cp), name_expressions=names)
    return tuple(module.get_function(name) for name in names)


def device_table(values, coarsen, axes, xp):
    """Build from the staged device snapshot, never its mutable host parent."""
    _, _, corners_kernel, ranges_kernel, validate = _kernels(int(xp.cuda.Device().id))
    rows, angles, knots = values.shape
    angle_groups = (angles - 2) // coarsen[1] + 1
    cells = ((rows - 2) // coarsen[0] + 1) * angle_groups
    corners = xp.empty((cells, knots), dtype=xp.float64)
    maxima = xp.zeros((cells, knots, knots), dtype=xp.float64)
    invalid = xp.zeros(1, dtype=xp.int32)
    validate(
        ((max(rows, angles, knots) + 127) // 128,), (128,),
        (*(xp.ascontiguousarray(a) for a in axes), np.int32(rows), np.int32(angles),
         np.int32(knots), invalid),
    )  # fmt: skip
    launch = ((cells * knots + 127) // 128,)
    corners_kernel(
        launch, (128,),
        (values, np.int32(rows), np.int32(angles), np.int32(knots),
         np.int32(coarsen[0]), np.int32(coarsen[1]), np.int32(angle_groups),
         np.int32(cells), corners, invalid),
    )  # fmt: skip
    ranges_kernel(launch, (128,), (corners, np.int32(cells), np.int32(knots), maxima))
    return maxima, invalid


def device_envelope(
    table, energy, cosine, length, keep, depth, row, angle, grid, guards, xp, scale=None, out=None
):
    """Two launches after the scorer's brackets; no readback or host decisions."""
    histogram, evaluate, _, _, _ = _kernels(int(xp.cuda.Device().id))
    count = int(energy.size)
    cells, knots = table.maxima.shape[:2]
    weight = xp.zeros(cells, dtype=xp.float64)
    t_min = xp.full(cells, xp.inf, dtype=xp.float64)
    t_max = xp.zeros(cells, dtype=xp.float64)
    invalid = table.invalid.copy()
    output = xp.empty(grid.size, dtype=xp.float64) if out is None else out
    depth_divisor, padding = guards
    if count:
        histogram(
            ((count + 255) // 256,), (256,),
            (energy, cosine, length, keep, depth, row, angle, np.int64(count),
             np.int32(table.coarsen[0]), np.int32(table.coarsen[1]),
             np.int32(table.angle_groups), np.int32(cells), np.float64(depth_divisor),
             weight, t_min, t_max, invalid),
        )  # fmt: skip
    if grid.size:
        evaluate(
            ((int(grid.size) + 127) // 128,), (128,),
            (table.maxima, table.inner, weight, t_min, t_max, invalid, grid,
             np.int32(grid.size), np.int32(cells), np.int32(knots),
             np.float64(padding), np.float64(1.0 if scale is None else scale),
             np.int32(scale is not None), np.int32(out is not None), output),
        )  # fmt: skip
    return output
