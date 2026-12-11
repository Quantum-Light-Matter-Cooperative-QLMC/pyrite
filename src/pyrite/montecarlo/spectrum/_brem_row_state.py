"""One-launch BremsLib row state for the GPU reduction kernels (#1996).

:func:`.bremslib_segment_state` brackets each row in ``ln T`` and emission
angle and gathers its 2 x 18 node values with about fifty small CuPy
launches; the band scorer repeats them for every 65,536-row batch. This
kernel performs the same operations per row in one launch: the same
single-precision ``logf``, double-precision ``acos`` and binary searches, and
an unfused subtract/multiply/add for the angular interpolation, so every
staged value is bitwise equal to the array route. Its source compiles under
NVRTC and hipRTC.

The kernel keeps CuPy's default compile options, as CuPy's own elementwise
kernels do: hipRTC inlines its math library as bitcode, so
``-ffp-contract=off`` changes ``logf`` itself (qlmc-ace, #1996) and moves rows
at exact table nodes into the next energy bracket. Only the interpolation
blocks contraction (``__f*_rn`` intrinsics on CUDA, a clang pragma on HIP).

Validation: bremslib-angular-model
"""

from functools import cache

import numpy as np

_KERNEL = "pyrite_bremslib_row_state"
_SOURCE = r"""
#if defined(__HIPCC_RTC__) || defined(__HIPCC__) || defined(__HIP__)
__device__ __forceinline__ float pyrite_lerp(float left, float right, float f) {
#pragma clang fp contract(off)
    return left + f * (right - left);
}
#else
__device__ __forceinline__ float pyrite_lerp(float left, float right, float f) {
    return __fadd_rn(left, __fmul_rn(f, __fsub_rn(right, left)));
}
#endif

__device__ __forceinline__ long long upper_index(const float* grid, long long n, float x) {
    // numpy/cupy ``searchsorted(grid, x, side="right")``.
    long long lo = 0, hi = n;
    while (lo < hi) {
        const long long mid = lo + (hi - lo) / 2;
        if (x < grid[mid]) hi = mid; else lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ long long bracket(const float* grid, long long n, float x) {
    long long cell = upper_index(grid, n, x) - 1;
    cell = cell < 0 ? 0 : cell;
    return cell > n - 2 ? n - 2 : cell;
}

__device__ __forceinline__ float unit_clip(float x) {
    x = x < 0.0f ? 0.0f : x;
    return x > 1.0f ? 1.0f : x;
}

extern "C" __global__ void pyrite_bremslib_row_state(
    const float* T, const double* cosine, const float* L, const float weight,
    const float* log_grid, const long long n_log, const float t_min, const float t_max,
    const float* theta_grid, const long long n_theta, const float* top,
    const float* ddcs, const long long n_ratio, const long long n_rows,
    float* row_weight, float* lower_top, float* upper_top, float* energy_fraction,
    float* available, float* lower_values, float* upper_values)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;
    const float t = T[i];
    available[i] = (t >= t_min && t <= t_max) ? 1.0f : 0.0f;
    row_weight[i] = L[i] * weight;

    float log_t = logf(t > 1.0e-30f ? t : 1.0e-30f);
    log_t = log_t < log_grid[0] ? log_grid[0] : log_t;
    log_t = log_t > log_grid[n_log - 1] ? log_grid[n_log - 1] : log_t;
    const long long row = bracket(log_grid, n_log, log_t);
    energy_fraction[i] = unit_clip((log_t - log_grid[row]) / (log_grid[row + 1] - log_grid[row]));
    lower_top[i] = top[row];
    upper_top[i] = top[row + 1];

    double c = cosine[i];
    c = c < -1.0 ? -1.0 : c;
    c = c > 1.0 ? 1.0 : c;
    const float theta = (float)acos(c);
    const long long cell = bracket(theta_grid, n_theta, theta);
    const float f = unit_clip(
        (theta - theta_grid[cell]) / (theta_grid[cell + 1] - theta_grid[cell]));

    const long long base = (row * n_theta + cell) * n_ratio;
    const long long next = base + n_theta * n_ratio;
    for (long long k = 0; k < n_ratio; ++k) {
        lower_values[i * n_ratio + k] = pyrite_lerp(ddcs[base + k], ddcs[base + n_ratio + k], f);
        upper_values[i * n_ratio + k] = pyrite_lerp(ddcs[next + k], ddcs[next + n_ratio + k], f);
    }
}
"""


@cache
def _kernel():
    import cupy

    # CuPy's defaults: see the module docstring before adding contraction flags.
    return cupy.RawKernel(_SOURCE, _KERNEL)


def _fused_inputs(staged, T_keV, cos_theta, L_ang):
    """``(module, device inputs)`` for the kernel, or ``None`` for the array route."""
    from ._brem_angular_gather import _ACTIVE as gather_experiment
    from .brem_bremslib import _table_namespace

    module, real = _table_namespace(staged)
    if getattr(module, "__name__", "") != "cupy" or np.dtype(real) != np.float32:
        return None
    if gather_experiment.get() is not None or cos_theta is None:
        return None  # keep the #1564 experiment's own accounting
    arrays = (T_keV, L_ang, staged.log_incident_energy, staged.theta_rad)
    if not all(isinstance(a, module.ndarray) and a.dtype == np.float32 for a in arrays):
        return None
    return module, (
        module.ascontiguousarray(T_keV),
        module.ascontiguousarray(module.asarray(cos_theta, dtype=module.float64)),
        module.ascontiguousarray(L_ang),
    )


def bremslib_row_state(staged, T_keV, cos_theta, L_ang, weight):
    """Per-row BremsLib inputs of the GPU reduction kernels.

    Returns ``(row_weight, lower_top, upper_top, energy_fraction, available,
    lower_values, upper_values)`` as contiguous FP32 device arrays, the last two
    flattened ``(rows * 18,)``, or ``None`` off FP32 CuPy (the caller then uses
    :func:`.bremslib_segment_state`). ``row_weight`` is ``L_ang * weight``.

    Validation: bremslib-angular-model
    """
    inputs = _fused_inputs(staged, T_keV, cos_theta, L_ang)
    if inputs is None:
        return None
    xp, (T, cosine, L) = inputs
    table = staged.table
    n_rows = int(T.size)
    n_ratio = int(staged.scaled_ddcs_mb_sr.shape[2])
    rows = [xp.empty(n_rows, dtype=np.float32) for _ in range(5)]
    values = [xp.empty(n_rows * n_ratio, dtype=np.float32) for _ in range(2)]
    if n_rows:
        threads = 128
        _kernel()(
            ((n_rows + threads - 1) // threads,),
            (threads,),
            (
                T,
                cosine,
                L,
                np.float32(weight),
                staged.log_incident_energy,
                np.int64(staged.log_incident_energy.size),
                np.float32(table.minimum_incident_energy_keV),
                np.float32(table.maximum_incident_energy_keV),
                staged.theta_rad,
                np.int64(staged.theta_rad.size),
                xp.ascontiguousarray(staged.top_reduced_energy, dtype=np.float32),
                xp.ascontiguousarray(staged.scaled_ddcs_mb_sr, dtype=np.float32),
                np.int64(n_ratio),
                np.int64(n_rows),
                *rows,
                *values,
            ),
        )
    return (*rows, *values)
