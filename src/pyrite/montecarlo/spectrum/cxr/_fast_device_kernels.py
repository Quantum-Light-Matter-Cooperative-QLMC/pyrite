"""CUDA/HIP kernels for fast final incoherent line scoring only.

The FP64 path fuses the positive weighted sinc² sum and never materializes
a line-by-node matrix. Both precisions use the same interpolation kernels.
Validation: gpu-line-interpolation
"""

from functools import cache

import numpy as np

from ...._backend import rawkernel_options

ORDER = 16
_THREADS = 128
_LANES = 4

_SOURCE = r"""
// sin^2 is pi-periodic. Keep the full argument in the denominator.
// Near zero the omitted correction to unity is <= y^2/3. Outside the
// reduction interval use the library's full-precision argument reduction.
__device__ __forceinline__ double profile(double y) {
    if (fabs(y) < 1.e-5) return 1.;
    if (fabs(y) >= 1.e5) {
        double r = sin(y) / y;
        return r * r;
    }
    double k = nearbyint(y * 0.31830988618379067154);
    float d = (float)fma(-k, 3.14159265358979323846, y);
    float r = sinf(d) / (float)y;
    return r * r;
}

// Each block owns a few adjacent nodes and one disjoint stripe of rows.
// Transpose the block sum on output. No order-dependent atomics.
extern "C" __global__ void node_sum(
    const double* __restrict__ centres, const double* __restrict__ slopes,
    const double* __restrict__ weights, const double* __restrict__ grid,
    int rows, int nodes, double* __restrict__ out)
{
    int lane = threadIdx.x, first = blockIdx.x * LANES;
    double total[LANES], energy[LANES];
    #pragma unroll
    for (int j = 0; j < LANES; ++j) {
        total[j] = 0.;
        energy[j] = grid[min(first + j, nodes - 1)];
    }
    for (int i = lane + THREADS * blockIdx.y; i < rows; i += THREADS * gridDim.y) {
        double centre = centres[i], slope = slopes[i], w = weights[i];
        #pragma unroll
        for (int j = 0; j < LANES; ++j)
            total[j] += w * profile(slope * (energy[j] - centre));
    }
    __shared__ double partial[LANES][THREADS];
    #pragma unroll
    for (int j = 0; j < LANES; ++j) partial[j][lane] = total[j];
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            #pragma unroll
            for (int j = 0; j < LANES; ++j)
                partial[j][lane] += partial[j][lane + stride];
        }
        __syncthreads();
    }
    if (lane < LANES && first + lane < nodes)
        out[blockIdx.y * nodes + first + lane] = partial[lane][0];
}

// A short final tile borrows points on its left. Only the last output
// nodes use this polynomial. Compute weights at the actual rounded knots.
extern "C" __global__ void knots(
    const Real* grid, int nodes, int width, int count,
    const double* roots, Real* energies, double* bary)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int j = i % ORDER, first = min((i / ORDER) * width, nodes - width);
    double lo = grid[first], span = grid[first + width - 1] - lo;
    double e = (Real)fma(span, roots[j], lo);
    double product = 1.;
    #pragma unroll
    for (int k = 0; k < ORDER; ++k) {
        double other = (Real)fma(span, roots[k], lo);
        if (k != j) product *= (e - other) / span;
    }
    energies[i] = (Real)e;
    bary[i] = 1. / product;
}

extern "C" __global__ void interpolate(
    const Real* grid, int nodes, int width,
    const Real* energies, const double* bary, const double* sums, double* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nodes) return;
    double q = grid[i], num = 0., den = 0.;
    #pragma unroll
    for (int j = 0; j < ORDER; ++j) {
        int p = (i / width) * ORDER + j;
        double dx = q - energies[p];
        if (dx == 0.) {
            num = sums[p];
            den = 1.;
            break;
        }
        double term = bary[p] / dx;
        num += term * sums[p];
        den += term;
    }
    // Project onto the physical half-line without suppressing NaNs.
    double value = num / den;
    out[i] += value < 0. ? 0. : value;
}
"""


@cache
def _kernels(dtype):
    import cupy as cp

    # This module has no reproducible variant. CuPy keys the binary on
    # source, compiler options and device architecture.
    real = "double" if dtype == np.float64 else "float"
    config = (
        f"#define ORDER {ORDER}\n#define THREADS {_THREADS}\n"
        f"#define LANES {_LANES}\ntypedef {real} Real;\n"
    )
    module = cp.RawModule(code=config + _SOURCE, options=rawkernel_options(cp, "fast"))
    return tuple(module.get_function(name) for name in ("node_sum", "knots", "interpolate"))


def _blocks(size):
    return (-(-size // _THREADS),)


def sum_fp64(centres, slopes, weights, grid):
    """Reduce a contiguous FP64 batch. Split small grids for parallelism."""
    import cupy as cp

    blocks = -(-grid.size // _LANES)
    # For wide grids write the result directly. Extra stripes need at
    # most 4096 blocks x LANES double scratch values in total.
    stripes = min(-(-2048 // blocks), -(-centres.size // _THREADS), 128)
    partial = cp.empty((stripes, grid.size), dtype=cp.float64)
    _kernels(grid.dtype)[0](
        (blocks, stripes),
        (_THREADS,),
        (centres, slopes, weights, grid, np.int32(centres.size), np.int32(grid.size), partial),
    )
    return partial[0] if stripes == 1 else partial.sum(axis=0)


def sample_points(grid, width, roots):
    """Build rounded Chebyshev nodes and scaled barycentric coefficients."""
    import cupy as cp

    count = -(-grid.size // width) * ORDER
    points = cp.empty(count, dtype=grid.dtype)
    bary = cp.empty(count, dtype=cp.float64)
    _kernels(grid.dtype)[1](
        _blocks(count),
        (_THREADS,),
        (grid, np.int32(grid.size), np.int32(width), np.int32(count), roots, points, bary),
    )
    return points, bary


def interpolate(grid, width, points, bary, values, target):
    """Add this slope class once at each of the original output nodes."""
    _kernels(grid.dtype)[2](
        _blocks(grid.size),
        (_THREADS,),
        (grid, np.int32(grid.size), np.int32(width), points, bary, values, target),
    )
