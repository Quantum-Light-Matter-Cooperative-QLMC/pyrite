"""CUDA fixed-order tail lattice partials; same products, different sum tree."""

from functools import lru_cache

import numpy as np

from ..._backend import exact_rawkernel_options
from ._device_sizing import _TAIL_PREAMBLE

_THREADS = 256
_LINES = 4096
_MAX_PARTIALS = 1 << 20


@lru_cache(maxsize=2)
def _kernel(cp, dtype):
    scalar = "float" if dtype == np.dtype(np.float32) else "double"
    body = r"""
extern "C" __global__ void lattice_tail(
    const T* e, const T* w, const T* width, const T* stops,
    long long n, int rows, double* out) {
    const long long base = (long long)blockIdx.x * 4096;
    const T stop = stops[blockIdx.y];
    double acc = 0.0;
    const long long end = min(base + 4096LL, n);
    for (long long k = base + threadIdx.x; k < end; k += blockDim.x) {
        acc += pyrite_tail_product(e[k], w[k], width[k], stop);
    }
    __shared__ double scratch[256];
    scratch[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[(long long)blockIdx.y * rows + blockIdx.x] = scratch[0];
}
"""
    source = f"#define PI_SQUARED {np.pi**2!r}\n" + _TAIL_PREAMBLE
    source += f"\ntypedef {scalar} T;\n" + body
    return cp.RawKernel(source, "lattice_tail", options=exact_rawkernel_options(cp))


def cuda_stop_sums(cp, energy, weight, width, stops):
    """Bound partials, no line-by-stop materialization or atomics."""
    energy, weight, width = (cp.ascontiguousarray(a) for a in (energy, weight, width))
    stops = cp.asarray(stops, dtype=energy.dtype)
    if not energy.size or not stops.size:
        return cp.zeros(stops.size, dtype=cp.float64)
    rows = -(-int(energy.size) // _LINES)
    tile = min(128, max(1, _MAX_PARTIALS // rows))
    result = cp.empty(stops.size, dtype=cp.float64)
    kernel = _kernel(cp, energy.dtype)
    for start in range(0, int(stops.size), tile):
        part = stops[start : start + tile]
        partial = cp.empty((part.size, rows), dtype=cp.float64)
        kernel(
            (rows, int(part.size)),
            (_THREADS,),
            (energy, weight, width, part, np.int64(energy.size), np.int32(rows), partial),
        )
        result[start : start + tile] = partial.sum(axis=1, dtype=cp.float64)
    return result
