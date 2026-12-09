"""Unwindowed FP64 coherent field reduction for the batched CUDA route.

Validation: coherent-formation-absorption, cross-reflection-coherence, xray-layered-escape-phase
"""

from functools import cache

import numpy as np

from ...._backend import exact_rawkernel_options
from ._formation import FORMATION_SERIES_W2

_WARPS_PER_BLOCK = 4
_THREADS_PER_BLOCK = 32 * _WARPS_PER_BLOCK

_SOURCE = r"""
__device__ __forceinline__ void formation_parts(
    double v, double apb, double bma, double q, double* parts
) {
    const double w2 = q * q + v * v;
    if (w2 < FORMATION_SERIES_W2) {
        const double half = 0.5 * apb;
        parts[0] = half * (1.0 - q * q / 3.0 - v * v / 6.0);
        parts[1] = -half * q * v / 3.0;
    } else {
        const double sv = sin(v), cv = cos(v);
        const double safe = 2.0 * w2;
        parts[0] = (v * apb * sv - q * bma * cv) / safe;
        parts[1] = -(v * bma * cv + q * apb * sv) / safe;
    }
}

// A warp owns one energy and walks all segments of one reflection in
// coalesced batches of 32. Lane zero returns the two total complex fields.
extern "C" __global__ void coherent_fields(
    const double* energy, const double* delta_omega, const double* resonance,
    const double* slope, const double* phase_slope, const double* lattice_phase,
    const double* sigma_re, const double* sigma_im,
    const double* pi_re, const double* pi_im, const double* escape_distance,
    const double* half_dl, const double* apb, const double* bma, const double* q,
    double* sigma, double* pi, unsigned int bins, unsigned int rows, unsigned int layers
) {
    const unsigned int bin = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
    if (bin >= bins) return;
    const unsigned int lane = threadIdx.x % warpSize;
    const double photon = energy[bin], shift = layers == 1 ? delta_omega[bin] : 1.0;
    double sr = 0.0, si = 0.0, pr = 0.0, pi_im_sum = 0.0;
    for (size_t row = lane; row < rows; row += warpSize) {
        double escape = 0.0, half_change = 0.0;
        if (layers == 1) {
            escape = escape_distance[row];
            half_change = half_dl[row];
        } else {
            for (size_t layer = 0; layer < layers; ++layer) {
                const size_t path = layer * rows + row;
                const double dispersion = delta_omega[layer * bins + bin];
                escape += escape_distance[path] * dispersion;
                half_change += half_dl[path] * dispersion;
            }
        }
        double form[2];
        const double v = slope[row] * (photon - resonance[row]) - half_change * shift;
        formation_parts(v, apb[row], bma[row], q[row], form);
        const double phase = phase_slope[row] * photon - lattice_phase[row]
                             - escape * shift;
        double sin_phase, cos_phase;
        sincos(phase, &sin_phase, &cos_phase);
        const double re = form[0] * cos_phase - form[1] * sin_phase;
        const double im = form[0] * sin_phase + form[1] * cos_phase;
        sr += sigma_re[row] * re - sigma_im[row] * im;
        si += sigma_re[row] * im + sigma_im[row] * re;
        pr += pi_re[row] * re - pi_im[row] * im;
        pi_im_sum += pi_re[row] * im + pi_im[row] * re;
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        sr += __shfl_down_sync(0xffffffff, sr, offset);
        si += __shfl_down_sync(0xffffffff, si, offset);
        pr += __shfl_down_sync(0xffffffff, pr, offset);
        pi_im_sum += __shfl_down_sync(0xffffffff, pi_im_sum, offset);
    }
    if (lane == 0) {
        sigma[2ULL * bin] = sr;
        sigma[2ULL * bin + 1] = si;
        pi[2ULL * bin] = pr;
        pi[2ULL * bin + 1] = pi_im_sum;
    }
}
"""


@cache
def _kernel():
    import cupy as cp

    options = (*exact_rawkernel_options(cp), f"-DFORMATION_SERIES_W2={FORMATION_SERIES_W2!r}")
    return cp.RawKernel(_SOURCE, "coherent_fields", options=options)


def reduce_fields(row, energy, delta_omega, _chunk, cdtype):
    """Sum all segments of one reflection/orientation into two complex fields.

    Pack the per-layer path arrays with each layer's rows contiguous so both
    dispersion terms use the same layer order. Validation: xray-layered-escape-phase
    """
    import cupy as cp

    columns = (*row[:8], row[8].T, row[10].T, *row[11:14])
    layers = 1 if delta_omega.ndim == 1 else delta_omega.shape[0]
    bins, rows = energy.size, columns[0].size
    if not bins or not rows:
        return cp.zeros(bins, dtype=cdtype), cp.zeros(bins, dtype=cdtype)

    inputs = (energy, delta_omega, *columns)
    sigma = cp.empty(bins, dtype=cdtype)
    pi = cp.empty_like(sigma)
    _kernel()(
        ((bins + _WARPS_PER_BLOCK - 1) // _WARPS_PER_BLOCK,),
        (_THREADS_PER_BLOCK,),
        (
            *map(cp.ascontiguousarray, inputs),
            sigma,
            pi,
            np.uint32(bins),
            np.uint32(rows),
            np.uint32(layers),
        ),
    )
    return sigma, pi
