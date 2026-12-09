"""Opt-in B1 coefficient preparation for the compound scorer (#1888 B14).

Ordinary reduced-energy intervals share one interpolation fraction across the
two incident rows. Blend their endpoints once, then store an intercept and
slope. The terminal interval keeps both original incident rows because their
held top knots differ. Outputs use the compound scorer's existing node-major
buffers. Original node buffers are retained for the rare-cell underflow
fallback, so the trial adds two FP64 node planes and one admission byte per
element-row. Rejected rows keep their original values. No production dispatch
changes here.

Validation: bremslib-angular-model
"""

from functools import lru_cache

import numpy as np

_SOURCE = r"""
extern "C" __global__ void prepare_compound_coefficients(
    const double* __restrict__ lower, const double* __restrict__ upper,
    const double* __restrict__ fraction, const double* __restrict__ inv_dx,
    double* __restrict__ intercept, double* __restrict__ slope,
    unsigned char* __restrict__ admitted, const long long n, const int nr) {
    const long long r = (long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (r >= n) return;
    const double g = fraction[r];
    double smallest = 1.e100, largest = 0.;
    bool safe = g >= 0. && g <= 1.;
    for (int j = 0; j < nr-1; ++j) {
        const double lo = lower[r*nr+j], hi = upper[r*nr+j];
        safe = safe && lo >= 1.e-100 && hi >= 1.e-100 && lo <= 1.e100 && hi <= 1.e100;
        smallest = fmin(smallest, fmin(lo,hi));
        largest = fmax(largest, fmax(lo,hi));
        if (j < nr-2) safe = safe && inv_dx[j] > 0. && inv_dx[j] <= 1.e100;
    }
    // A steep descending interval can cancel a tiny positive endpoint to
    // zero after reassociation. Bound the raw ordinary-node dynamic range
    // (including both incident rows), and keep zeros/extremes on baseline.
    safe = safe && smallest >= largest/1024.;
    admitted[r] = (unsigned char)safe;
    for (int j = 0; j < nr; ++j) {
        const long long source = r*nr+j, i = (long long)j*n+r;
        // Rejected rows and both terminal nodes preserve the original L/U.
        if (!safe || j >= nr-2) {
            intercept[i] = lower[source];
            slope[i] = upper[source];
        } else {
            const double c0 = lower[source] + g*(upper[source]-lower[source]);
            const double c1 = lower[source+1] + g*(upper[source+1]-lower[source+1]);
            intercept[i] = c0;
            slope[i] = (c1-c0)*inv_dx[j];
        }
    }
}
"""


@lru_cache(maxsize=4)
def _kernel(xp):
    return xp.RawKernel(_SOURCE, "prepare_compound_coefficients")


def prepare_into(xp, state, inv_dx, intercept, slope, admitted):
    """Write one element's ``(nr, rows)`` compound buffers from its row state."""
    lower = xp.ascontiguousarray(state.lower_values, dtype=xp.float64)
    upper = xp.ascontiguousarray(state.upper_values, dtype=xp.float64)
    fraction = xp.ascontiguousarray(state.energy_fraction, dtype=xp.float64)
    n, nr = lower.shape
    _kernel(xp)(
        ((n + 255) // 256,),
        (256,),
        (lower, upper, fraction, inv_dx, intercept, slope, admitted, np.int64(n), np.int32(nr)),
    )
