"""Experimental bounded ordered many-band device reduction."""

from functools import lru_cache

import numpy as np

from ...._backend import exact_rawkernel_options
from ._band_mass import _BAND_MASS_PREAMBLE
from ._bin_quadrature import SINCSQ_BIN_PREAMBLE

_BANDS_PER_THREAD = 8


@lru_cache(maxsize=2)
def _kernel(cp):
    return cp.ElementwiseKernel(
        "raw T energy, raw T weight, raw T width, raw int64 bounds, raw float64 bands, "
        "int64 count, int64 n_bands",
        "raw float64 out",
        r"""
        const long long primary = i % count;
        const long long first = (i / count) * BANDS_PER_THREAD;
        const long long remaining = n_bands - first;
        const int length = remaining < BANDS_PER_THREAD ? (int)remaining : BANDS_PER_THREAD;
        double sums[BANDS_PER_THREAD] = {};
        for (long long k = bounds[primary]; k < bounds[primary+1]; ++k) {
            const double a = (double)width[k], e = (double)energy[k];
            const double whole = (double)weight[k] * (PYRITE_PI / a);
            if (!(isfinite(whole) && whole > 0.0)) continue;
            double previous_hi = -1.0, x_hi = 0.0, tail_hi = 0.0;
            for (int offset = 0; offset < length; ++offset) {
                const long long band = first + offset;
                const double lo = bands[2*band], hi = bands[2*band+1];
                const double x_lo = lo == previous_hi ? x_hi : a * (lo - e) / PYRITE_PI;
                const double tail_lo = lo == previous_hi ? tail_hi : pyrite_sincsq_tail(x_lo);
                x_hi = a * (hi - e) / PYRITE_PI;
                tail_hi = pyrite_sincsq_tail(x_hi);
                previous_hi = hi;
                const double mass = pyrite_band_interval_mass(whole, x_lo, x_hi, tail_lo, tail_hi);
                sums[offset] += mass < 0.0 ? 0.0 : mass;
            }
        }
        for (int offset = 0; offset < length; ++offset) {
            out[(first + offset) * count + primary] = sums[offset];
        }
        """,
        "pyrite_ordered_many_band_v2",
        preamble=f"#define BANDS_PER_THREAD {_BANDS_PER_THREAD}\n"
        + SINCSQ_BIN_PREAMBLE
        + _BAND_MASS_PREAMBLE,
        options=exact_rawkernel_options(cp),
    )


def ordered_many_band(cp, energy, width, weight, electron, bands, count):
    """Stable group once; sequential FP64 sum per primary and window."""
    if count < 1 or len(bands) * count > (1 << 24):
        raise ValueError("spectral many-band output exceeds 128 MiB; reduce transport chunk size")
    ids = electron.astype(cp.int64, copy=False).reshape(-1)
    if ids.size:
        lo, hi = (int(v) for v in cp.asnumpy(cp.stack((ids.min(), ids.max()))))
        if lo < 0 or hi >= count:
            raise ValueError("spectral precision primary ID outside population")
    order = cp.argsort(ids, kind="stable")
    bounds = cp.searchsorted(ids[order], cp.arange(count + 1, dtype=cp.int64), side="left")
    e, a, w = (cp.ascontiguousarray(x.reshape(-1)[order]) for x in (energy, width, weight))
    edges = cp.asarray(bands, dtype=np.float64).reshape(-1)
    result = cp.empty((len(bands), count), dtype=cp.float64)
    tiles = (len(bands) + _BANDS_PER_THREAD - 1) // _BANDS_PER_THREAD
    _kernel(cp)(
        e,
        w,
        a,
        bounds.astype(cp.int64, copy=False),
        edges,
        np.int64(count),
        np.int64(len(bands)),
        result,
        size=tiles * count,
    )
    return result
