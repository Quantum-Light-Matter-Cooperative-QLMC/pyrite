"""Experimental bounded ordered many-band device reduction."""

from functools import lru_cache

import numpy as np

from ...._backend import exact_rawkernel_options
from ._band_mass import _BAND_MASS_PREAMBLE
from ._bin_quadrature import SINCSQ_BIN_PREAMBLE


@lru_cache(maxsize=2)
def _kernel(cp):
    return cp.ElementwiseKernel(
        "raw T energy, raw T weight, raw T width, raw int64 bounds, raw float64 bands, int64 count",
        "float64 out",
        r"""
        const long long primary = i % count;
        const long long band = i / count;
        const double lo = bands[2*band], hi = bands[2*band+1];
        double sum = 0.0;
        for (long long k = bounds[primary]; k < bounds[primary+1]; ++k) {
            double mass = pyrite_band_line_mass((double)energy[k], (double)weight[k],
                                                 (double)width[k], lo, hi);
            sum += mass < 0.0 ? 0.0 : mass;
        }
        out = sum;
        """,
        "pyrite_ordered_many_band_v1",
        preamble=SINCSQ_BIN_PREAMBLE + _BAND_MASS_PREAMBLE,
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
    result = _kernel(cp)(
        e,
        w,
        a,
        bounds.astype(cp.int64, copy=False),
        edges,
        np.int64(count),
        size=len(bands) * count,
    )
    return result.reshape(len(bands), count)
