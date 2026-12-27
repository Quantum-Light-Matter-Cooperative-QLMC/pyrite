"""Opt-in CUDA fusion of the two angular DDCS row interpolations.

The incident and angle brackets are unchanged. Disable FMA contraction to
preserve the original separate subtraction, multiplication and addition.
No absorption pruning or changes to the per-primary band estimator.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

import numpy as np

from ..._gpu_phases import phase

_ACTIVE: ContextVar[dict[str, int] | None] = ContextVar("brem_angular_gather", default=None)


@contextmanager
def angular_gather_override():
    """Experimental CUDA-only path; report whether it actually ran."""
    stats = {"calls": 0, "rows": 0, "fallbacks": 0}
    token = _ACTIVE.set(stats)
    try:
        yield stats
    finally:
        _ACTIVE.reset(token)


def _array_gather(ddcs, row, cell, weight):
    def at_angle(rows):
        left = ddcs[rows, cell]
        right = ddcs[rows, cell + 1]
        if isinstance(rows, np.ndarray) and rows.ndim == 1 and left.dtype == weight.dtype:
            # NumPy advanced indexing made two private rows. Reuse the right
            # one for the difference and product, keeping separate rounding.
            right -= left
            right *= weight
            left += right
            return left
        return left + weight * (right - left)

    return at_angle(row), at_angle(row + 1)


@cache
def _cuda_kernel():
    import cupy

    return cupy.ElementwiseKernel(
        "raw T table, raw R row, raw C cell, raw T weight, int64 angles, int64 ratios",
        "T lower, T upper",
        r"""
        const long long s = i / ratios;
        const long long k = i % ratios;
        const long long base = ((long long)row[s] * angles + cell[s]) * ratios + k;
        const long long next = base + angles * ratios;
        const T f = weight[s];
        const T l0 = table[base], r0 = table[base + ratios];
        const T l1 = table[next], r1 = table[next + ratios];
        lower = l0 + f * (r0 - l0);
        upper = l1 + f * (r1 - l1);
        """,
        "pyrite_bremslib_angular_gather",
        options=("--fmad=false",),
    )


def gather_angular_values(xp, ddcs, row, cell, weight):
    stats = _ACTIVE.get()
    if stats is None:
        return _array_gather(ddcs, row, cell, weight)
    if getattr(xp, "__name__", "") != "cupy" or xp.cuda.runtime.is_hip or not row.size:
        stats["fallbacks"] += 1
        return _array_gather(ddcs, row, cell, weight)
    angles, ratios = ddcs.shape[1:]
    with phase("brems.angular_gather_kernel", kernel="pyrite_bremslib_angular_gather"):
        lower, upper = _cuda_kernel()(
            ddcs, row, cell, weight, np.int64(angles), np.int64(ratios), size=int(row.size) * ratios
        )
    stats["calls"] += 1
    stats["rows"] += int(row.size)
    return lower.reshape(-1, ratios), upper.reshape(-1, ratios)
