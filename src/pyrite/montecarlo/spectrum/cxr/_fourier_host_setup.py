"""Mode ordering and line setup for the exact-cutoff host Fourier reducer."""

import numpy as np
from numba import get_num_threads, njit, prange

from ._fourier_cutoffs import cutoff_rectangle_array

# Amortize dispatch and dense counter initialization on real flushes, and
# bound scratch for sparse mode ranges and high thread counts.
_MIN_LINES = 16_384
_MAX_COUNTERS = 8 << 20

# Combine the three low cutoff bits in one direct rectangle. Keep the
# binary partition above this boundary to preserve the large FFT grids.
_DIRECT_TAIL_RADIX = 8


def stable_mode_order(counts):
    """Stable permutation of a host vector of last active modes."""
    if _MIN_LINES <= counts.size <= np.iinfo(np.int32).max:
        top = int(counts.max())
        if 0 <= top < min(counts.size, _MAX_COUNTERS) and counts.min() >= 0:
            shards = min(get_num_threads(), _MAX_COUNTERS // (top + 1))
            return _counting_order(counts, top + 1, shards)
    return np.argsort(counts, kind="stable")


@njit(cache=True, parallel=True)
def _counting_order(counts, bins, shards):  # pragma: no cover - numba
    n = counts.size
    offsets = np.zeros((shards, bins), dtype=np.int32)
    for shard in prange(shards):
        for i in range(n * shard // shards, n * (shard + 1) // shards):
            offsets[shard, counts[i]] += 1

    # Reserve a separate contiguous range for each shard within each bin.
    # Scattering in input order within the range preserves all ties.
    start = 0
    for mode in range(bins):
        for shard in range(shards):
            size = offsets[shard, mode]
            offsets[shard, mode] = start
            start += size
    order = np.empty(n, dtype=np.intp)
    for shard in prange(shards):
        for i in range(n * shard // shards, n * (shard + 1) // shards):
            mode = counts[i]
            slot = offsets[shard, mode]
            order[slot] = i
            offsets[shard, mode] = slot + 1
    return order


def sorted_line_terms(E, a, w, counts, order, c0, dt):
    """Line terms in mode order: ``counts``, ``phase``, constant and linear moments.

    One parallel gather in place of NumPy's serial fancy-index passes and
    temporaries (#1978). Each element uses the same FP64 operations as
    ``(E[o] - c0) * dt``, ``w[o] * pi / a[o]`` and ``constant / (2 a[o])``,
    so the arrays are bit-identical to that form.
    """
    n = order.size
    out = (
        np.empty(n, dtype=np.int64),
        np.empty(n),
        np.empty(n),
        np.empty(n),
    )
    _gather_line_terms(E, a, w, counts, order, float(c0), float(dt), *out)
    return out


@njit(cache=True, parallel=True)
def _gather_line_terms(
    E, a, w, counts, order, c0, dt, sorted_counts, phase, constant, linear
):  # pragma: no cover
    for i in prange(order.size):
        o = order[i]
        sorted_counts[i] = counts[o]
        phase[i] = (E[o] - c0) * dt
        c = w[o] * np.pi / a[o]
        constant[i] = c
        linear[i] = c / (2.0 * a[o])


def host_cutoff_rectangles(counts):
    """Plan rectangles for already sorted, nonnegative last active modes.

    The dense route groups the low three cutoff bits into a single exact
    tail and keeps the wider binary blocks. The sparse binary planner does
    not allocate by maximum cutoff.
    """
    if counts.size >= _MIN_LINES and 0 <= counts[0] <= counts[-1] < min(counts.size, _MAX_COUNTERS):
        return _dense_rectangles(counts, int(counts[-1]))
    return cutoff_rectangle_array(counts)


@njit(cache=True)
def _dense_rectangles(counts, top):  # pragma: no cover - numba
    # offsets[mode] is the first line whose last active mode is >= mode.
    # Walk the sorted lines once, then visit binary prefixes, most significant first, then the low-mode tails.
    offsets = np.empty(top + 2, dtype=np.intp)
    mode = 0
    for i in range(counts.size):
        while mode <= counts[i]:
            offsets[mode] = i
            mode += 1
    offsets[top + 1] = counts.size

    width = 1
    while width <= top // 2:
        width *= 2
    # Each nonempty row starts at a distinct positive cutoff group.
    rows = np.empty((top, 4), dtype=np.int64)
    n = 0
    while width >= _DIRECT_TAIL_RADIX:
        for first in range(width, top + 1, 2 * width):
            lo, hi = offsets[first], offsets[min(first + width, top + 1)]
            if hi != lo:
                j0 = first - width + 1
                rows[n, 0], rows[n, 1] = j0, j0 + width
                rows[n, 2], rows[n, 3] = lo, hi
                n += 1
        width //= 2

    for prefix in range(0, top + 1, _DIRECT_TAIL_RADIX):
        for cutoff in range(prefix + 1, min(prefix + _DIRECT_TAIL_RADIX, top + 1)):
            lo, hi = offsets[cutoff], offsets[cutoff + 1]
            if hi != lo:
                rows[n, 0], rows[n, 1] = prefix + 1, cutoff + 1
                rows[n, 2], rows[n, 3] = lo, hi
                n += 1
    return rows[:n]
