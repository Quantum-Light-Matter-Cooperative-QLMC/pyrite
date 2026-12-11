"""Integer-only setup for the exact-cutoff host Fourier reducer."""

import numpy as np
from numba import get_num_threads, njit, prange

from ._fourier_cutoffs import cutoff_rectangle_array

# Amortize dispatch and dense counter initialization on real flushes, and
# bound scratch for sparse mode ranges and high thread counts.
_MIN_LINES = 16_384
_MAX_COUNTERS = 8 << 20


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


def host_cutoff_rectangles(counts):
    """Plan rectangles for already sorted, nonnegative last active modes."""
    if counts.size >= _MIN_LINES and 0 <= counts[0] <= counts[-1] < min(counts.size, _MAX_COUNTERS):
        return _dense_rectangles(counts, int(counts[-1]))
    return cutoff_rectangle_array(counts)


@njit(cache=True)
def _dense_rectangles(counts, top):  # pragma: no cover - numba
    # offsets[mode] is the first line whose last active mode is >= mode.
    # Walk the sorted lines once, then visit odd prefixes in reference order.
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
    # Each positive cutoff starts at most one odd-prefix group.
    rows = np.empty((top, 4), dtype=np.int64)
    n = 0
    while width:
        for first in range(width, top + 1, 2 * width):
            lo, hi = offsets[first], offsets[min(first + width, top + 1)]
            if hi != lo:
                j0 = first - width + 1
                rows[n, 0], rows[n, 1] = j0, j0 + width
                rows[n, 2], rows[n, 3] = lo, hi
                n += 1
        width //= 2
    return rows[:n]
