"""Host bracket search equal to ``np.searchsorted(grid, x, side="left")`` (#1446).

The CPU line path brackets tens of millions of resonance energies against one
nonuniform tabulation grid of a few thousand nodes. NumPy's binary search
uses successive comparisons for each key. A uniform bucket table gives a
starting node, and exact comparisons locate the first node at or above the key. The result is the same integer for
every input, including NaN, infinities and keys equal to a node, so the change
is an implementation detail with no numerical effect.
"""

import numpy as np
from numba import njit

#: Below this many keys the table build is not worth it; NumPy is used.
MIN_KEYS = 4096
#: Buckets per grid node, capped so the start table stays cache resident.
_BUCKETS_PER_NODE = 16
_MAX_BUCKETS = 1 << 16
_MAX_SCAN = 16


@njit(cache=True)
def _search_left(grid, x, n_buckets, scale):  # pragma: no cover - numba
    n = grid.size
    g0 = grid[0]
    g1 = grid[n - 1]
    start = np.empty(n_buckets + 1, dtype=np.intp)
    j = 0
    for b in range(n_buckets + 1):
        edge = g0 + b / scale
        while j < n and grid[j] < edge:
            j += 1
        start[b] = j
    out = np.empty(x.size, dtype=np.intp)
    for k in range(x.size):
        v = x[k]
        if v != v:  # NumPy sorts NaN after every finite node
            out[k] = n
            continue
        if v <= g0:
            out[k] = 0
            continue
        if v > g1:
            out[k] = n
            continue
        b = min(int((v - g0) * scale), n_buckets)
        i = start[b]
        # The bucket only seeds the scan; these exact comparisons decide.
        left = max(0, i - _MAX_SCAN)
        right = min(n, i + _MAX_SCAN)
        while i > left and grid[i - 1] >= v:
            i -= 1
        while i < right and grid[i] < v:
            i += 1
        if i == left or i == right:
            # Preserve logarithmic search on densely clustered grids.
            i = np.searchsorted(grid, v)
        out[k] = i
    return out


def searchsorted_left(grid, x):
    """``np.searchsorted(grid, x)`` for an ascending host ``grid``.

    Uses the bucketed kernel for large float64 queries on a finite,
    non-decreasing grid; every other input goes to NumPy unchanged.
    """
    if (
        type(grid) is not np.ndarray
        or type(x) is not np.ndarray
        or grid.dtype != np.float64
        or x.dtype != np.float64
        or grid.ndim != 1
        or grid.size < 2
        or x.size < MIN_KEYS
    ):
        return np.searchsorted(grid, x)
    span = float(grid[-1]) - float(grid[0])
    if not 0.0 < span < np.inf or not np.all(grid[1:] >= grid[:-1]):
        return np.searchsorted(grid, x)
    n_buckets = min(_BUCKETS_PER_NODE * grid.size, _MAX_BUCKETS)
    scale = n_buckets / span
    if not np.isfinite(scale):
        return np.searchsorted(grid, x)
    flat = np.ascontiguousarray(x).reshape(-1)
    return _search_left(np.ascontiguousarray(grid), flat, n_buckets, scale).reshape(x.shape)
