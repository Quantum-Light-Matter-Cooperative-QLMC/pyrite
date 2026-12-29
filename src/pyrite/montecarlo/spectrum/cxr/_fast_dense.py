"""Sum smooth uniform-grid line windows on a binary tree in fast math.

Interpolate the sum of the rows assigned to a block at Chebyshev nodes.
A near block spans at most four radians and a wing block spans at most
half its minimum distance to the pole. No block crosses a support boundary.
Short fragments use direct sums. Each converted row includes both wings,
so it must never also reach the FFT. Qualification target on the dense
positive reference mixture: maximum bin error below 1e-5 of peak.

Validation: node-support-window-tail
"""

import numba
import numpy as np
from numba import njit, prange

from ...._math_mode import mode_njit
from . import _node_window as window
from ._fast_lines import _short_sinc2
from ._vector_sin import VECTOR_SIN_LIMIT

# Interpolation order, leaf size, phase span, wing ratio, use reduced sine.
_BLOCK = (12, 32, 4.0, 0.5, True)
_PARTS = 8
_WORKSPACE_BYTES = 64 << 20


@njit(cache=True, inline="always")
def _sinc2(y, short):
    return _short_sinc2(y) if short else window._window_sinc2(y)


@njit(cache=True, inline="always")
def _interval(start, stop, wing, line, grid, step, params, nodes, tree, direct):
    centre, slope, weight, pole, m2, m3, m4 = line
    leaf, span, ratio, short = params
    # Decompose [start, stop) into aligned power-of-two blocks. The
    # lowest set bit is the largest alignment available at this position.
    p = start
    while p < stop:
        width = (p & -p) if p else leaf * (len(tree) // 2)
        while width >= leaf:
            if p + width <= stop:
                if wing:
                    if width - 1 <= ratio * min(abs(p - pole), abs(p + width - 1 - pole)):
                        break
                elif (width - 1) * slope * step <= span:
                    break
            width //= 2
        if width < leaf:
            end = min(stop, p + leaf - p % leaf)
            if wing:
                for j in range(p, end):
                    direct[j] += weight * window._tail_value(m2, m3, m4, (j - pole) * step)
            else:
                for j in range(p, end):
                    direct[j] += weight * _sinc2(slope * (grid[j] - centre), short)
            p = end
            continue
        row = (len(tree) // 2 * leaf + p) // width
        if wing:
            for j in range(len(nodes)):
                dist = (p - pole) + (width - 1) * nodes[j]
                tree[row, j] += weight * window._tail_value(m2, m3, m4, dist * step)
        else:
            for j in range(len(nodes)):
                energy = grid[p] + (width - 1) * step * nodes[j]
                tree[row, j] += weight * _sinc2(slope * (energy - centre), short)
        p += width


@mode_njit(fast={"contract"}, cache=True, parallel=True)
def _fill(ids, centres, slopes, weights, grid, step, plan, params, nodes, trees, sums):
    pole, lo, hi, m2, m3, m4 = plan
    parts = len(trees)
    for k in prange(parts):
        tree, direct = trees[k], sums[k]
        for r in range(k * len(ids) // parts, (k + 1) * len(ids) // parts):
            i = ids[r]
            line = centres[i], slopes[i], weights[i], pole[i], m2[i], m3[i], m4[i]
            _interval(lo[i], hi[i] + 1, False, line, grid, step, params, nodes, tree, direct)
            _interval(0, lo[i], True, line, grid, step, params, nodes, tree, direct)
            _interval(hi[i] + 1, len(grid), True, line, grid, step, params, nodes, tree, direct)


def _compress(ids, centres, slopes, weights, grid, step, plan):
    order, leaf, span, ratio, short = _BLOCK
    angle = np.pi * (np.arange(order) + 0.5) / order
    nodes = 0.5 - 0.5 * np.cos(angle)
    barycentric = np.sin(angle) * (-1.0) ** np.arange(order)

    def transfer(x):
        # Even orders and these child/leaf grids have no coincident nodes.
        weights = barycentric[:, None] / (x[None, :] - nodes[:, None])
        return weights / weights.sum(axis=0, keepdims=True)

    leaves = 1 << ((len(grid) - 1) // leaf).bit_length()
    part_bytes = 8 * (2 * leaves * order + len(grid))
    if part_bytes > _WORKSPACE_BYTES:
        return None
    parts = _PARTS if numba.get_num_threads() > 1 and _PARTS * part_bytes <= _WORKSPACE_BYTES else 1
    trees = np.zeros((parts, 2 * leaves, order))
    sums = np.zeros((parts, len(grid)))
    _fill.for_mode("fast")(
        ids,
        centres,
        slopes,
        weights,
        grid,
        step,
        plan,
        (leaf, span, ratio, short),
        nodes,
        trees,
        sums,
    )
    # The reduction order depends only on the layout, never on scheduling.
    tree, dense = trees[0], sums[0]
    for k in range(1, parts):
        tree += trees[k]
        dense += sums[k]
    width = leaves * leaf
    first = 1
    while width > leaf:
        # Push each interpolant into its two children, then down to the grid.
        left = nodes * ((width // 2 - 1) / (width - 1))
        children = transfer(np.r_[left, 1.0 - left[::-1]])
        tree[first * 2 : first * 4] += (tree[first : 2 * first] @ children).reshape(-1, order)
        width //= 2
        first *= 2
    dense += (tree[leaves:] @ transfer(np.linspace(0.0, 1.0, leaf))).ravel()[: len(grid)]
    return dense


def dense_rows(centres, slopes, weights, grid, tail, target):
    """Return the mask of fully accumulated rows, or decline before writing."""
    step = tail.step
    tolerance = min(2e-11, 1e-7 * step)
    if not np.allclose(grid, grid[0] + step * np.arange(len(grid)), rtol=0, atol=tolerance):
        return None
    node, lo, hi, mode, m2, m3, m4 = window.row_window_plan(tail, centres, slopes)
    _, leaf, span, _, _ = _BLOCK
    eligible = (mode != window._MODE_FAR) & (hi >= lo) & (slopes * step * (leaf - 1) <= span)
    phase = slopes * np.maximum(
        abs(grid[lo.clip(0, len(grid) - 1)] - centres),
        abs(grid[hi.clip(0, len(grid) - 1)] - centres),
    )
    keep = eligible & (phase < VECTOR_SIN_LIMIT)
    ids = np.flatnonzero(keep)
    if (hi[ids] - lo[ids] + 1).sum() < 32 * len(grid):
        return None
    values = _compress(ids, centres, slopes, weights, grid, step, (node, lo, hi, m2, m3, m4))
    if values is None or not np.isfinite(values).all() or np.any(values < 0.0):
        return None
    target += values
    return keep
