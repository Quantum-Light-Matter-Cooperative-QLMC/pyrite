"""Fast final incoherent CPU line scores with automatic node support.

For a uniform grid use the same nearest-node expansion and FFT as the
ordinary window reducer. On coarse grids a well-detuned unresolved line
can use the averaged wing outside |a (E - E_r)| = 100 rad. Keep full
support for off-grid unresolved centres and near phase repeats. This is
an approximation for positive mixtures: the relative error at individual
minima is unbounded. Test margins on the reference mixtures are 1e-3 in
integrated yield and 1e-2 in relative L1. See compute/cpu-fast-math.md.

Validation: node-support-window-tail
"""

import numpy as np
from numba import njit, prange

from ...._math_mode import mode_njit
from . import _node_window as window
from ._vector_sin import VECTOR_SIN_LIMIT

# Cubic interpolant to sinc(sqrt(z)) at the four Chebyshev roots on
# 0 <= z <= pi^2/4. Freeze coefficients instead of fitting at import time.
_C0, _C1, _C2, _C3 = (
    0.9999992370615308,
    -0.1666567650041387,
    0.008313191414376886,
    -0.00018522539324613378,
)
_MIN_ROWS = 512
# Unresolved wing radius [rad] and minimum dephasing [rad] over the window.
_WING = (100.0, 0.5)


@njit(inline="always", cache=True)
def _short_sinc2(y):
    """sinc²(y), absolute error <2e-6 for |y| < 1e5. Exactly one at zero."""
    if y == 0.0:
        return 1.0
    d = y - np.rint(y * (1.0 / np.pi)) * np.pi
    z = d * d
    r = (d / y) * (_C0 + z * (_C1 + z * (_C2 + z * _C3)))
    return r * r


@njit(inline="always", cache=True)
def _add_near(values, grid, inverse, lo, hi, node, centre, slope, weight, moments):
    # Subtract the FFT contribution only inside the retained window.
    near = grid[lo:hi]
    dst = values[lo:hi]
    offset = len(inverse) // 2 - node + lo
    inv = inverse[offset : offset + near.size]
    m2, m3, m4 = moments
    for j in range(near.size):
        q = _short_sinc2(slope * (near[j] - centre))
        h = inv[j]
        dst[j] += weight * (q - (m2 + (m3 + m4 * h) * h) * h * h)


@njit(inline="always", cache=True)
def _full_support(grid, centre, phase, radius, size, wing, guard):
    # A broad window already consumes at least a quarter of the grid.
    if size >= 0.25 * len(grid):
        return True
    if phase <= np.pi / 4:
        return False
    if wing <= 0.0:
        return True
    detuning = abs(phase - np.rint(phase / np.pi) * np.pi)
    return guard > 0.0 and (
        centre < grid[0] or centre > grid[-1] or detuning * (radius + 1.0) < guard
    )


@mode_njit(fast={"contract"}, cache=True, parallel=True, error_model="numpy")
def _pack(centres, slopes, weights, grid, step, inverse, wing, guard, parts, deposits, signal):
    n = len(grid)
    groups = len(parts)
    for k in prange(groups):
        values = parts[k]
        for i in range(len(centres) * k // groups, len(centres) * (k + 1) // groups):
            centre, slope, weight = centres[i], slopes[i], weights[i]
            node = int(np.rint((centre - grid[0]) / step))
            eps = centre - (grid[0] + node * step)
            phase = slope * step
            width = wing if phase > np.pi / 4 and wing > 0 else 100.0
            reach = (abs(eps) + width / slope) / step
            radius = int(np.ceil(min(2.0**52, reach)))
            lo = max(0, min(n, node - radius))
            hi = max(0, min(n, node + radius + 1))
            if _full_support(grid, centre, phase, radius, hi - lo, wing, guard):
                for j in range(n):
                    values[j] += weight * _short_sinc2(slope * (grid[j] - centre))
                continue
            if guard > 0.0 and phase > np.pi / 4:
                # The nearest sample can lie at a zero even on a detuned
                # grid. Compare a conservative wing mass estimate with the
                # central samples of just the rows receiving relaxed support.
                signal[k, 0] += 1.1 * weight / (phase * phase * (radius - 0.5))
                signal[k, 1] += weight * _short_sinc2(slope * (grid[node] - centre))
            m2 = 0.5 / (slope * slope)
            m3 = 2.0 * eps * m2
            m4 = 3.0 * eps * eps * m2
            if hi > lo:
                _add_near(values, grid, inverse, lo, hi, node, centre, slope, weight, (m2, m3, m4))
            deposits[k, 0, node + n] += weight * m2
            deposits[k, 1, node + n] += weight * m3
            deposits[k, 2, node + n] += weight * m4


def _coarse(centres, slopes, weights, grid, tail, target):
    n = len(grid)
    # Restrict both the convolution indices and short sine range before
    # entering compiled code. Keep other rows on the ordinary reducer.
    node = np.rint((centres - grid[0]) / tail.step)
    phase = slopes * np.maximum(abs(grid[0] - centres), abs(grid[-1] - centres))
    keep = (node >= -n) & (node < 2 * n) & (phase < VECTOR_SIN_LIMIT)
    if np.count_nonzero(keep) < _MIN_ROWS:
        return None
    offsets = np.arange(-2 * n, 2 * n + 1) * tail.step
    inverse = np.zeros_like(offsets)
    np.divide(1.0, offsets, out=inverse, where=offsets != 0.0)
    parts = np.zeros((window.REDUCTION_CHUNKS, n))
    deposits = np.zeros((window.REDUCTION_CHUNKS, 3, 3 * n))
    signal = np.zeros((window.REDUCTION_CHUNKS, 2))
    _pack.for_mode("fast")(
        centres[keep],
        slopes[keep],
        weights[keep],
        grid,
        tail.step,
        inverse,
        *_WING,
        parts,
        deposits,
        signal,
    )
    wings, central = signal.sum(axis=0)
    if wings > 0.008 * central:
        return None
    near = parts.sum(axis=0)
    moments = deposits.sum(axis=0)
    if not np.isfinite(near).all() or not np.isfinite(moments).all():
        return None
    target += near
    tail._dep[0] += moments
    return keep


def _single_target(tail, weights, targets, target_ids):
    return (
        isinstance(tail, window.NodeTail)
        and tail.resolved_only
        and tail.x_c == window.DEFAULT_NODE_SUPPORT_CUTOFF
        and len(tail._dep) == 1
        and len(weights) == len(targets) == 1
        and target_ids == (0,)
    )


def try_accumulate(centres, slopes, weights, grid, targets, tail, target_ids):
    """Score eligible rows, leaving a declined call completely untouched."""
    if not _single_target(tail, weights, targets, target_ids):
        return False
    if 32 <= len(grid) <= 2048 and len(centres) >= _MIN_ROWS:
        score = _coarse
    elif len(grid) >= 4096 and len(centres) >= 32:
        from ._fast_dense import dense_rows

        score = dense_rows
    else:
        return False
    w = np.asarray(weights[0])
    slopes = np.asarray(slopes)
    if not all(v.dtype == np.float64 and np.isfinite(v).all() for v in (grid, centres, slopes, w)):
        return False
    if np.min(slopes) < 1e-100 or np.min(w) < 0:
        return False
    keep = score(centres, slopes, w, grid, tail, targets[0])
    if keep is None:
        return False
    if not np.all(keep):
        rest = ~keep
        window._accumulate_cpu(
            centres[rest], slopes[rest], [w[rest]], grid, targets, tail, target_ids
        )
    return True
