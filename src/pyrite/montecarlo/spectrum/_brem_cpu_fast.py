"""Thin covered final CPU BremsLib spectra in fast math.

The differential cross section carries a factor 1/k. Interpolate k times
the density on smooth intervals, keeping the original photon nodes [eV].
Each row's support ends at its electron energy T. Restore that interval
with the original cell expression, including the value at k = T. The limit
of one sample per node is the original photon-tile sum.

Qualification targets on the positive reference fixtures: <1e-3 change in
integrated yield and <1e-2 relative L1. These are spectrum tests, not a
pointwise guarantee at a weak feature. See compute/cpu-fast-math.md.

Validation: bremslib-angular-model, segment-escape-average, dielectric-suppression
"""

import numpy as np
from numba import njit

from . import _brem_cpu_fused as fused


@njit(inline="always", cache=True)
def _cell(r, j, rows, weights, energy, mu, table):
    """One covered row at one physical photon node, in composition order."""
    k = energy[j]
    reduced = fused._reduced(r, k, rows)
    if reduced < 0:
        return 0.0
    transmission = fused._transmission(r, j, rows, mu)
    suppression = fused._suppression(k, rows[8][r], table[2])
    value = 0.0
    for el in range(len(weights)):
        bracket = fused._lower_node(reduced, table[0][el])
        cross = fused._cross_section(el, r, k, reduced, rows, table, bracket)
        value += weights[el, r] * ((cross * suppression) * transmission)
    return value


@njit(cache=True)
def _restore(sampled, ids, rows, weights, energy, mu, table):
    coarse = energy[ids]
    result = np.empty_like(energy)
    for i in range(len(ids) - 1):
        left = ids[i]
        right = ids[i + 1]
        result[left] = sampled[i]
        for j in range(left + 1, right):
            beta = (energy[j] - energy[left]) / (energy[right] - energy[left])
            result[j] = (
                (1.0 - beta) * energy[left] * sampled[i] + beta * energy[right] * sampled[i + 1]
            ) / energy[j]
    result[ids[-1]] = sampled[-1]

    # The right endpoint of a row's cutoff interval contributes zero for
    # that row. Subtract its left endpoint ramp, then add only allowed cells.
    for r in range(weights.shape[1]):
        cutoff = rows[0][r]
        i = np.searchsorted(coarse, cutoff, side="right") - 1
        if i < 0 or i == len(ids) - 1:
            continue
        left = ids[i]
        right = ids[i + 1]
        if right == left + 1:
            continue
        origin = _cell(r, left, rows, weights, energy, mu, table)
        slope = origin * energy[left] / (energy[right] - energy[left])
        for j in range(left + 1, right):
            result[j] -= slope * (energy[right] - energy[j]) / energy[j]
            if energy[j] <= cutoff:
                result[j] += _cell(r, j, rows, weights, energy, mu, table)
    return result


def _edge_bins(energy, mu):
    """Keep opacity jumps and changes of log slope in any absorbing layer."""
    steps = np.diff(np.log(energy))
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = np.diff(np.log(np.maximum(mu, 1e-300)), axis=1) / steps
        kink = np.abs(np.diff(slopes, axis=1)) > 1.0
    # Avoid interpolating through an isolated large gap or a pair whose
    # log spacing rounded to zero. Include both sides of each discontinuity.
    jumps = (steps > 0.01) | (steps <= 0) | np.any(np.abs(slopes) > 5.0, axis=0)
    jumps[1:] |= np.any(kink, axis=0)
    return np.flatnonzero(jumps)


def _sample_indices(energy, mu):
    edges = _edge_bins(energy, mu)
    extra = (edges[:, None] + np.arange(-1, 3)).clip(0, len(energy) - 1)
    return np.unique(np.r_[np.arange(0, len(energy), 8), extra.ravel(), len(energy) - 1])


def _sample(ids, rows, weights, energy, mu, table):
    sampled = np.zeros(len(ids))
    fused._spectrum_photon_tiles(
        rows, weights, energy[ids], np.ascontiguousarray(mu[:, ids]), table, 0, sampled
    )
    return sampled


def _interpolate(rows, weights, energy, mu, table):
    ids = _sample_indices(energy, mu)
    if len(ids) * 2 >= len(energy):
        return None
    sampled = _sample(ids, rows, weights, energy, mu, table)
    result = _restore(sampled, ids, rows, weights, energy, mu, table)
    return _refine(result, ids, rows, weights, energy, mu, table)


def _refine(result, ids, rows, weights, energy, mu, table):
    result[energy > np.max(rows[0])] = 0.0
    # Rescore the vicinity of a broad maximum. A sampled maximum cannot
    # rule out features narrower than the coarse lattice.
    peak = result.max()
    if peak > 0.0:
        refine = np.setdiff1d(np.flatnonzero(result >= 0.995 * peak), ids, assume_unique=True)
        if refine.size:
            result[refine] = _sample(refine, rows, weights, energy, mu, table)
    return result


def try_spectrum(rows, weights, energy, mu, table, out):
    """Add the complete nonnegative trial or leave the caller's sum untouched."""
    if (
        len(energy) < 512
        or weights.shape[1] < 16
        or energy[0] <= 0.0
        or not np.all(np.diff(energy) > 0.0)
        or not np.isfinite(energy[-1])
        or not np.isfinite(rows[0]).all()
        or not np.isfinite(weights).all()
        or np.any(weights < 0.0)
        or not np.isfinite(mu).all()
        or np.any(mu < 0.0)
    ):
        return False
    result = _interpolate(rows, weights, energy, mu, table)
    if result is None or not np.isfinite(result).all() or np.any(result < 0.0):
        return False
    out += result
    return True
