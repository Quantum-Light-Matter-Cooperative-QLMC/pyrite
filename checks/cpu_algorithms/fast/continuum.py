"""Audit-only stride-16 variations on production continuum sampling."""

import numpy as np

from pyrite.montecarlo.spectrum import _brem_cpu_fast as fast


def smooth_below_cutoffs(E, ids, sampled, z, lowest):
    # Four-point Lagrange interpolation of log(k*y) against log(k).
    # Only stencils with all rows active and similar node spacings.
    idx = np.searchsorted(ids, np.arange(len(E)), side="right") - 1
    candidate = np.flatnonzero((idx >= 1) & (idx + 2 < len(ids)) & (E < lowest))
    if not len(candidate):
        return 0
    intervals = idx[candidate]
    stencil = intervals[:, None] + np.arange(-1, 3)[None, :]
    loc = ids[stencil]
    x = np.log(E[loc])
    d = np.diff(x, axis=1)
    ok = (
        (E[loc[:, -1]] < lowest)
        & (d.max(axis=1) < 1.5 * d.min(axis=1))
        & (sampled[stencil].min(axis=1) > 0.0)
        & (candidate != loc[:, 1])
    )
    if not np.any(ok):
        return 0
    mid = candidate[ok]
    X = x[ok]
    log_values = np.log(E[loc[ok]] * sampled[stencil[ok]])
    r = np.zeros(len(mid))
    for j in range(4):
        L = np.ones(len(mid))
        for i in range(4):
            if i != j:
                L *= (np.log(E[mid]) - X[:, i]) / (X[:, j] - X[:, i])
        r += L * log_values[:, j]
    z[mid] = np.exp(r) / E[mid]
    return len(mid)


def smooth(rows, weights, energy, mu, table, *, anchors):
    """Interpolate log(k*y) cubically below the lowest electron cutoff."""
    jumps = fast._edge_bins(energy, mu)
    halo = (jumps[:, None] + np.arange(-16, 18)).clip(0, len(energy) - 1)
    border = np.flatnonzero(energy >= 0.95 * rows[0].max())
    extra = np.r_[halo.ravel(), border]
    if anchors:
        locations = (
            np.unique(table[0])[:, None] * np.quantile(rows[0], [0.25, 0.5, 0.75])[None, :]
        ).ravel()
        near = np.searchsorted(energy, locations)
        extra = np.r_[extra, (near[:, None] + np.arange(-1, 2)).clip(0, len(energy) - 1).ravel()]
    ids = np.unique(np.r_[np.arange(0, len(energy), 16), extra, len(energy) - 1])
    sampled = fast._sample(ids, rows, weights, energy, mu, table)
    result = fast._restore(sampled, ids, rows, weights, energy, mu, table)
    smooth_below_cutoffs(energy, ids, sampled, result, rows[0].min())
    return fast._refine(result, ids, rows, weights, energy, mu, table)
