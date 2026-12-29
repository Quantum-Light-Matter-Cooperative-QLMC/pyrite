"""Photon grid sampling for opt-in final BremsLib spectra.

The table removes the leading 1/k factor of the differential cross
section. Interpolate k times the summed photon density at k in eV.
The CPU repairs individual rows across their cutoffs. The FP64 CuPy
route instead keeps both original nodes bracketing every row cutoff,
then directly evaluates intervals with large changes in slope or near
the peak. With no gaps, this returns the original nodal sum.

Validation: gpu-continuum-interpolation
"""

import numpy as np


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


def sample_indices(energy, mu):
    """Every eighth node, the final node and the neighbors of opacity edges."""
    edges = _edge_bins(energy, mu)
    extra = (edges[:, None] + np.arange(-1, 3)).clip(0, len(energy) - 1)
    return np.unique(np.r_[np.arange(0, len(energy), 8), extra.ravel(), len(energy) - 1])


def _device_plan(xp, kinetic_keV, photons):
    grid, mu, layers = photons
    if (
        layers
        or mu is None
        or grid.ndim != 1
        or grid.shape != mu.shape
        or not 2048 <= grid.size <= 2**18
        or grid.size * kinetic_keV.size < 64_000_000
    ):
        return None
    # The caller has checked finite positive electron energies and finite
    # nonnegative opacities. Use the same FP64 eV comparison as row_values.
    grid = xp.asarray(grid, dtype=np.float64)
    energy = xp.asnumpy(grid)
    steps = np.diff(energy)
    if not (1.0 <= energy[0] < energy[-1] <= 1e10 and steps.max() <= 1.1 * steps.min()):
        return None

    # Sentinels handle cutoffs outside the grid. If k == T, the cell at k
    # is still supported. searchsorted(right) locates the first zero.
    keep = np.zeros(energy.size + 2, dtype=bool)
    tile = 1 << 18
    for start in range(0, kinetic_keV.size, tile):
        tips = xp.asarray(kinetic_keV[start : start + tile], dtype=np.float64) * 1000.0
        ends = xp.asnumpy(xp.searchsorted(grid, tips, side="right"))
        keep[ends] = True
        keep[ends + 1] = True
        if np.count_nonzero(keep[1:-1]) * 2 >= energy.size:
            return None
    keep = keep[1:-1]
    keep[sample_indices(energy, xp.asnumpy(mu)[None, :])] = True
    ids = np.flatnonzero(keep)
    return (energy, ids) if ids.size * 2 < energy.size else None


def _refine(energy, ids, values):
    """Rescore entire gaps. A secant change estimates curvature, without bounding it."""
    e = energy[ids]
    steps = np.diff(e)
    slopes = np.diff(e * values) / steps
    changes = np.abs(np.diff(slopes))
    # A linear interpolant of F=k*Y has error <= h² max|F''|/8. Use
    # both adjacent secants, a safety factor of two and the smaller k.
    nearby = np.maximum(np.r_[np.inf, changes], np.r_[changes, np.inf])
    estimate = nearby * steps / (4 * e[:-1])
    peak = values.max()
    limit = np.minimum(1e-7 * peak, 1e-5 * np.minimum(values[1:], values[:-1]))
    exact = (estimate >= limit) | (np.maximum(values[1:], values[:-1]) >= 0.995 * peak)
    mask = np.r_[np.repeat(exact, np.diff(ids)), False]
    mask[ids] = False
    return np.flatnonzero(mask)


def try_device_spectrum(xp, kinetic_keV, photons, score):
    """Return a complete final spectrum or decline. Sample the original evaluator.

    Validation: gpu-continuum-interpolation
    """
    plan = _device_plan(xp, kinetic_keV, photons)
    if plan is None:
        return None
    energy, ids = plan
    grid, mu, layers = photons

    def sample(indices):
        idx = xp.asarray(indices)
        return xp.asnumpy(score((grid[idx], mu[idx], layers)))

    values = sample(ids)
    if not np.all(np.isfinite(values) & (values >= 0)) or values.max() == 0:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        extra = _refine(energy, ids, values)
        out = np.interp(energy, energy[ids], energy[ids] * values) / energy
    out[ids] = values
    if extra.size:
        out[extra] = sample(extra)
    if not np.all(np.isfinite(out) & (out >= 0)):
        return None
    return xp.asarray(out)
