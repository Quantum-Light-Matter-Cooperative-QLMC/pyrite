"""Experimental exact zero support for reflection-selection share scoring.

Never apply to ordinary continuum, adaptive monitors, or a nonzero share.
Coverage, fallback accounting and attenuation/geometry validation must run
before the shortcut. This scope is local to a single selection replay.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_TRIAL: ContextVar[dict | None] = ContextVar("selection_zero_share_trial", default=None)
_SHARE: ContextVar[bool] = ContextVar("selection_zero_share_active", default=False)


@contextmanager
def zero_share_trial():
    """Collect admission diagnostics for an explicitly enabled replay."""
    stats: dict[str, int] = {}
    token = _TRIAL.set(stats)
    try:
        yield stats
    finally:
        _TRIAL.reset(token)


@contextmanager
def selection_share_scope(enabled):
    """Restrict the trial to an uncoupled, tabled-only share scorer."""
    token = _SHARE.set(bool(enabled))
    try:
        yield
    finally:
        _SHARE.reset(token)


def _record(stats, reason):
    stats[reason] = stats.get(reason, 0) + 1


def _zero_support(staged, energy, xp):
    """Require exact zero DDCS on every incident interpolation row in use."""
    support = np.any(staged.table.scaled_ddcs_mb_sr != 0, axis=(1, 2))
    if not support.any():
        return True
    if support.all():
        return False
    from .brem_bremslib import _incident_bracket

    # The actual backend bracket at the extrema encloses every row used by
    # the monotone log(T) search. Include both adjacent incident nodes.
    bounds = xp.stack((energy.min(), energy.max()))
    _, _, row, _ = _incident_bracket(staged, bounds)
    lo, hi = map(int, row.tolist())
    return not bool(support[lo : hi + 2].any())


def _covered_zero(comp, staged, covers, energy, xp):
    return all(
        element in staged
        and covers.get(element, False)
        and _zero_support(staged[element], energy, xp)
        for element, _ in comp
    )


def _safe_arrays(arrays, xp):
    # Restrict the initial qualification to finite, comfortably representable
    # values. This also avoids hiding NaN from a malformed geometry or source.
    return all(bool(xp.all(xp.isfinite(a) & (xp.abs(a) < 1e100))) for a in arrays)


def zero_share_spectrum(comp, staged, covers, *, rows, photons, options, xp):
    """Return an exact zero spectrum, or None to run the original estimator.

    Called only after strict attenuation and fallback setup. Initial trial
    supports ordinary FP64 uncoupled spectra, with finite geometry and a
    positive normalization. No tolerance or observed yield is used.
    """
    stats = _TRIAL.get()
    if stats is None or not _SHARE.get():
        return None
    energy, length, cosine, start, end = rows
    grid, mu, layer_mu = photons
    model, plasma, band, isotropic, n, groove = options
    if (
        model != "bremslib"
        or plasma
        or band is not None
        or isotropic is not None
        or groove is not None
        or layer_mu
        or n <= 0
        or not energy.size
        or energy.dtype != np.dtype(np.float64)
    ):
        _record(stats, "unsupported")
        return None
    if not comp or not _covered_zero(comp, staged, covers, energy, xp):
        _record(stats, "nonzero_or_uncovered")
        return None
    if not _safe_arrays((energy, length, cosine, start, end, grid, mu), xp):
        _record(stats, "unsafe_arrays")
        return None
    if not bool(xp.all((energy > 0) & (length >= 0))) or not bool(xp.all(grid > 0)):
        _record(stats, "unsafe_domain")
        return None
    if any(not np.isfinite(density) or not 0 <= density < 1e100 for _, density in comp):
        _record(stats, "unsafe_density")
        return None
    _record(stats, "zero_support")
    return xp.zeros(grid.size, dtype=xp.float64)
