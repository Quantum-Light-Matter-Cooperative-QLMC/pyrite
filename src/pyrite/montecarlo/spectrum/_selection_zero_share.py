"""Exact zero support for reflection-selection share scoring.

Never apply to ordinary continuum, adaptive monitors, or a nonzero share.
Coverage, fallback accounting and attenuation/geometry validation must run
before the shortcut. This scope is local to a single selection replay.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_TRIAL: ContextVar[dict | None] = ContextVar("selection_zero_share_trial", default=None)
_SHARE: ContextVar[bool] = ContextVar("selection_zero_share_active", default=False)


#: ``PYRITE_BREM_ZERO_SHARE`` values forwarded to remote jobs; unset means ``1``.
ZERO_SHARE_VALUES = ("0", "1")


def zero_share_enabled():
    """Production default on; empty counts as unset, any other value than ``1`` disables.

    Values are stripped like remote forwarding, so a submitter and its job agree.
    """
    return (os.environ.get("PYRITE_BREM_ZERO_SHARE", "").strip() or "1") == "1"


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
    """Restrict the shortcut to tabled-only track-length share scoring."""
    token = _SHARE.set(bool(enabled))
    try:
        yield
    finally:
        _SHARE.reset(token)


def _record(stats, reason):
    stats[reason] = stats.get(reason, 0) + 1


def _support_summary(staged, bounds, xp):
    """Exact DDCS support in an enclosing interval of incident brackets."""
    support = np.any(staged.table.scaled_ddcs_mb_sr != 0, axis=(1, 2))
    if not support.any():
        return "all_zero", 0
    if support.all():
        return "all_nonzero", int(support.size)
    from .brem_bremslib import _incident_bracket

    # The actual backend bracket at the extrema encloses every row used by
    # the monotone log(T) search. Include both adjacent incident nodes.
    _, _, row, _ = _incident_bracket(staged, bounds)
    lo, hi = map(int, row.tolist())
    return f"rows_{lo}_{hi + 1}", int(np.count_nonzero(support[lo : hi + 2]))


def _support_refusal(comp, staged, covers, energy, xp, stats):
    """Keep coverage refusals distinct from actual nonzero DDCS support."""
    if not comp:
        return "empty_composition"
    for element, _ in comp:
        if element not in staged or not covers.get(element, False):
            return f"uncovered:{element}"
    # One pair of extrema for all elements; no geometry reductions on refusal.
    bounds = xp.stack((energy.min(), energy.max()))
    nonzero = False
    for element, _ in comp:
        interval, count = _support_summary(staged[element], bounds, xp)
        _record(stats, f"support:{element}:{interval}:nonzero={count}")
        nonzero |= count != 0
    return "nonzero_support" if nonzero else None


def _safe_arrays(arrays, xp):
    # Restrict the initial qualification to finite, comfortably representable
    # values. This also avoids hiding NaN from a malformed geometry or source.
    return all(bool(xp.all(xp.isfinite(a) & (xp.abs(a) < 1e100))) for a in arrays)


def _unsupported_reason(options, rows, photons):
    model, plasma, band, isotropic, n, groove = options
    energy = rows[0]
    if model != "bremslib":
        return "unsupported_model"
    if band is not None or isotropic is not None:
        return "unsupported_estimator"
    if groove is not None or photons[2]:
        return "unsupported_geometry"
    if not np.isfinite(plasma) or not 0 <= plasma < 1e100:
        return "unsafe_plasma"
    if not energy.size or not np.isfinite(n) or n <= 0:
        return "empty_or_invalid_population"
    if energy.dtype != np.dtype(np.float64):
        return "unsupported_precision"
    return None


def _domain_refusal(rows, photons, comp, xp):
    energy, length, cosine, start, end = rows
    grid, mu, _ = photons
    if not _safe_arrays((energy, length, cosine, start, end, grid, mu), xp):
        return "unsafe_arrays"
    if not bool(xp.all((energy > 0) & (length >= 0))) or not bool(xp.all(grid > 0)):
        return "unsafe_domain"
    # Negative optical depths can produce infinities even with finite inputs.
    if not all(bool(xp.all(a >= 0)) for a in (start, end, mu)):
        return "unsafe_optical_depth"
    if any(not np.isfinite(density) or not 0 <= density < 1e100 for _, density in comp):
        return "unsafe_density"
    return None


def zero_share_spectrum(comp, staged, covers, *, rows, photons, options, xp):
    """Return an exact zero spectrum, or None to run the original estimator.

    Called only after attenuation, geometry and fallback setup. The coupled
    expected-value wrapper also checks its transport partition and plasma
    before calling this scorer. On the guarded FP64 domain its dielectric
    factor is finite (in [0, 1]), so it cannot turn zero DDCS into nonzero.
    No tolerance or observed yield is used.
    """
    stats = _TRIAL.get()
    if stats is None:
        if not _SHARE.get() or xp.__name__ != "cupy":
            return None
        if not zero_share_enabled():
            return None
        stats = {}
    if not _SHARE.get():
        _record(stats, "outside_share_scope")
        return None
    reason = _unsupported_reason(options, rows, photons)
    if reason is None:
        # Validate incident energies before computing their interpolation bounds.
        if not _safe_arrays((rows[0],), xp):
            reason = "unsafe_arrays"
    if reason is None:
        reason = _support_refusal(comp, staged, covers, rows[0], xp, stats)
    if reason is None:
        reason = _domain_refusal(rows, photons, comp, xp)
    if reason is not None:
        _record(stats, reason)
        return None
    _record(stats, "zero_support")
    return xp.zeros(photons[0].size, dtype=xp.float64)
