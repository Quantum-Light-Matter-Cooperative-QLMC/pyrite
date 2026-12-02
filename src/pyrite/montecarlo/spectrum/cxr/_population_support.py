"""Experimental high-energy support pruning for additive GPU bin means.

For a line w sinc(a (E-r))**2 (sinc here is sin(x)/x), the density beyond
c > r is bounded by w / (a*a*(E-r)**2). Integration to the final common bin
edge b gives w/a**2 * (b-c)/((c-r)*(b-r)). The central half-lobe supplies
an independent lower bound on the captured mass: sinc(x)**2 >= 4/pi**2
for |x| <= pi/2. Sum the bounds over each nonnegative line flush. The same
relative bound then holds for sums of flushes and positive copy weights.

No new nodes, altered bin edges, renormalization, resonance removal, or
mass-screen pass. This bounds *omitted physical sinc mass*, not the numerical
error of the existing near/far approximations or relative error in a weak bin.
Private opt-in for fixed-domain replay; not a serialized physics policy yet.

Fourier and segmented-Fourier flushes keep the full axis. #1572 measured no
gain there: resonance-population grids (#1243) end below positive-weight
centres, so no prefix is certified, and the Fourier period is set by the
line-width clearance rather than the band span.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite, pi
from typing import Any

import numpy as np

from ...._backend import xp


@dataclass(frozen=True, slots=True)
class Prefix:
    bins: int
    relative_bound: float
    reason: str


_ACTIVE: ContextVar[dict[str, Any] | None] = ContextVar("cxr_population_support", default=None)
# Account for ordinary floating-point summation/rounding; not interval arithmetic.
_SAFETY = 1.01
_MIN_SAVED = 0.10
_MIN_BINS = 128
_AUTO_SPARSE_PAIRS = 1_000_000_000


@contextmanager
def population_support_override(relative_mass_tol: float):
    """Enable experimental pruning in this context, yielding scalar telemetry.

    Scope this to production bin reductions only, never grid construction,
    adaptive sampling, or reflection selection. Off by default.
    """
    tol = float(relative_mass_tol)
    if not isfinite(tol) or not 0.0 < tol <= 0.01:
        raise ValueError("population support tolerance must be in (0, 0.01]")
    stats: dict[str, Any] = {
        "relative_mass_tol": tol,
        "flushes": 0,
        "pruned_flushes": 0,
        "pairs_full": 0,
        "pairs_reduced": 0,
        "max_relative_bound": 0.0,
        "reasons": {},
        "methods": {},
    }
    token = _ACTIVE.set(stats)
    try:
        yield stats
    finally:
        _ACTIVE.reset(token)


def _envelopes(e, a, w, xp):
    # Near/far kernels can stage their line columns as FP32 even when REAL is
    # FP64. Bound both the original values and their FP32 representations.
    e, a, w = (xp.asarray(x, dtype=xp.float64) for x in (e, a, w))
    ef, af, wf = (x.astype(xp.float32).astype(xp.float64) for x in (e, a, w))
    return (
        xp.minimum(e, ef),
        xp.maximum(e, ef),
        xp.minimum(a, af),
        xp.maximum(a, af),
        xp.minimum(w, wf),
        xp.maximum(w, wf),
    )


def _lower_mass(e_lo, e_hi, a_hi, w_lo, bottom, top, xp):
    half = (pi / 2.0) / a_hi
    lo = xp.maximum(bottom, e_hi - half)
    hi = xp.minimum(top, e_lo + half)
    return float(xp.sum(w_lo * xp.maximum(hi - lo, 0.0), dtype=xp.float64)) * (4.0 / pi**2)


def _tail_ratio(cut, top, e_hi, q, lower, xp):
    distance = cut - e_hi
    if bool(xp.any(distance <= 0.0)):
        return float("inf")
    # (top-cut)/(top-r) <= 1; evaluating the finite-window bound avoids
    # subtracting nearly equal reciprocals and is tighter near the last bin.
    upper = float(xp.sum((q / distance) * ((top - cut) / (top - e_hi)), dtype=xp.float64))
    return _SAFETY * upper / lower


def _search_prefix(edges, center, high, ratio, top, e_hi, q, lower, relative_mass_tol, xp):
    """Refine the certified upper bracket with a bounded search."""
    # Keep a certified upper bracket. A bounded search is adequate: the goal
    # is saved work, not the exact minimum number of bins.
    low = max(1, int(xp.searchsorted(edges, xp.asarray(center), side="right")))
    for _ in range(8):
        if low >= high:
            break
        mid = (low + high) // 2
        candidate = _tail_ratio(float(edges[mid]), top, e_hi, q, lower, xp)
        if isfinite(candidate) and 0.0 <= candidate <= relative_mass_tol:
            high, ratio = mid, candidate
        else:
            low = mid + 1
    return high, ratio


def plan_prefix(e, a, w, edges, relative_mass_tol, *, xp=np):
    """Return a common-grid prefix length, or the unchanged full axis.

    ``edges`` are actual bin edges, not energy nodes. Every positive-weight
    center (including a center above the grid) is protected. This is stricter
    than an integrated-mass-only rule, which could drop a narrow weak line.
    """
    n = int(edges.size) - 1
    full = Prefix(n, 0.0, "full")
    if n < _MIN_BINS or int(e.size) == 0:
        return Prefix(n, 0.0, "small")
    if e.ndim != 1 or a.shape != e.shape or w.shape != e.shape:
        return Prefix(n, 0.0, "shape")
    bottom, top = float(edges[0]), float(edges[-1])
    if not isfinite(bottom) or not isfinite(top) or bottom >= top:
        return Prefix(n, 0.0, "axis")
    e_lo, e_hi, a_lo, a_hi, w_lo, w_hi = _envelopes(e, a, w, xp)
    valid = xp.isfinite(e_lo) & xp.isfinite(e_hi) & xp.isfinite(a_hi) & xp.isfinite(w_hi)
    if not bool(xp.all(valid & (a_lo > 0.0) & (w_lo >= 0.0))):
        return Prefix(n, 0.0, "invalid_lines")
    # Zero-weight lines cannot affect support or the lower bound.
    positive = w_hi > 0.0
    if not bool(xp.any(positive)):
        return Prefix(n, 0.0, "zero_mass")
    e_lo, e_hi, a_lo, a_hi, w_lo, w_hi = (x[positive] for x in (e_lo, e_hi, a_lo, a_hi, w_lo, w_hi))
    high = int(n * (1.0 - _MIN_SAVED))
    center = float(xp.max(e_hi))
    if high < 1 or float(edges[high]) <= center:
        return Prefix(n, 0.0, "center")
    lower = _lower_mass(e_lo, e_hi, a_hi, w_lo, bottom, top, xp)
    if not isfinite(lower) or lower <= 0.0:
        return Prefix(n, 0.0, "no_lower_bound")
    q = (w_hi / a_lo) / a_lo
    ratio = _tail_ratio(float(edges[high]), top, e_hi, q, lower, xp)
    if not isfinite(ratio) or ratio < 0.0 or ratio > relative_mass_tol:
        return Prefix(n, 0.0, "tail")
    high, ratio = _search_prefix(
        edges, center, high, ratio, top, e_hi, q, lower, relative_mass_tol, xp
    )
    if high >= n:
        return full
    return Prefix(high, ratio, "pruned")


def _record(stats, plan, n, lines, method):
    stats["flushes"] += 1
    stats["pruned_flushes"] += int(plan.bins < n)
    stats["pairs_full"] += n * lines
    stats["pairs_reduced"] += plan.bins * lines
    stats["max_relative_bound"] = max(stats["max_relative_bound"], plan.relative_bound)
    for key, value in (("reasons", plan.reason), ("methods", method)):
        counts = stats[key]
        counts[value] = counts.get(value, 0) + 1


def reduce_supported_bins(reduce, e, a, w, edges, inv_width, *, out, method, fourier_axis):
    """Reduce a certified prefix in-place, preserving the original edges.

    The existing reducer remains responsible for its own approximation error.
    Keep the full-axis near/far dispatch (including auto->sparse). Fourier and
    segmented Fourier are untouched in this initial implementation.
    """
    stats = _ACTIVE.get()
    if stats is None:
        return reduce(e, a, w, edges, inv_width, out=out, method=method, fourier_axis=fourier_axis)
    n, lines = int(inv_width.size), int(e.size)
    if method not in {"auto", "sparse", "tree"}:
        plan = Prefix(n, 0.0, "unsupported_method")
    else:
        plan = plan_prefix(e, a, w, edges, stats["relative_mass_tol"], xp=xp)
    _record(stats, plan, n, lines, method)
    if plan.bins == n:
        return reduce(e, a, w, edges, inv_width, out=out, method=method, fourier_axis=fourier_axis)
    # Match the full-grid dispatch rule in run_bin_mean_reduction_kernel.
    if method == "auto" and n * lines >= _AUTO_SPARSE_PAIRS:
        method = "sparse"
    stop = plan.bins
    reduce(
        e,
        a,
        w,
        edges[: stop + 1],
        inv_width[:stop],
        out=out[:stop],
        method=method,
        fourier_axis=None,
    )
    return out
