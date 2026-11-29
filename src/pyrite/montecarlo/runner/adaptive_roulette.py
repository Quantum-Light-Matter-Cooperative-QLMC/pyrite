"""Pilot-aware, draw-independent adaptive precision for line roulette.

Validation: line-scoring-roulette
"""

from math import hypot, isfinite, sqrt

import numpy as np

from ..._line_roulette import (
    ADAPTIVE_ROULETTE_MODEL,
    REFERENCE_ROULETTE_MODEL,
    LineRoulette,
    adaptive_roulette_grid_band,
    reference_roulette_band,
)


def roulette_rse_bound(analog: float | None, ess: float, floor: float | None) -> float | None:
    """Bound the conditional roulette variance using p_i >= floor.

    For full-profile masses m_i, ESS = (sum m_i)**2 / sum m_i**2.
    The extra conditional relative variance is at most (1/floor - 1)/ESS.
    Adding the analog plug-in variance does not certify unseen tails or bins.
    """
    if floor is None or floor == 1.0 or analog is None:
        return analog
    if ess <= 0.0:
        return None
    return hypot(analog, sqrt((1.0 - floor) / floor / ess))


class PilotRouletteVariance:
    """Conditional variance on the monitor's folded analog masses.

    Hold only the leading pilot, then accumulate low-stratum squared masses.
    The caller folds decision segments (never speculative transport chunks),
    so truncation and brem-prefix replays cannot charge unretained histories.
    No roulette uniform is consumed. The production screen may round masses
    differently; its achieved RSE is checked separately after scoring.
    """

    def __init__(self, policy: LineRoulette, maximum: int):
        self.policy = policy
        self._pilot = np.empty(min(policy.pilot_histories, maximum), dtype=np.float64)
        self._pilot_count = 0
        self.threshold: float | None = None
        self.low_squared = 0.0
        self.at_floor = 0

    def fold(self, values: np.ndarray) -> None:
        """Add the next contiguous segment of realized primary masses."""
        take = min(values.size, self.policy.pilot_histories - self._pilot_count)
        if take:
            stop = self._pilot_count + take
            self._pilot[self._pilot_count : stop] = values[:take]
            self._pilot_count = stop
        later = values[take:]
        if not later.size:
            return
        if self.threshold is None:
            self.threshold = float(np.quantile(self._pilot, 1.0 - self.policy.keep_fraction))
            self._pilot = np.empty(0, dtype=np.float64)
        if self.policy.floor == 1.0:
            return
        low = later[(later > 0.0) & (later < self.threshold)]
        self.at_floor += int(low.size)
        self.low_squared += float(low @ low)

    @property
    def added_variance(self) -> float:
        """Conditional variance of the sum (before dividing by N squared)."""
        return (1.0 - self.policy.floor) / self.policy.floor * self.low_squared

    def roulette_rse(self, total: float) -> float | None:
        return None if total <= 0.0 else sqrt(self.added_variance) / total

    def relative_se(self, analog: float | None, total: float) -> float | None:
        extra = self.roulette_rse(total)
        return None if analog is None or extra is None else hypot(analog, extra)

    def status(self, moments, elapsed_s):
        """Report the conditional plug-in estimate and the older floor bound."""
        analog = moments.relative_se()
        combined = self.relative_se(analog, moments.total)
        fom = None
        if combined and elapsed_s is not None and elapsed_s > 0.0:
            fom = 1.0 / (combined * combined * elapsed_s)
        return {
            "adaptive_roulette_model": ADAPTIVE_ROULETTE_MODEL,
            "roulette_probability_floor": self.policy.floor,
            "roulette_pilot_histories": self.policy.pilot_histories,
            "roulette_threshold": self.threshold,
            "roulette_primaries_at_floor": self.at_floor,
            "roulette_added_mass_variance": self.added_variance,
            "relative_se_analog": analog,
            "relative_se_roulette": self.roulette_rse(moments.total),
            "relative_se_floor_bound": roulette_rse_bound(
                analog, moments.effective_sample_size(), self.policy.floor
            ),
            "figure_of_merit": fom,
        }


def _production_domain_status(case, screen):
    """Check the actual mass-screen band against the invariant policy band."""
    expected = adaptive_roulette_grid_band(case)
    if expected is None:
        return {}
    band = screen.get("screen_band_eV")
    matches = band is not None and tuple(band) == expected
    return {
        "monitor_screen_band_eV": list(expected),
        "production_screen_band_eV": band,
        "production_screen_band_matches": matches,
    }


def _passes_rse(value, target) -> bool:
    return value is not None and isfinite(value) and value <= target


def reconcile_roulette_precision(sampling, output, *, case=None):
    """Check the final screen without rewriting the actual transport decision.

    Near the pilot threshold, rounding can move a history between strata.
    Preserve the monitor RSE and stop reason, record the production estimate,
    and mark the result limited if the production estimate misses its target
    or the reference screen changed its band. The reference-band model also
    checks the production-domain mass RSE under the same draws.
    This is a post-score diagnostic, not a new stopping decision or coverage
    guarantee. No analog or fixed-count record is modified.
    """
    status = sampling.get("statistics", {}).get("cxr", {})
    if status.get("adaptive_roulette_model") != ADAPTIVE_ROULETTE_MODEL:
        return sampling
    screen = output.get("line_roulette", {})
    domain = _production_domain_status(case, screen) if case is not None else {}
    reference = screen.get("mass_rse_combined")
    target = status.get("target_rse", sampling["target_rse"])
    model = (case.get("line_roulette") or {}).get("model") if case is not None else None
    reference_mode = model == REFERENCE_ROULETTE_MODEL or (
        case is not None and reference_roulette_band(case) is not None
    )
    actual = screen.get("production_mass_rse_combined") if reference_mode else reference
    passed = _passes_rse(actual, target) and _passes_rse(reference, target)
    if reference_mode:
        domain["production_reference_relative_se"] = reference
        domain["production_scoring_band_eV"] = screen.get("scoring_band_eV")
    status = {
        **status,
        **domain,
        "production_relative_se": actual,
        "production_precision_passes": passed,
    }
    limited = not passed or not domain.get("production_screen_band_matches", True)
    return {
        **sampling,
        "statistics": {**sampling["statistics"], "cxr": status},
        "statistics_limited": sampling["statistics_limited"] or limited,
    }
