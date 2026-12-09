"""Bounded opt-in VOV streak and top incident-primary diagnostics."""

import math

import numpy as np


def raw_variance_gate(name, moments, settings):
    if name == "brem":
        return True
    vov = moments.variance_of_variance()
    rse = moments.relative_se()
    cv = None if rse is None else rse * math.sqrt(moments.n)
    return vov is not None and (
        (cv is not None and cv <= settings.target_rse)
        or settings.max_variance_of_variance >= 1.0
        or vov + 1.0 / moments.n <= settings.max_variance_of_variance
    )


class HistoryStatistics:
    """Only folds committed decision prefixes; no RNG or scoring changes."""

    def __init__(self):
        self.streak: dict[str, int] = {}
        self.ids = np.empty(0, dtype=np.int64)
        self.scores = np.empty(0, dtype=np.float64)

    def update(self, name, moments, settings, values):
        if settings.vov_consecutive_checks is not None and name != "brem":
            self.streak[name] = (
                self.streak.get(name, 0) + 1 if raw_variance_gate(name, moments, settings) else 0
            )
        if name != "cxr" or settings.tail_primary_count is None:
            return
        ids = np.arange(moments.n - values.size, moments.n, dtype=np.int64)
        scores = np.concatenate((self.scores, values))
        ids = np.concatenate((self.ids, ids))
        # Stable, deterministic ties by the global primary id. Decision folds
        # have identical boundaries independently of transport block size.
        order = np.lexsort((ids, -scores))[: settings.tail_primary_count]
        self.ids, self.scores = ids[order], scores[order]

    def variance_passes(self, name, moments, settings):
        raw = raw_variance_gate(name, moments, settings)
        required = settings.vov_consecutive_checks
        return raw and (required is None or name == "brem" or self.streak.get(name, 0) >= required)

    def variance_audit(self, name, status, settings):
        """Read back the threshold comparison separately from policy exceptions."""
        threshold = settings.max_variance_of_variance
        bypassed = name == "brem"
        disabled = threshold >= 1.0
        vov = status["variance_of_variance"]
        cv = status["coefficient_of_variation"]
        guarded = None if bypassed or vov is None else vov + 1.0 / status["n_electrons"]
        state = "evaluated"
        if bypassed:
            state = "bypassed"
        elif disabled:
            state = "disabled"
        elif guarded is None:
            state = "insufficient"
        return {
            "requested_variance_guard_pass": guarded <= threshold if state == "evaluated" else None,
            "variance_guard": {
                "state": state,
                "guarded_value": guarded,
                "threshold": threshold,
                "near_constant_exception": None
                if bypassed
                else cv is not None and cv <= settings.target_rse,
                "pass_streak": status.get("vov_pass_streak"),
                "required_streak": status.get("vov_required_streak"),
            },
        }

    def status(self, name, moments, settings):
        record = {}
        required = settings.vov_consecutive_checks
        if required is not None and name != "brem":
            record.update(
                vov_raw_pass=raw_variance_gate(name, moments, settings),
                vov_pass_streak=self.streak.get(name, 0),
                vov_required_streak=required,
            )
        if name == "cxr" and settings.tail_primary_count is not None:
            record["top_primaries"] = [
                {
                    "primary_id": int(i),
                    "score": float(y),
                    "share": float(y / moments.total) if moments.total > 0 else 0.0,
                }
                for i, y in zip(self.ids, self.scores, strict=True)
            ]
        return record
