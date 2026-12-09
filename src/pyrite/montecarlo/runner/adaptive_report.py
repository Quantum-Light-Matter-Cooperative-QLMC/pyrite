"""Explain an adaptive stop that missed its target or guards (#1267).

The stopping record already holds each observable's final statistics and the
pass/fail of every criterion. :func:`limit_summary` turns them into one
warning sentence per failing population that names only the failed criteria,
their measured values and effective thresholds, and says whether the RSE
target itself was met, so a variance-sampling (VOV) refusal is not read as a
missed RSE target. It reads the record only: no stopping rule, threshold or
sampling identity depends on it. A tail slope below
:data:`HEAVY_TAIL_SLOPE` is appended as context after the failed criteria;
the slope is reported only and never a failed criterion (#1339).
"""

import math
from collections.abc import Mapping
from typing import Any

#: MCNP/Geant4 tail-slope threshold: below it the score variance may be infinite.
HEAVY_TAIL_SLOPE = 3.0

#: Display label of each stopped population.
_LABELS = {"cxr": "CXR", "brem": "brem"}
_WORK_STATES = frozenset(
    {
        "evaluated",
        "missing",
        "disabled",
        "unsupported",
        "insufficient",
        "unstable",
        "numerical_error_limited",
    }
)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _work_ratio(value, target, state, *, squared=False):
    if state not in _WORK_STATES:
        raise ValueError(f"unknown work requirement state {state!r}")
    if state != "evaluated":
        return state, None
    if not (_finite(value) and value >= 0 and _finite(target)):
        return "insufficient", None
    if target <= 0:
        return ("numerical_error_limited" if squared else "insufficient"), None
    ratio = value / target
    ratio = ratio * ratio if squared else ratio
    return ("evaluated", ratio) if math.isfinite(ratio) else ("insufficient", None)


def work_attribution(requirements: Mapping[str, Mapping[str, Any] | None]) -> dict[str, Any]:
    """Report dimensionless work ratios for the declared observables.

    Supply uncertainty and remaining allowance in the same units, and a
    variance statistic and its matched target. Use an explicit state for a
    criterion that cannot be evaluated. A missing required observable is
    represented by ``None``. A disabled criterion is excluded from the joint
    maximum. The output provides no independent-unit or wall-time forecast.
    """
    rows = {}
    candidates = []
    unresolved = False
    for name, requirement in requirements.items():
        data = requirement or {}
        default = "missing" if requirement is None else "evaluated"
        states, ratios = {}, {}
        criteria = (
            ("precision", "uncertainty", "remaining_allowance"),
            ("variance", "variance_statistic", "variance_target"),
        )
        for criterion, value, target in criteria:
            state, ratio = _work_ratio(
                data.get(value),
                data.get(target),
                data.get(f"{criterion}_state", default),
                squared=criterion == "precision",
            )
            states[criterion], ratios[criterion] = state, ratio
            unresolved |= state not in {"evaluated", "disabled"}
            if ratio is not None:
                candidates.append((ratio, name, criterion))
        rows[name] = {"population": data.get("population"), "states": states, "ratios": ratios}
    ratio, observable, criterion = (None, None, None)
    if candidates and not unresolved:
        ratio, observable, criterion = max(candidates, key=lambda entry: entry[0])
    return {
        "observables": rows,
        "required_work_ratio": ratio,
        "limiting_observable": observable,
        "limiting_criterion": criterion,
        "limiting_population": None if observable is None else rows[observable]["population"],
    }


def monitor_work_attribution(record: Mapping[str, Any]) -> dict[str, Any]:
    """Use only the production monitor's recorded RSE and variance threshold."""
    requirements = {}
    for name, status in record["statistics"].items():
        if status["monitored_only"]:
            continue
        guard = status["variance_guard"]
        state = guard["state"]
        if state == "bypassed" or "adaptive_roulette_model" in status:
            state = "unsupported"
        tail_slope = status["tail_slope"]
        requirements[name] = {
            "population": status.get("stopping_population", "shared"),
            "uncertainty": status["relative_se"],
            "remaining_allowance": status.get("target_rse", record["target_rse"]),
            "variance_statistic": guard["guarded_value"],
            "variance_target": guard["threshold"],
            "precision_state": (
                "unstable"
                if tail_slope is not None and tail_slope < HEAVY_TAIL_SLOPE
                else "evaluated"
            ),
            "variance_state": state,
        }
    return {
        **work_attribution(requirements),
        "scope": "monitor_only",
        "tail_qualification": "unresolved",
    }


def _num(value: float) -> str:
    return f"{value:.3g}"


def _failed_criteria(status: Mapping[str, Any], guards: Mapping[str, Any]):
    """Short descriptions of the failed criteria other than RSE, in rule order."""
    passes = status["passes"]
    failed = []
    if not passes["max_electron_share"]:
        share = status["max_electron_share"]
        limit = _num(guards["max_electron_share"])
        failed.append(
            "max electron share undefined (zero total)"
            if share is None
            else f"max electron share {_num(share)} > {limit}"
        )
    if not passes["effective_sample_size"]:
        ess = status["effective_sample_size"]
        failed.append(f"ESS {_num(ess)} < {_num(guards['min_effective_electrons'])}")
    if not passes["variance_sampling"]:
        vov, n = status["variance_of_variance"], status["n_electrons"]
        limit = _num(guards["max_variance_of_variance"])
        if status.get("vov_raw_pass"):
            streak, needed = status["vov_pass_streak"], status["vov_required_streak"]
            failed.append(f"VOV pass streak {streak}/{needed}")
        else:
            failed.append(
                "VOV undefined (zero variance or too few electrons)"
                if vov is None
                else f"VOV gate (VOV + 1/n) {_num(vov + 1.0 / n)} > {limit}"
            )
    if not passes["stability"]:
        move, limit = status["stability"], status["stability_limit"]
        failed.append(
            "mean stability not evaluable (too few decision points or zero mean)"
            if move is None
            else f"mean stability move {_num(move)} > {_num(limit)}"
        )
    return failed


def _rse_text(status: Mapping[str, Any], target: float) -> str:
    rse = status["relative_se"]
    if rse is None:
        return f"RSE undefined (zero mean or too few electrons; target {_num(target)})"
    relation = "<=" if status["passes"]["relative_se"] else ">"
    verdict = "met" if status["passes"]["relative_se"] else "missed"
    return f"RSE {_num(rse)} {relation} target {_num(target)} ({verdict})"


def failure_kind(status: Mapping[str, Any]) -> str:
    """``"rse"``, ``"vov"``, ``"rse+vov"``, ``"guards"``/``"rse+guards"``, or ``"none"``."""
    passes = status["passes"]
    rse = not passes["relative_se"]
    others = [key for key, ok in passes.items() if key != "relative_se" and not ok]
    if not rse and not others:
        return "none"
    if others == ["variance_sampling"]:
        return "rse+vov" if rse else "vov"
    if not others:
        return "rse"
    return "rse+guards" if rse else "guards"


def _population(name: str, status: Mapping[str, Any], record: Mapping[str, Any]) -> str:
    target = status.get("target_rse", record["target_rse"])
    count = status["n_electrons"]
    cap = status.get("max_electrons", record["max_electrons"])
    head = f"{_LABELS.get(name, name)} at {count}/{cap} electrons"
    if status["converged"]:
        return f"{head}: converged"
    parts = [_rse_text(status, target), *_failed_criteria(status, record["guards"])]
    if failure_kind(status) == "vov":
        parts.append("a looser RSE target would not lift this refusal")
    slope = status.get("tail_slope")
    if slope is not None and slope < HEAVY_TAIL_SLOPE:
        parts.append(
            f"context: tail slope {_num(slope)} < {_num(HEAVY_TAIL_SLOPE)} "
            "(variance may be infinite; reported only)"
        )
    return f"{head}: " + "; ".join(parts)


def limit_summary(record: Mapping[str, Any]) -> str:
    """One clause per population, naming only the criteria that failed."""
    statistics = record["statistics"]
    return " | ".join(
        _population(name, statistics[name], record)
        for name in statistics
        if not statistics[name].get("monitored_only", False)
    )
