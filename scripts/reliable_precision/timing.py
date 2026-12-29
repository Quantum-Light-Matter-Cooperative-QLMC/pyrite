"""Compare time through usable write for two qualified, interleaved arms."""

from math import sqrt
from statistics import mean, stdev

from scipy.stats import t


def freeze_contrast(spec, contracts):
    """Bind the estimand and execution order before either arm can score."""
    if (
        not isinstance(spec, dict)
        or set(spec) != {"control", "candidate"}
        or len(contracts) != 2
        or spec["control"] == spec["candidate"]
        or any(not isinstance(name, str) or name not in contracts for name in spec.values())
    ):
        raise ValueError("timing contrast requires exactly one control and one candidate")
    control, candidate = contracts[spec["control"]], contracts[spec["candidate"]]
    if (
        "confirmation" not in control
        or control["confirmation"] != candidate.get("confirmation")
        or len(control["campaigns"]) < 2
        or control["campaigns"].keys() != candidate["campaigns"].keys()
    ):
        raise ValueError("timing contrast requires common confirmation gates and paired campaigns")
    return dict(
        **spec,
        order="alternate first arm by campaign index, control first at zero",
        estimand="mean control minus candidate seconds through usable write, failures at cap",
        interval="two-sided paired Student t",
        confidence_level=1 - control["summary_alpha"],
    )


def pair_order(plan, arm, repeat):
    """Resume in the original order even if part of a pair has already finished."""
    index = int(repeat)
    first = plan["control"] if index % 2 == 0 else plan["candidate"]
    return index, arm != first


def _charged_times(completion):
    return {
        row["campaign"]: (
            row["time_to_reliable_precision_s"]
            if row["status"] == "success"
            else completion["budget_s"]
        )
        for row in completion["attempts"]
    }


def timing_contrast(plan, results):
    """Use every terminal outcome. Missing campaigns leave the contrast unresolved."""
    control, candidate = plan["control"], plan["candidate"]
    arms = (control, candidate)
    a, b = (results[name]["completion"] for name in arms)
    if a["budget_s"] != b["budget_s"]:
        raise ValueError("timing contrast requires a common budget")
    report = dict(
        **plan,
        budget_s=a["budget_s"],
        status="unresolved",
        faster_arm=None,
        difference_interval_s=None,
    )
    if a["status"] != "observed" or b["status"] != "observed":
        return dict(report, reason="incomplete inventory")
    x, y = _charged_times(a), _charged_times(b)
    if x.keys() != y.keys() or len(x) < 2:
        raise ValueError("timing contrast requires paired campaign ids")
    differences = [value - y[key] for key, value in x.items()]
    delta = mean(differences)
    n = len(differences)
    report.update(
        pairs=n,
        mean_time_s={control: mean(x.values()), candidate: mean(y.values())},
        mean_difference_s=delta,
    )
    spread = stdev(differences)
    if spread == 0:
        return dict(report, reason="no observed variation in paired differences")
    critical = float(t.ppf((1 + plan["confidence_level"]) / 2, n - 1))
    half = critical * spread / sqrt(n)
    low, high = delta - half, delta + half
    report["difference_interval_s"] = [low, high]
    if any(results[name]["confirmation_gates"]["comparison_eligible"] is not True for name in arms):
        return dict(report, reason="both arms must qualify")
    if low <= 0 <= high:
        return dict(report, reason="interval includes zero")
    return dict(report, status="qualified", faster_arm=candidate if low > 0 else control)
