"""Analysis for predeclared time-to-reliable-precision campaigns.

These functions consume admitted campaign records. Statistical precision,
observed completion, and procedure qualification have distinct evidence.
"""

import math
from copy import deepcopy
from statistics import mean, variance

from .._util.hashing import canonical_json_digest
from ..montecarlo.runner.adaptive_report import work_attribution
from ._convergence_resources import _integer, _positive
from ._reliable_replicates import SCHEMA as REALIZATION_SCHEMA
from ._reliable_replicates import (
    admit_realization_campaigns,
    matched_output_scores,
    matched_sample_policy,
    realization_look,
    realization_scores,
)
from ._spectral_primary import _open, _sealed, admit_populations, population_statistics
from ._spectral_resources import _timing_boundary

ATTEMPT_OUTCOMES = (
    "success",
    "budget_exhaustion",
    "refusal",
    "numerical_failure",
    "operational_failure",
)


def numerical_allowance(allowance, interval, certificate=None):
    """Debit a deterministic bound only for a compatible interval and scope.

    A matched-sample bound can move a full-estimator interval to an interval
    centered on the pruned sample estimate. To use the pruned estimator's own
    interval for the full population, require a population/uniform bound.
    """
    allowance = _positive(allowance, "total allowance")
    if certificate is None:
        return dict(state="missing", remaining_allowance=None, certificate=None)
    scope = certificate["scope"]
    bound = _positive(certificate["bound"], "numerical bound", zero=True)
    common = ("observable", "units", "request_sha256", "interval_estimator", "independent_unit")
    matches = all(interval.get(key) and interval[key] == certificate.get(key) for key in common)
    if scope == "matched_sample":
        sample = interval.get("sample_sha256")
        matches = (
            matches
            and interval.get("estimator_domain") == "full"
            and bool(sample)
            and sample == certificate.get("sample_sha256")
        )
    elif scope == "population_uniform":
        matches = matches and interval.get("estimator_domain") in {"full", "pruned"}
    else:
        matches = False
    remaining = allowance - bound if matches else None
    state = "unsupported"
    if remaining is not None:
        state = "evaluated" if remaining > 0 else "numerical_error_limited"
    return dict(state=state, remaining_allowance=remaining, certificate=dict(certificate))


def fixed_budget_variance_calibration(evidence, campaigns, *, units, engine=None):
    """Compare independent campaign estimates with their reported mean variances.

    Each declared campaign must supply a complete sealed #1665 reduction at
    the same exact layout and count. This reducer supports original-primary
    means. It does not infer calibration uncertainty from within-campaign
    batch variation.
    """
    _integer(units, "calibration units")
    records = list(evidence)
    populations = list(campaigns)
    expected = {population["sha256"] for population in populations}
    if not expected or len(expected) != len(populations):
        raise ValueError("declare distinct fixed-budget campaign populations")
    for record in records:
        _open(record)
        _open(record["population"])
    digests = [record["population"]["sha256"] for record in records]
    if len(set(digests)) != len(digests) or set(digests) - set(expected):
        raise ValueError("duplicate or undeclared fixed-budget population")
    admit_populations(*populations, engine=engine)
    first = populations[0]
    layout = ("scene", "arm", "edges_keV", "exact", "fine", "projections")
    if any(pop[key] != first[key] for pop in populations for key in layout):
        raise ValueError("fixed-budget calibration changed the scoring layout or arm")
    stats = [population_statistics(row) for row in records if row["status"] == "ok"]
    counts = [sum(shard["count"] for shard in pop["shards"]) for pop in populations]
    counts.extend(row["n"] for row in stats)
    if set(counts) != {units}:
        raise ValueError("fixed-budget calibration changed the independent-unit budget")
    return {
        name: campaign_variance_ratio(
            (float(item["mean"][index]) for item in stats),
            (float(item["variance_mean"][index]) for item in stats),
            expected=len(expected),
            units=units,
        )
        for index, name in enumerate(first["exact"])
    }


def campaign_variance_ratio(estimates, variance_estimates, *, expected, units):
    """Summarize admitted campaign-level estimates at one fixed budget."""
    estimates = list(estimates)
    variance_estimates = list(variance_estimates)
    _integer(expected, "expected independent campaigns")
    _integer(units, "fixed-budget units")
    if len(estimates) != len(variance_estimates) or len(estimates) > expected:
        raise ValueError("calibration needs one estimate and variance per independent campaign")
    row = dict(
        units=units,
        independent_campaigns=len(estimates),
        expected_campaigns=expected,
        variance_calibration_ratio=None,
        uncertainty_status="unresolved",
    )
    if len(estimates) != expected or len(estimates) < 2:
        return row
    if not all(math.isfinite(value) for value in estimates):
        raise ValueError("nonfinite campaign estimate")
    for value in variance_estimates:
        _positive(value, "reported estimator variance", zero=True)
    between = variance(estimates)
    reported = mean(variance_estimates)
    ratio = between / reported if reported > 0 else math.inf
    return dict(
        row,
        between_campaign_variance=between,
        mean_reported_variance=reported,
        variance_calibration_ratio=ratio if math.isfinite(ratio) else None,
    )


def _completion_quantile(times, probability, alpha, budget_s):
    from scipy.stats import binom

    n = len(times)
    point = math.ceil(probability * n) - 1
    lo = int(binom.ppf(alpha / 2, n, probability)) - 1
    hi = int(binom.ppf(1 - alpha / 2, n, probability))
    return {
        "probability": probability,
        "seconds": times[point],
        "lower_s": times[lo] if lo >= 0 else 0.0,
        "upper_s": times[hi] if hi < n else None,
        "budget_s": budget_s,
        "status": "estimated" if times[point] is not None else "unresolved_at_budget",
    }


def completion_summary(
    attempts, campaigns, *, budget_s, high_quantile=0.9, alpha=0.05, one_time_costs_s=None
):
    """Summarize independent attempts, keeping all failures in the denominator.

    Every success must have a usable written artifact and measured elapsed
    time through that write. The time quantiles include failures as beyond the
    budget. One-time costs are outside the recurring attempt interval.
    """
    from scipy.stats import binomtest

    _positive(budget_s, "completion budget")
    if not 0 < alpha < 1 or not 0.5 < high_quantile < 1:
        raise ValueError("invalid completion confidence level or high quantile")
    one_time = {
        name: _positive(seconds, f"one-time {name} cost", zero=True)
        for name, seconds in (one_time_costs_s or {}).items()
    }
    expected = tuple(campaigns)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("declare distinct completion campaigns")
    attempts = list(attempts)
    by_id = {row["campaign"]: row for row in attempts}
    if len(by_id) != len(attempts) or set(by_id) - set(expected):
        raise ValueError("duplicate or undeclared completion campaign")
    outcomes = dict.fromkeys((*ATTEMPT_OUTCOMES, "missing"), 0)
    times = []
    for campaign in expected:
        row = by_id.get(campaign, {"status": "missing"})
        status = row["status"]
        if status not in ATTEMPT_OUTCOMES and campaign in by_id:
            raise ValueError("invalid completion outcome")
        outcomes[status] += 1
        if status == "success":
            elapsed = _positive(row["time_to_reliable_precision_s"], "elapsed time through write")
            if elapsed > budget_s or not row.get("output_sha256"):
                raise ValueError("success requires usable output within budget")
            times.append(elapsed)
    report = dict(
        outcome_counts=outcomes,
        attempts=attempts,
        budget_s=budget_s,
        one_time_costs_s=one_time or None,
        confidence_level=1 - alpha,
        success_probability=None,
        success_probability_interval=None,
        quantiles=[],
    )
    if outcomes["missing"]:
        return {**report, "status": "incomplete"}
    ci = binomtest(len(times), len(expected)).proportion_ci(confidence_level=1 - alpha)
    ordered = sorted(times) + [None] * (len(expected) - len(times))
    return dict(
        report,
        status="observed",
        success_probability=len(times) / len(expected),
        success_probability_interval=[float(ci.low), float(ci.high)],
        quantiles=[_completion_quantile(ordered, q, alpha, budget_s) for q in (0.5, high_quantile)],
    )


def freeze_reliable_precision(
    *,
    request,
    observables,
    campaigns,
    looks,
    budget_s,
    coverage,
    timing_boundary,
    high_quantile=0.9,
    summary_alpha=0.05,
    confirmation=None,
):
    """Seal one arm's scientific, timing and repeated-look contract."""
    pins = (
        "revision",
        "tables",
        "runtime",
        "scripts",
        "scene",
        "source",
        "normalization",
        "route",
        "precision",
        "grid",
        "reflections",
    )
    if any(not request.get(key) for key in pins):
        raise ValueError("incomplete benchmark request pins")
    timing = _timing_boundary(timing_boundary)
    if "output" not in timing["included_phases"]:
        raise ValueError("reliable precision timing must include final output")
    looks = list(looks)
    if not observables or not campaigns or not looks or not 0 < coverage < 1:
        raise ValueError("declare targets, independent campaigns, looks and coverage")
    if not 0 < summary_alpha < 1 or not 0.5 < high_quantile < 1:
        raise ValueError("invalid completion confidence level or high quantile")
    if len({p["sha256"] for p in campaigns.values()}) != len(campaigns) or any(
        p["role"] != "confirmation" or p["scene"] != request["scene"] for p in campaigns.values()
    ):
        raise ValueError("confirmations must use distinct populations for the frozen scene")
    _validate_targets(observables)
    _validate_looks(observables, looks)
    populations = list(campaigns.values())
    if any(p.get("schema") == REALIZATION_SCHEMA for p in populations):
        admit_realization_campaigns(populations, observables, looks)
        matched_sample_policy(request, observables)
        if populations[0].get("proxy_draws") is not None and not request.get("control_variate"):
            raise ValueError("freeze the control-variate coefficient and training evidence")
    else:
        if "matched_sample_policy" in request:
            raise ValueError("matched output readbacks require complete realizations")
        admit_populations(*populations, engine=request.get("engine"))
    return _sealed(
        deepcopy(
            dict(
                schema="pyrite.reliable-spectral-precision.v1",
                request=request,
                observables=observables,
                campaigns=campaigns,
                looks=looks,
                budget_s=_positive(budget_s, "completion budget"),
                simultaneous_coverage=coverage,
                high_quantile=high_quantile,
                summary_alpha=summary_alpha,
                timing_boundary=timing,
                **_confirmation_contract_fields(confirmation, observables),
            )
        )
    )


def _confirmation_contract_fields(criteria, observables):
    """Bind qualification criteria while preserving the digest of earlier contracts."""
    if criteria is None:
        return {}
    fields = {"alpha_per_bound", "attainment_floor", "conditional_coverage_floor"}
    if set(criteria) != fields or not all(0 < value < 1 for value in criteria.values()):
        raise ValueError("confirmation requires an alpha and both probability floors")
    if any(row.get("reference") is None for row in observables.values()):
        raise ValueError("confirmation requires independent references for all observables")
    return {"confirmation": criteria}


def _validate_looks(observables, looks):
    populations = {row["population"] for row in observables.values()}
    previous = dict.fromkeys(populations, 0)
    for look in looks:
        if (
            set(look) != populations
            or look == previous
            or any(_integer(n, "look units") < previous[name] for name, n in look.items())
        ):
            raise ValueError("looks must advance declared population counts")
        previous = look


def _validate_targets(observables):
    for row in observables.values():
        if row.get("estimator_domain", "full") not in {"full", "pruned"}:
            raise ValueError("observable estimator domain must be full or pruned")
        _positive(row["absolute_target"], "absolute target")
        _positive(row.get("relative_target", 0), "relative target", zero=True)
        _positive(row["variance_target"], "variance target")
        if not all(
            row.get(key)
            for key in (
                "units",
                "interval_estimator",
                "independent_unit",
                "variance_estimator",
                "calibration_sha256",
                "certificate_evidence_sha256",
            )
        ):
            raise ValueError("targets require units, estimator identities and calibration evidence")
        if not math.isfinite(row["calibration_scale"]):
            raise ValueError("calibration scale must be finite")
        reference = row.get("reference")
        if reference is not None:
            low, high = reference["interval"]
            if not reference["evidence_sha256"] or not (
                math.isfinite(low) and math.isfinite(high) and low <= high
            ):
                raise ValueError("invalid independent reference interval")


def _look_observable(contract, name, target, row):
    """Bind statistics and the numerical certificate to one declared observable."""
    interval = row["interval"]
    certificate = row.get("certificate")
    allowance = max(
        target["absolute_target"],
        target.get("relative_target", 0) * abs(target["calibration_scale"]),
    )
    identity = {
        "observable": name,
        "units": target["units"],
        "interval_estimator": target["interval_estimator"],
        "independent_unit": target["independent_unit"],
        "request_sha256": canonical_json_digest(contract["request"]),
    }
    if "estimator_domain" in target:
        identity["estimator_domain"] = target["estimator_domain"]
    if (
        any(interval.get(key) != value for key, value in identity.items())
        or row["variance_estimator"] != target["variance_estimator"]
        or (
            certificate
            and certificate.get("evidence_sha256") != target["certificate_evidence_sha256"]
        )
    ):
        raise ValueError("look estimator or certificate evidence differs from the frozen target")
    numerical = numerical_allowance(allowance, interval, certificate)
    return dict(
        population=target["population"],
        uncertainty=row["half_width"],
        remaining_allowance=numerical["remaining_allowance"],
        precision_state=numerical["state"],
        variance_statistic=row["variance_statistic"],
        variance_target=target["variance_target"],
        variance_state="evaluated" if row.get("tail_pass") is True else "unstable",
        population_pass=row.get("population_pass") is True,
        numerical=numerical,
    )


def _reference_coverage(target, statistic, requirement, *, paired_output=False):
    reference = target.get("reference")
    certificate = requirement["numerical"]["certificate"]
    center = certificate["output_center"] if paired_output else statistic.get("interval_center")
    if reference is None or center is None:
        return None
    if not math.isfinite(center):
        raise ValueError("invalid estimator interval center")
    low, high = reference["interval"]
    radius = requirement["uncertainty"] + certificate["bound"]
    if center - radius <= low and high <= center + radius:
        return True
    if center + radius < low or center - radius > high:
        return False
    return None


def _evaluate_look(contract, index, look):
    if index >= len(contract["looks"]) or look["counts"] != contract["looks"][index]:
        raise ValueError("attempt departed from the frozen look schedule")
    elapsed = _positive(look["elapsed_s"], "elapsed time at look")
    if elapsed > contract["budget_s"]:
        raise ValueError("look beyond the budget")
    targets = contract["observables"]
    if set(look["statistics"]) != set(targets):
        raise ValueError("look omitted a required observable")
    requirements = {
        name: _look_observable(contract, name, target, look["statistics"][name])
        for name, target in targets.items()
    }
    work = work_attribution(requirements)
    ratio = work["required_work_ratio"]
    passed = (
        ratio is not None
        and ratio <= 1
        and all(row["population_pass"] for row in requirements.values())
    )
    return dict(
        counts=look["counts"],
        elapsed_s=elapsed,
        passed=passed,
        work=work,
        statistics=look["statistics"],
        numerical={name: row["numerical"] for name, row in requirements.items()},
        reference_coverage={
            name: _reference_coverage(
                target,
                look["statistics"][name],
                requirements[name],
                paired_output="matched_sample_policy" in contract["request"],
            )
            for name, target in targets.items()
        }
        if passed
        else None,
    )


def evaluate_realization_look(contract, campaign_id, index, records, *, elapsed_s, certificates):
    """Apply the replay decision to exactly one live, permitted realization prefix."""
    _open(contract)
    campaign = contract["campaigns"][campaign_id]
    if campaign.get("schema") != REALIZATION_SCHEMA or not 0 <= index < len(contract["looks"]):
        raise ValueError("expected a frozen realization look")
    if len(records) != next(iter(contract["looks"][index].values())):
        raise ValueError("live decision requires the exact frozen look prefix")
    look = realization_look(
        contract, campaign, index, records, elapsed_s=elapsed_s, certificates=certificates
    )
    return _evaluate_look(contract, index, look)


def _replay_looks(contract, looks):
    observed, last_elapsed = [], 0.0
    for index, look in enumerate(looks):
        decision = _evaluate_look(contract, index, look)
        if decision["elapsed_s"] <= last_elapsed:
            raise ValueError("non-increasing look time")
        last_elapsed = decision["elapsed_s"]
        observed.append(decision)
    return observed


def replay_reliable_precision(contract, attempt):
    """Find the first permitted passing look and admit its final output record."""
    _open(contract)
    campaign = contract["campaigns"][attempt["campaign"]]
    if (
        attempt["contract_sha256"] != contract["sha256"]
        or attempt["population_sha256"] != campaign["sha256"]
        or attempt["timing_boundary"] != contract["timing_boundary"]
        or attempt.get("request_sha256") != canonical_json_digest(contract["request"])
    ):
        raise ValueError("attempt differs from the frozen campaign or timing boundary")
    status = attempt["status"]
    if status not in ATTEMPT_OUTCOMES:
        raise ValueError("invalid completion outcome")
    if status != "success" and not attempt.get("reason"):
        raise ValueError("a failed attempt requires a recorded reason")
    looks = attempt["looks"]
    if campaign.get("schema") == REALIZATION_SCHEMA:
        looks = _realization_looks(contract, campaign, attempt)
    observed = _replay_looks(contract, looks)
    first = next((index for index, look in enumerate(observed) if look["passed"]), None)
    result = dict(
        campaign=attempt["campaign"], status=status, first_passing_look=first, looks=observed
    )
    if first is not None:
        if first != len(observed) - 1:
            raise ValueError("attempt continued after its first passing look")
        if campaign.get("schema") == REALIZATION_SCHEMA and len(attempt["realizations"]) != next(
            iter(observed[first]["counts"].values())
        ):
            raise ValueError("realization attempt continued after its first passing look")
        if status == "budget_exhaustion":
            terminal = _positive(attempt.get("terminal_elapsed_s"), "elapsed time through timeout")
            if terminal < contract["budget_s"]:
                raise ValueError("exhaustion after a passing look requires an elapsed timeout")
            result["terminal_elapsed_s"] = terminal
    if status == "success":
        result.update(_admit_written_output(contract, attempt["output"], observed, first))
    else:
        result["reason"] = attempt["reason"]
    return result


def _admit_written_output(contract, output, observed, first):
    elapsed = _positive(output["elapsed_s"], "elapsed time through write")
    if (
        first is None
        or output["look_index"] != first
        or not output["sha256"]
        or output.get("usable") is not True
        or elapsed < observed[first]["elapsed_s"]
        or elapsed > contract["budget_s"]
    ):
        raise ValueError("success requires usable output from the first passing look within budget")
    if "matched_sample_policy" in contract["request"]:
        row = next(iter(observed[first]["statistics"].values()))
        if output.get("sample_sha256") != row["interval"]["sample_sha256"]:
            raise ValueError("written output differs from the matched checkpoint prefix")
    return dict(time_to_reliable_precision_s=elapsed, output_sha256=output["sha256"])


def _realization_looks(contract, campaign, attempt):
    # Admit all collected records, including the partial block before a failure.
    records = attempt["realizations"]
    realization_scores(campaign, records, contract["observables"])
    matched_output_scores(contract, records)
    looks = attempt["looks"]
    expected = sum(next(iter(counts.values())) <= len(records) for counts in contract["looks"])
    if len(looks) != expected:
        raise ValueError("attempt omitted or added a realization look")
    return [
        realization_look(
            contract,
            campaign,
            index,
            records,
            elapsed_s=look["elapsed_s"],
            certificates=look.get("certificates", {}),
        )
        for index, look in enumerate(looks)
    ]


def realization_variance_calibration(contract, evidence, *, look_index=None):
    """Compare independent campaigns at a common prespecified realization count.

    Use the final budget by default. For an earlier declared look, campaigns
    that stop there still contribute their entire fixed-budget prefix.
    """
    _open(contract)
    names = tuple(contract["observables"])
    campaigns = contract["campaigns"]
    first = next(iter(campaigns.values()))
    if first.get("schema") != REALIZATION_SCHEMA or set(evidence) - set(campaigns):
        raise ValueError("calibration requires declared realization campaigns")
    if look_index is None:
        budget = len(first["streams"])
    else:
        _integer(look_index, "calibration look index", zero=True)
        if look_index >= len(contract["looks"]):
            raise ValueError("variance calibration requires a declared look index")
        budget = next(iter(contract["looks"][look_index].values()))
    complete = [
        data[:budget]
        for name, records in evidence.items()
        if len(data := realization_scores(campaigns[name], records, names)) >= budget
    ]
    return {
        name: campaign_variance_ratio(
            (float(data[:, column].mean()) for data in complete),
            (float(data[:, column].var(ddof=1) / budget) for data in complete),
            expected=len(campaigns),
            units=budget,
        )
        for column, name in enumerate(names)
    }


def analyze_reliable_precision(contract, attempts, *, one_time_costs_s=None):
    """Admit every attempt and report observed completion at the frozen target."""
    _open(contract)
    observed = [replay_reliable_precision(contract, attempt) for attempt in attempts]
    completion = completion_summary(
        observed,
        contract["campaigns"],
        budget_s=contract["budget_s"],
        high_quantile=contract["high_quantile"],
        alpha=contract["summary_alpha"],
        one_time_costs_s=one_time_costs_s,
    )
    reference_coverage = _coverage_summary(
        observed,
        target=contract["simultaneous_coverage"],
        confidence=completion["confidence_level"],
        missing=completion["outcome_counts"]["missing"],
    )
    report = {
        "contract_sha256": contract["sha256"],
        "procedure_qualification": "unresolved",
        "reference_coverage": reference_coverage,
        "completion": completion,
    }
    if "confirmation" in contract:
        report["confirmation_gates"] = _confirmation_gates(
            contract["confirmation"], reference_coverage["counts"]
        )
    return report


def _confirmation_gates(criteria, counts):
    """Apply exact one-sided bounds after the full frozen inventory is observed."""
    from scipy.stats import binomtest

    alpha = criteria["alpha_per_bound"]
    definite = counts["covered"]
    usable = definite + counts["missed"] + counts["unresolved"]
    attempted = usable + counts["no_usable_output"]

    def bound(successes, total, floor):
        lower = None
        if total and not counts["missing"]:
            result = binomtest(successes, total, alternative="greater")
            lower = float(result.proportion_ci(confidence_level=1 - alpha).low)
        return dict(
            successes=successes,
            campaigns=total,
            floor=floor,
            lower_bound=lower,
            passed=None if lower is None else lower >= floor,
        )

    attainment = bound(usable, attempted, criteria["attainment_floor"])
    coverage = bound(definite, usable, criteria["conditional_coverage_floor"])
    return dict(
        alpha_per_bound=alpha,
        attainment=attainment,
        conditional_reference_coverage=coverage,
        comparison_eligible=(
            None
            if counts["missing"]
            else attainment["passed"] is True and coverage["passed"] is True
        ),
    )


def _coverage_summary(attempts, *, target, confidence, missing):
    counts = dict.fromkeys(("covered", "missed", "unresolved", "no_usable_output"), 0)
    for attempt in attempts:
        if attempt["status"] != "success":
            counts["no_usable_output"] += 1
            continue
        rows = attempt["looks"][attempt["first_passing_look"]]["reference_coverage"]
        if False in rows.values():
            counts["missed"] += 1
        elif None in rows.values():
            counts["unresolved"] += 1
        else:
            counts["covered"] += 1
    usable = len(attempts) - counts["no_usable_output"]
    definite = counts["covered"]
    possible = definite + counts["unresolved"]
    return dict(
        simultaneous_target=target,
        counts={**counts, "missing": missing},
        confidence_level_per_interval=confidence,
        covered_usable_output=(
            _coverage_interval(definite, possible, len(attempts), confidence)
            if not missing
            else None
        ),
        coverage_given_usable_output=(
            _coverage_interval(definite, possible, usable, confidence)
            if not missing and usable
            else None
        ),
    )


def _coverage_interval(definite, possible, count, confidence):
    """Bound exact binomial intervals over all admissible coverage counts.

    The interval assumes independent repeats of the frozen procedure and
    conditions on all declared reference intervals enclosing their truths.
    """
    from scipy.stats import binomtest

    lower = binomtest(definite, count).proportion_ci(confidence_level=confidence).low
    upper = binomtest(possible, count).proportion_ci(confidence_level=confidence).high
    return dict(
        campaigns=count,
        observed_fraction_bounds=[definite / count, possible / count],
        probability_interval_given_reference_enclosure=[float(lower), float(upper)],
    )
