"""Analytic and replay fixtures for the time-to-reliable-precision contract."""

import numpy as np
import pytest

from pyrite._util.hashing import canonical_json_digest
from pyrite.perf._reliable_precision import (
    analyze_reliable_precision,
    completion_summary,
    fixed_budget_variance_calibration,
    freeze_reliable_precision,
    numerical_allowance,
    replay_reliable_precision,
)
from pyrite.perf._spectral_primary import (
    finish_shard,
    freeze_population,
    merge_population,
    reduce_block,
)

_REQUEST = dict(
    revision="fixture",
    tables="fixture",
    runtime="cpu",
    scripts="fixture",
    scene="rare-mixture",
    source="fixture",
    normalization="per-primary",
    route="cpu",
    precision="float64",
    grid="two-bins",
    reflections="fixed",
)
_INTERVAL = dict(
    observable="yield",
    units="photons",
    request_sha256=canonical_json_digest(_REQUEST),
    interval_estimator="family-mean-interval",
    independent_unit="original_primary_history",
    estimator_domain="full",
    sample_sha256="sample",
)
_BOUND = {
    **_INTERVAL,
    "scope": "matched_sample",
    "bound": 0.01,
    "evidence_sha256": "certificate-fixture",
}
_TARGET = dict(
    population="line",
    units="photons",
    interval_estimator="family-mean-interval",
    independent_unit="original_primary_history",
    variance_estimator="family-vov",
    absolute_target=0.1,
    relative_target=0.02,
    calibration_scale=0.0,
    calibration_sha256="calibration-fixture",
    certificate_evidence_sha256="certificate-fixture",
    variance_target=0.25,
    reference={"interval": [1.0, 1.0], "evidence_sha256": "analytic-reference"},
)
_BOUNDARY = dict(
    start="before recurring setup",
    stop="after synchronized usable output write",
    synchronized=True,
    included_phases=["setup", "transport", "scoring", "reduction", "output"],
    excluded_phases=["warmup"],
)


def _population(namespace):
    return freeze_population(
        scene=_REQUEST["scene"],
        arm="pyrite",
        role="confirmation",
        namespace=namespace,
        edges_keV=[0, 1, 2],
        exact=["yield"],
        fine=["bins"],
        shards=[dict(id="s", batch="b", stream="primary", start=0, count=4)],
    )


def _complete_scores(population, scores):
    scores = np.asarray(scores, dtype=float)
    fine = np.stack([scores, np.zeros(4)], axis=1)
    block = reduce_block(population, "s", 0, exact={"yield": scores}, fine={"bins": fine})
    shard = finish_shard(population, "s", [block])
    return merge_population(population, [shard])


def _contract(*, campaigns=("r1",), target=_TARGET, **options):
    return freeze_reliable_precision(
        request=_REQUEST,
        observables={"yield": target},
        campaigns={name: _population(name) for name in campaigns},
        looks=[{"line": 2}, {"line": 4}],
        budget_s=8.0,
        coverage=0.95,
        timing_boundary=_BOUNDARY,
        **options,
    )


def _look(count, elapsed, half_width, vov):
    return dict(
        counts={"line": count},
        elapsed_s=elapsed,
        statistics={
            "yield": dict(
                interval=_INTERVAL,
                interval_center=1.0,
                certificate=_BOUND,
                half_width=half_width,
                variance_statistic=vov,
                variance_estimator="family-vov",
                tail_pass=True,
                population_pass=True,
            )
        },
    )


def _attempt(contract, campaign="r1"):
    return dict(
        campaign=campaign,
        population_sha256=contract["campaigns"][campaign]["sha256"],
        contract_sha256=contract["sha256"],
        timing_boundary=contract["timing_boundary"],
        request_sha256=canonical_json_digest(_REQUEST),
        status="success",
        looks=[_look(2, 2, 0.12, 0.4), _look(4, 3, 0.05, 0.1)],
        output={"look_index": 1, "elapsed_s": 6, "sha256": "written", "usable": True},
    )


def test_matched_sample_bound_transfers_only_full_estimator_interval():
    result = numerical_allowance(0.1, _INTERVAL, _BOUND)
    assert result["remaining_allowance"] == pytest.approx(0.09)
    assert (
        numerical_allowance(0.1, {**_INTERVAL, "sample_sha256": "other"}, _BOUND)["state"]
        == "unsupported"
    )
    pruned = {**_INTERVAL, "estimator_domain": "pruned"}
    assert numerical_allowance(0.1, pruned, _BOUND)["state"] == "unsupported"
    uniform = {**_BOUND, "scope": "population_uniform"}
    assert numerical_allowance(0.1, pruned, uniform)["state"] == "evaluated"
    assert numerical_allowance(0.005, _INTERVAL, _BOUND)["state"] == "numerical_error_limited"


def test_fixed_budget_calibration_uses_whole_campaigns_and_unbiased_variance():
    populations = [_population(f"fixed-{i}") for i in range(3)]
    samples = [[0, 0, 0, 4], [0, 0, 0, 8], [0, 0, 0, 12]]
    records = [
        _complete_scores(pop, scores) for pop, scores in zip(populations, samples, strict=True)
    ]
    row = fixed_budget_variance_calibration(records, populations, units=4)["yield"]
    # Campaign means 1, 2, 3; individual mean variances 1, 4, 9.
    assert row["variance_calibration_ratio"] == pytest.approx(3 / 14)
    assert row["uncertainty_status"] == "unresolved"
    assert (
        fixed_budget_variance_calibration(records[:2], populations, units=4)["yield"][
            "variance_calibration_ratio"
        ]
        is None
    )
    with pytest.raises(ValueError, match="duplicate"):
        fixed_budget_variance_calibration(records + records[:1], populations, units=4)


def test_success_requires_first_permitted_joint_pass_and_usable_output():
    contract = _contract()
    attempt = _attempt(contract)
    result = replay_reliable_precision(contract, attempt)
    assert result["first_passing_look"] == 1
    assert result["time_to_reliable_precision_s"] == 6
    assert [look["passed"] for look in result["looks"]] == [False, True]

    attempt["looks"][0] = _look(2, 2, 0.04, 0.1)
    with pytest.raises(ValueError, match="first passing look"):
        replay_reliable_precision(contract, attempt)
    attempt["output"]["look_index"] = 0
    with pytest.raises(ValueError, match="continued after"):
        replay_reliable_precision(contract, attempt)
    attempt["looks"].pop()
    attempt["output"]["usable"] = False
    with pytest.raises(ValueError, match="usable output"):
        replay_reliable_precision(contract, attempt)


def test_preview_schedule_and_pins_cannot_change_after_freeze():
    contract = _contract()
    attempt = _attempt(contract)
    with pytest.raises(ValueError, match="digest"):
        replay_reliable_precision({**contract, "budget_s": 10}, attempt)
    attempt["looks"].pop(0)
    with pytest.raises(ValueError, match="frozen look"):
        replay_reliable_precision(contract, attempt)
    with pytest.raises(ValueError, match="include final output"):
        freeze_reliable_precision(
            request=_REQUEST,
            observables={"yield": _TARGET},
            campaigns={"r1": _population("r1")},
            looks=[{"line": 4}],
            budget_s=8,
            coverage=0.95,
            timing_boundary={
                **_BOUNDARY,
                "included_phases": ["setup", "transport", "scoring", "reduction"],
                "excluded_phases": ["output", "warmup"],
            },
        )


def test_completion_uses_all_attempts_and_caps_unobserved_quantiles():
    statuses = ["success"] * 6 + [
        "budget_exhaustion",
        "refusal",
        "numerical_failure",
        "operational_failure",
    ]
    campaigns = [f"r{i}" for i in range(10)]
    attempts = [
        (
            dict(
                campaign=campaign,
                status=status,
                time_to_reliable_precision_s=i + 1,
                output_sha256="written",
            )
            if status == "success"
            else dict(campaign=campaign, status=status)
        )
        for i, (campaign, status) in enumerate(zip(campaigns, statuses, strict=True))
    ]
    result = completion_summary(attempts, campaigns, budget_s=8)
    assert result["success_probability"] == 0.6
    assert result["success_probability_interval"] == pytest.approx([0.262378, 0.878448], abs=1e-6)
    median, high = result["quantiles"]
    assert median["seconds"] == 5
    assert median["upper_s"] is None
    assert high["status"] == "unresolved_at_budget"
    assert result["outcome_counts"]["operational_failure"] == 1
    incomplete = completion_summary(attempts[:-1], campaigns, budget_s=8)
    assert incomplete["status"] == "incomplete" and incomplete["success_probability"] is None


def test_observed_completion_does_not_qualify_coverage_for_a_missed_reference():
    contract = _contract()
    attempt = _attempt(contract)
    attempt["looks"][1]["statistics"]["yield"]["interval_center"] = 0.8
    report = analyze_reliable_precision(contract, [attempt], one_time_costs_s={"calibration": 3})
    assert report["reference_coverage"]["counts"]["missed"] == 1
    assert report["procedure_qualification"] == "unresolved"
    assert report["completion"]["success_probability"] == 1.0
    assert report["completion"]["one_time_costs_s"] == {"calibration": 3}
    assert report["completion"]["attempts"][0]["time_to_reliable_precision_s"] == 6


def test_coverage_bounds_distinguish_partial_reference_overlap_and_missing_campaigns():
    campaigns = ("covered", "missed", "overlap", "exhausted")
    target = {**_TARGET, "reference": {**_TARGET["reference"], "interval": [0.98, 1.02]}}
    contract = _contract(campaigns=campaigns, target=target)
    attempts = [_attempt(contract, name) for name in campaigns]
    attempts[1]["looks"][1]["statistics"]["yield"]["interval_center"] = 0.8
    attempts[2]["looks"][1]["statistics"]["yield"]["interval_center"] = 0.95
    attempts[3]["looks"][1] = _look(4, 3, 0.12, 0.4)
    attempts[3].update(status="budget_exhaustion", reason="final look failed")
    report = analyze_reliable_precision(contract, attempts)["reference_coverage"]
    assert report["counts"] == dict(
        covered=1, missed=1, unresolved=1, no_usable_output=1, missing=0
    )
    joint = report["covered_usable_output"]
    conditional = report["coverage_given_usable_output"]
    for row, n in ((joint, 4), (conditional, 3)):
        assert row["campaigns"] == n
        assert row["observed_fraction_bounds"] == [1 / n, 2 / n]
        lo, hi = row["probability_interval_given_reference_enclosure"]
        assert 0 < lo < 1 / n < 2 / n < hi < 1

    incomplete = analyze_reliable_precision(contract, attempts[:-1])["reference_coverage"]
    assert incomplete["counts"]["missing"] == 1
    assert incomplete["covered_usable_output"] is None
    assert incomplete["coverage_given_usable_output"] is None


def test_no_usable_outputs_bound_joint_attainment_only():
    contract = _contract()
    attempt = _attempt(contract)
    attempt.update(looks=[], status="refusal", reason="missing table")
    coverage = analyze_reliable_precision(contract, [attempt])["reference_coverage"]
    assert coverage["coverage_given_usable_output"] is None
    assert coverage["covered_usable_output"]["observed_fraction_bounds"] == [0, 0]


def test_confirmation_bounds_use_all_attempts_and_only_definite_reference_coverage():
    target = {**_TARGET, "reference": {**_TARGET["reference"], "interval": [0.98, 1.02]}}
    criteria = dict(alpha_per_bound=0.2, attainment_floor=0.2, conditional_coverage_floor=0.15)
    contract = _contract(
        campaigns=("covered", "overlap", "refused"), target=target, confirmation=criteria
    )
    covered, overlap, refused = [_attempt(contract, name) for name in contract["campaigns"]]
    overlap["looks"][1]["statistics"]["yield"]["interval_center"] = 0.95
    refused.update(looks=[], status="refusal", reason="missing table")

    report = analyze_reliable_precision(contract, [covered, overlap, refused])
    checks = report["confirmation_gates"]
    assert checks["attainment"]["lower_bound"] == pytest.approx(0.2871407)
    assert checks["conditional_reference_coverage"]["lower_bound"] == pytest.approx(1 - 0.8**0.5)
    assert checks["attainment"]["passed"] is True
    assert checks["conditional_reference_coverage"]["passed"] is False
    assert checks["comparison_eligible"] is False

    report = analyze_reliable_precision(contract, [covered, overlap])
    checks = report["confirmation_gates"]
    assert checks["attainment"]["lower_bound"] is None
    assert checks["conditional_reference_coverage"]["lower_bound"] is None
    assert checks["comparison_eligible"] is None

    overlap["looks"][1]["statistics"]["yield"]["interval_center"] = 1.0
    report = analyze_reliable_precision(contract, [covered, overlap, refused])
    assert report["confirmation_gates"]["comparison_eligible"] is True


_ACCURACY = dict(alpha_per_bound=0.025, attainment_floor=0.90, conditional_accuracy_floor=0.95)


def test_accuracy_checks_the_farthest_reference_endpoint_against_the_absolute_allowance():
    # The reference midpoint is 1 and its half-width is 1/32. A campaign
    # displaced by 3/32 fits exactly, even with a much narrower own interval.
    target = {
        **_TARGET,
        "absolute_target": 1 / 8,
        "reference": {**_TARGET["reference"], "interval": [31 / 32, 33 / 32]},
    }
    names = ("left", "right", "outside", "refused")
    contract = _contract(campaigns=names, target=target, confirmation=_ACCURACY)
    attempts = [_attempt(contract, name) for name in names]
    for attempt, center in zip(attempts[:3], [29 / 32, 35 / 32, 36 / 32], strict=True):
        attempt["looks"][1]["statistics"]["yield"]["interval_center"] = center
    attempts[-1].update(looks=[], status="refusal", reason="missing table")

    report = analyze_reliable_precision(contract, attempts)
    assert "reference_coverage" not in report
    assert report["reference_accuracy"]["counts"] == dict(
        accurate=2, missed=1, unresolved=0, no_usable_output=1, missing=0
    )
    for replay, expected in zip(
        report["completion"]["attempts"][:3], [True, True, False], strict=True
    ):
        assert replay["first_passing_look"] == 1
        assert replay["looks"][0]["reference_accuracy"] is None
        assert replay["looks"][1]["reference_accuracy"] == {"yield": expected}
        assert "reference_coverage" not in replay["looks"][1]
    gates = report["confirmation_gates"]
    assert gates["attainment"]["campaigns"] == 4
    accuracy = gates["conditional_reference_accuracy"]
    assert (accuracy["successes"], accuracy["campaigns"]) == (2, 3)
    assert accuracy["lower_bound"] == pytest.approx(0.09429932405)
    assert "conditional_reference_coverage" not in gates
    assert gates["comparison_eligible"] is False

    incomplete = analyze_reliable_precision(contract, attempts[:-1])["confirmation_gates"]
    assert incomplete["conditional_reference_accuracy"]["lower_bound"] is None
    assert incomplete["comparison_eligible"] is None


def test_accuracy_and_enclosure_are_mutually_exclusive_frozen_choices():
    with pytest.raises(ValueError, match="confirmation"):
        _contract(confirmation={**_ACCURACY, "conditional_coverage_floor": 0.95})
    with pytest.raises(ValueError, match="independent references"):
        _contract(target={**_TARGET, "reference": None}, confirmation=_ACCURACY)
    accuracy = _contract(confirmation=_ACCURACY)
    coverage = _contract(
        confirmation=dict(
            alpha_per_bound=0.025, attainment_floor=0.9, conditional_coverage_floor=0.95
        )
    )
    with pytest.raises(ValueError, match="frozen campaign"):
        replay_reliable_precision(coverage, _attempt(accuracy))


def test_hard_brem_confirmation_requires_115_usable_and_at_most_one_accuracy_miss():
    # Invert the binomial upper tails at 0.025 for p=0.90 (n=120) and
    # p=0.95 (n=115). The lower bounds cross the floors at 115 and 114.
    contract = _contract(campaigns=tuple(map(str, range(120))), confirmation=_ACCURACY)
    trials = [_attempt(contract, name) for name in contract["campaigns"]]
    for trial in trials[115:]:
        trial.update(looks=[], status="operational_failure", reason="failed write")
    del trials[0]["looks"][1]["statistics"]["yield"]["interval_center"]

    def gates():
        return analyze_reliable_precision(contract, trials)["confirmation_gates"]

    passed = gates()
    assert passed["comparison_eligible"] is True
    assert passed["attainment"]["successes"] == 115
    assert passed["conditional_reference_accuracy"]["successes"] == 114
    trials[114]["looks"][1]["statistics"]["yield"]["interval_center"] = 0.8
    assert gates()["conditional_reference_accuracy"]["passed"] is False
    trials[114].update(looks=[], status="refusal", reason="unavailable output")
    assert gates()["attainment"]["passed"] is False


@pytest.mark.parametrize(
    ("reason", "change"),
    [
        ("tail unresolved", {"tail_pass": False}),
        ("population gate", {"population_pass": False}),
        ("numerical budget exceeded", {"certificate": {**_BOUND, "bound": 0.2}}),
    ],
)
def test_procedure_records_failed_criteria_without_emitting_completion_time(reason, change):
    contract = _contract()
    attempt = _attempt(contract)
    attempt.update(status="budget_exhaustion", reason=reason)
    row = attempt["looks"][1]["statistics"]["yield"]
    row.update(change)
    report = analyze_reliable_precision(contract, [attempt])
    completion = report["completion"]["attempts"][0]
    assert completion["reason"] == reason
    assert completion["first_passing_look"] is None
    assert "time_to_reliable_precision_s" not in completion
    assert report["completion"]["success_probability"] == 0
