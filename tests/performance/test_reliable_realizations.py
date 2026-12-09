"""Analytic fixtures for complete-realization precision replay."""

import pytest

from pyrite._util.hashing import canonical_json_digest
from pyrite.perf._reliable_precision import (
    analyze_reliable_precision,
    evaluate_realization_look,
    freeze_reliable_precision,
    realization_variance_calibration,
    replay_reliable_precision,
)
from pyrite.perf._reliable_replicates import INTERVAL, VARIANCE, freeze_realization_campaign
from pyrite.perf.precision import grouped_scores

_REQUEST = dict(
    revision="analytic",
    tables="none",
    runtime="cpu",
    scripts="analytic",
    scene="signed-rare-scores",
    source="analytic",
    normalization="per-incident",
    route="analytic",
    precision="float64",
    grid="fixed",
    reflections="none",
    control_variate="analytic: frozen beta=1, exact population parameters",
)
_TARGET = dict(
    population="line",
    units="photons",
    interval_estimator=INTERVAL,
    independent_unit="sobol_scramble",
    variance_estimator=VARIANCE,
    absolute_target=25.0,
    calibration_scale=0.0,
    calibration_sha256="analytic",
    certificate_evidence_sha256="analytic",
    variance_target=0.51,
    min_realizations=4,
    max_centered_variance_share=0.75,
    lower_tail=dict(threshold=-5, min_count=1),
    upper_tail=dict(threshold=5, min_count=1),
    reference={"interval": [0.0, 0.0], "evidence_sha256": "analytic"},
)
_CERTIFICATE = dict(
    observable="yield",
    units="photons",
    request_sha256=canonical_json_digest(_REQUEST),
    interval_estimator=INTERVAL,
    independent_unit="sobol_scramble",
    scope="population_uniform",
    bound=0.0,
    evidence_sha256="analytic",
)


def _campaign(name, draws=8):
    return freeze_realization_campaign(
        scene=_REQUEST["scene"],
        arm="rqmc",
        unit="sobol_scramble",
        draws=draws,
        streams=[
            dict(entry=f"{name}-scramble-{i}", continuation=f"{name}-seed-{i}") for i in range(8)
        ],
    )


def _contract(campaigns, *, target=None):
    return freeze_reliable_precision(
        request=_REQUEST,
        observables={"yield": _TARGET if target is None else target},
        campaigns=campaigns,
        looks=[{"line": 4}, {"line": 8}],
        budget_s=10.0,
        coverage=0.95,
        timing_boundary=dict(
            start="before first draw",
            stop="after usable write",
            synchronized=True,
            included_phases=["setup", "transport", "scoring", "reduction", "output"],
            excluded_phases=["warmup"],
        ),
    )


def _rows(campaign, scores):
    return [
        dict(
            stream=stream,
            draws=campaign["draws"],
            unit=campaign["unit"],
            usable=True,
            spectrum_sha256=f"fixture-{i}",
            scores={"yield": y},
        )
        for i, (stream, y) in enumerate(zip(campaign["streams"], scores, strict=False))
    ]


def _attempt(contract, scores, *, status="success"):
    campaign = contract["campaigns"]["run"]
    return dict(
        campaign="run",
        population_sha256=campaign["sha256"],
        contract_sha256=contract["sha256"],
        request_sha256=canonical_json_digest(_REQUEST),
        timing_boundary=contract["timing_boundary"],
        status=status,
        reason="fixed cap",
        realizations=_rows(campaign, scores),
        looks=[
            dict(elapsed_s=elapsed, certificates={"yield": _CERTIFICATE}) for elapsed in (2.0, 4.0)
        ],
        output=dict(look_index=1, elapsed_s=5.0, usable=True, sha256="final-written"),
    )


def test_signed_sparse_realizations_use_both_tails_and_centered_variance():
    contract = _contract({"run": _campaign("run")})
    attempt = _attempt(contract, [0, 0, 0, 0, -8, 0, 8, 0])
    result = replay_reliable_precision(contract, attempt)
    assert result["first_passing_look"] == 1
    first, second = [look["statistics"]["yield"] for look in result["looks"]]
    assert first["variance_statistic"] is None
    assert first["half_width"] is None
    assert second["tail_evidence"]["lower_tail"]["observed_count"] == 1
    assert second["tail_evidence"]["upper_tail"]["observed_count"] == 1
    assert second["tail_evidence"]["max_centered_variance_share"] == 0.5
    assert second["variance_statistic"] == pytest.approx(0.5)
    # Two permitted looks give a two-sided alpha of .025 per look.
    # Student-t(7) at .9875 is 2.84124424858821, with SE sqrt(128 / 56).
    assert second["half_width"] == pytest.approx(2.84124424858821 * (128 / 56) ** 0.5)
    assert result["time_to_reliable_precision_s"] == 5.0


@pytest.mark.parametrize("scores", [[0] * 8, [7] * 8, [0] * 7 + [8]])
def test_zero_constant_and_single_unpaired_tail_cannot_qualify(scores):
    contract = _contract({"run": _campaign("run")})
    report = analyze_reliable_precision(
        contract, [_attempt(contract, scores, status="budget_exhaustion")]
    )
    assert report["completion"]["success_probability"] == 0
    assert report["completion"]["attempts"][0]["first_passing_look"] is None


def test_declared_realizations_refuse_partial_scrambles_look_gaps_and_reused_keys():
    contract = _contract({"run": _campaign("run")})
    attempt = _attempt(contract, [0, 0, 0, 0, -8, 0, 8, 0])
    attempt["realizations"][3]["draws"] = 4
    with pytest.raises(ValueError, match="frozen stream"):
        replay_reliable_precision(contract, attempt)
    attempt["realizations"][3]["draws"] = 8
    attempt["looks"].pop()
    with pytest.raises(ValueError, match="omitted or added"):
        replay_reliable_precision(contract, attempt)
    with pytest.raises(ValueError, match="balanced full scrambles"):
        _campaign("unbalanced", draws=7)
    other = freeze_realization_campaign(
        scene=_REQUEST["scene"],
        arm="rqmc",
        unit="sobol_scramble",
        draws=8,
        streams=[dict(entry=f"run-scramble-{i}", continuation=f"other-seed-{i}") for i in range(8)],
    )
    with pytest.raises(ValueError, match="reused cross-campaign"):
        _contract({"run": _campaign("run"), "other": other})


def test_fixed_budget_uses_whole_scrambles_and_retains_incomplete_campaigns():
    campaigns = {name: _campaign(name) for name in ("a", "b")}
    contract = _contract(campaigns)
    # Every scramble consists of eight perfectly dependent points. Independent
    # units give s²/n = 1/7 in each campaign. Campaign means are 0 and 1.
    evidence = {
        "a": _rows(campaigns["a"], [-1, 1] * 4),
        "b": _rows(campaigns["b"], [0, 2] * 4),
    }
    row = realization_variance_calibration(contract, evidence)["yield"]
    assert row["mean_reported_variance"] == pytest.approx(1 / 7)
    assert row["variance_calibration_ratio"] == pytest.approx(3.5)
    evidence["b"].pop()
    row = realization_variance_calibration(contract, evidence)["yield"]
    assert row["independent_campaigns"] == 1
    assert row["variance_calibration_ratio"] is None
    assert row["uncertainty_status"] == "unresolved"


def test_split_families_preserve_daughter_covariance_and_zero_histories():
    # Two perfectly correlated daughters score in the same rare history.
    families = grouped_scores([3, 3], [2.0, 2.0], 4)
    assert families.tolist() == [0.0, 0.0, 0.0, 4.0]
    assert families.var(ddof=1) / len(families) == pytest.approx(1.0)


def test_replay_rejects_data_collected_after_the_first_passing_look():
    contract = _contract({"run": _campaign("run")})
    attempt = _attempt(contract, [-8, 0, 8, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="continued after"):
        replay_reliable_precision(contract, attempt)
    attempt["looks"] = attempt["looks"][:1]
    attempt["realizations"] = attempt["realizations"][:4]
    attempt["output"]["look_index"] = 0
    assert replay_reliable_precision(contract, attempt)["first_passing_look"] == 0


def _control_variate_campaign(name, *, proxy_draws=4, reused_key=None):
    return freeze_realization_campaign(
        scene=_REQUEST["scene"],
        arm="control-variate",
        unit="iid_realization",
        draws=2,
        proxy_draws=proxy_draws,
        streams=[
            dict(
                entry=f"{name}-entry-{i}",
                continuation=f"{name}-fine-{i}",
                proxy=reused_key if i == 0 and reused_key is not None else f"{name}-proxy-{i}",
            )
            for i in range(8)
        ],
    )


def test_separately_sampled_proxy_contributes_to_precision_and_calibration():
    campaigns = {name: _control_variate_campaign(name) for name in ("a", "b")}
    target = {**_TARGET, "independent_unit": "iid_realization"}
    contract = _contract(campaigns, target=target)
    # Balanced product of the two independent cohort means. The residual
    # contributes population variance 9, and the scaled proxy contributes 9.
    # The eight combined scores have mean 3 and centered sum of squares 144.
    residuals = [-3, 3] * 4
    proxy_means = [0, 0, 6, 6] * 2
    evidence = {}
    for offset, (name, campaign) in enumerate(campaigns.items()):
        records = _rows(campaign, [value + offset for value in residuals])
        for row, value in zip(records, proxy_means, strict=True):
            row.update(proxy_draws=4, proxy_scores={"yield": value})
        evidence[name] = records
    decision = evaluate_realization_look(
        contract,
        "a",
        1,
        evidence["a"],
        elapsed_s=4,
        certificates={"yield": {**_CERTIFICATE, "independent_unit": "iid_realization"}},
    )
    result = decision["statistics"]["yield"]
    assert result["interval_center"] == pytest.approx(3)
    assert result["half_width"] == pytest.approx(2.84124424858821 * (144 / 56) ** 0.5)
    assert result["variance_terms"] == pytest.approx(
        {"residual": 72 / 56, "independent_proxy": 72 / 56}
    )
    calibration = realization_variance_calibration(contract, evidence)["yield"]
    assert calibration["mean_reported_variance"] == pytest.approx(144 / 56)
    assert calibration["variance_calibration_ratio"] == pytest.approx(7 / 36)

    evidence["a"][2]["proxy_draws"] = 3
    with pytest.raises(ValueError, match="proxy budget"):
        realization_variance_calibration(contract, evidence)


def test_control_variate_refuses_reused_proxy_stream_or_changed_allocation():
    target = {**_TARGET, "independent_unit": "iid_realization"}
    first = _control_variate_campaign("a")
    other = _control_variate_campaign("b", reused_key="a-fine-0")
    with pytest.raises(ValueError, match="reused"):
        _contract({"a": first, "b": other}, target=target)
    with pytest.raises(ValueError, match="draw budget"):
        _contract({"a": first, "b": _control_variate_campaign("b", proxy_draws=5)}, target=target)


def test_final_write_timeout_retains_attainment_without_usable_completion():
    contract = _contract({"run": _campaign("run")})
    attempt = _attempt(contract, [0, 0, 0, 0, -8, 0, 8, 0], status="budget_exhaustion")
    attempt.update(terminal_elapsed_s=11, reason="elapsed cap during final write")
    result = replay_reliable_precision(contract, attempt)
    assert result["first_passing_look"] == 1
    assert result["terminal_elapsed_s"] == 11
    assert "time_to_reliable_precision_s" not in result
    attempt["terminal_elapsed_s"] = 9
    with pytest.raises(ValueError, match="requires an elapsed timeout"):
        replay_reliable_precision(contract, attempt)


def test_complete_roulette_scores_include_transport_and_roulette_noise():
    # Y is 1 or 5 with equal probability, prediction Z=3, keep p=1/4.
    # The two retained values (-5, 11) each have probability 1/8.
    # The skipped value 3 has probability 3/4. Exact Var=4+12 and M4=1024.
    campaign = freeze_realization_campaign(
        scene=_REQUEST["scene"],
        arm="roulette",
        unit="iid_realization",
        draws=1,
        streams=[
            dict(entry=f"entry-{i}", continuation=f"family-and-roulette-{i}") for i in range(8)
        ],
    )
    target = {
        **_TARGET,
        "independent_unit": "iid_realization",
        "lower_tail": {"threshold": -5, "min_count": 1},
    }
    contract = _contract({"run": campaign}, target=target)
    records = _rows(campaign, [-5, 3, 3, 3, 3, 3, 3, 11])
    decision = evaluate_realization_look(
        contract,
        "run",
        1,
        records,
        elapsed_s=4,
        certificates={"yield": {**_CERTIFICATE, "independent_unit": "iid_realization"}},
    )
    result = decision["statistics"]["yield"]
    assert decision["passed"]
    assert result["interval_center"] == 3
    assert result["variance_statistic"] == pytest.approx(0.5)
    assert result["half_width"] == pytest.approx(2.84124424858821 * (128 / 56) ** 0.5)
    assert result["tail_evidence"]["lower_tail"]["observed_count"] == 1
    assert result["tail_evidence"]["upper_tail"]["observed_count"] == 1

    attempt = _attempt(contract, [], status="success")
    attempt["realizations"] = records
    for look in attempt["looks"]:
        look["certificates"] = {
            "yield": {**_CERTIFICATE, "independent_unit": "iid_realization"},
        }
    replay = replay_reliable_precision(contract, attempt)
    assert replay["looks"][1] == decision
    assert replay["time_to_reliable_precision_s"] == 5.0
