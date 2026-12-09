"""Repeated-look diagnostics over independent, complete spectral realizations."""

from collections.abc import Mapping
from typing import cast

import numpy as np
from scipy.stats import t

from .._util.hashing import canonical_json_digest
from ..montecarlo.runner.adaptive import RunningMoments
from ._convergence_resources import _integer, _positive
from ._spectral_primary import _open, _sealed

SCHEMA = "pyrite.spectral-realization-campaign.v1"
INTERVAL = "realization-student-t-bonferroni"
VARIANCE = "realization-centered-m4-over-m2-squared"
_UNITS = {"iid_realization", "sobol_scramble"}


def freeze_realization_campaign(*, scene, arm, unit, draws, streams, proxy_draws=None):
    """Pin a complete realization, including the independent CV arm when used.

    For a two-sample control variate, draws counts paired fine roots and
    proxy_draws counts independent proxy roots. The adapter freezes the
    coefficient in the benchmark request before either arm is evaluated.
    """
    _integer(draws, "draws per realization")
    if unit not in _UNITS or (unit == "sobol_scramble" and draws & (draws - 1)):
        raise ValueError("Sobol realizations require balanced full scrambles")
    fields = {"entry", "continuation"}
    if proxy_draws is not None:
        _integer(proxy_draws, "independent proxy draws")
        if unit != "iid_realization":
            raise ValueError("independent proxy draws require IID realizations")
        fields.add("proxy")
    streams = [dict(stream) for stream in streams]
    if len(streams) < 2 or any(
        set(row) != fields or not all(isinstance(key, str) and key for key in row.values())
        for row in streams
    ):
        raise ValueError("declare all stream keys for each complete realization")
    _check_streams(streams)
    payload = dict(
        schema=SCHEMA,
        scene=scene,
        arm=arm,
        role="confirmation",
        unit=unit,
        draws=draws,
        streams=streams,
    )
    if proxy_draws is not None:
        payload["proxy_draws"] = proxy_draws
    return _sealed(payload)


def _check_streams(streams):
    for field in streams[0]:
        if len({row[field] for row in streams}) != len(streams):
            raise ValueError("reused cross-campaign realization stream")
    if "proxy" in streams[0]:
        fine = {row[key] for row in streams for key in ("entry", "continuation")}
        if fine.intersection(row["proxy"] for row in streams):
            raise ValueError("reused fine stream in independent proxy sample")


def admit_realization_campaigns(campaigns, targets, looks):
    """Check stream uniqueness and freeze the screening policy for each observable."""
    first = campaigns[0]
    populations = {row["population"] for row in targets.values()}
    if len(populations) != 1:
        raise ValueError("realization campaigns use one shared population")
    counts = [next(iter(look.values())) for look in looks]
    if counts[0] < 2:
        raise ValueError("a realization look needs at least two complete realizations")
    for campaign in campaigns:
        _open(campaign)
        if any(
            campaign.get(key) != first.get(key)
            for key in ("schema", "arm", "unit", "draws", "proxy_draws")
        ):
            raise ValueError("realization campaigns must share an arm, unit and draw budget")
        if len(campaign["streams"]) != counts[-1]:
            raise ValueError("realization campaign size must match the final look")
    _check_streams([row for campaign in campaigns for row in campaign["streams"]])
    for target in targets.values():
        _admit_target(target, first["unit"])


def _admit_target(target, unit):
    if (target["independent_unit"], target["interval_estimator"], target["variance_estimator"]) != (
        unit,
        INTERVAL,
        VARIANCE,
    ):
        raise ValueError("unsupported realization estimator or independent unit")
    _integer(target["min_realizations"], "minimum realizations")
    if _positive(target["max_centered_variance_share"], "centered variance share") > 1:
        raise ValueError("invalid centered variance share")
    for side in ("lower_tail", "upper_tail"):
        tail = target.get(side)
        if tail is not None:
            if not np.isfinite(tail["threshold"]):
                raise ValueError("nonfinite score tail threshold")
            _integer(tail["min_count"], "minimum observed tail count")
    lower, upper = target.get("lower_tail"), target.get("upper_tail")
    if lower and upper and lower["threshold"] >= upper["threshold"]:
        raise ValueError("score tail thresholds must be ordered")


def matched_sample_policy(request, targets):
    """Return the frozen policy digest for a full-to-output realization transfer."""
    if "matched_sample_policy" not in request:
        return None
    policy = request["matched_sample_policy"]
    if (
        not isinstance(policy, dict)
        or set(policy) != {"full", "output"}
        or not all(policy.values())
        or policy["full"] == policy["output"]
    ):
        raise ValueError("matched-sample policy requires distinct full and output scoring policies")
    digest = canonical_json_digest(policy)
    if any(
        target.get("estimator_domain", "full") != "full"
        or target["certificate_evidence_sha256"] != digest
        for target in targets.values()
    ):
        raise ValueError(
            "matched-sample targets require the full estimator and frozen policy digest"
        )
    return digest


def matched_output_scores(contract, records):
    """Admit output readbacks that the adapter scored on the same histories."""
    targets = contract["observables"]
    policy_sha = matched_sample_policy(contract["request"], targets)
    if policy_sha is None:
        return None
    outputs = []
    for row in records:
        output = row.get("matched_output", {})
        scores = output.get("scores", {})
        if (
            output.get("policy_sha256") != policy_sha
            or output.get("stream") != row["stream"]
            or not output.get("spectrum_sha256")
            or set(scores) != set(targets)
        ):
            raise ValueError("missing or incompatible matched output readback")
        outputs.append([scores[name] for name in targets])
    values = np.asarray(outputs, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite matched output scores")
    return values


def realization_scores(campaign, records, names):
    """Admit written realizations, adding each residual and scaled proxy mean."""
    scores, proxy = _realization_components(campaign, records, names)
    return scores if proxy is None else scores + proxy


def _realization_components(campaign, records, names):
    _open(campaign)
    names = tuple(names)
    if len(records) > len(campaign["streams"]):
        raise ValueError("realization prefix exceeds the frozen campaign")
    for row, stream in zip(records, campaign["streams"], strict=False):
        if (
            row["stream"] != stream
            or row["draws"] != campaign["draws"]
            or row["unit"] != campaign["unit"]
            or row.get("usable") is not True
            or not row.get("spectrum_sha256")
            or set(row["scores"]) != set(names)
        ):
            raise ValueError("realization differs from the frozen stream, budget or score layout")
    scores = np.array([[row["scores"][name] for name in names] for row in records], dtype=float)
    proxy_draws = campaign.get("proxy_draws")
    proxy = None
    if proxy_draws is not None:
        if any(
            row.get("proxy_draws") != proxy_draws or set(row.get("proxy_scores", {})) != set(names)
            for row in records
        ):
            raise ValueError("realization differs from the frozen proxy budget or score layout")
        proxy = np.array(
            [[row["proxy_scores"][name] for name in names] for row in records], dtype=float
        )
        if not np.isfinite(proxy).all() or not np.isfinite(scores + proxy).all():
            raise ValueError("nonfinite control-variate realization scores")
    if not np.all(np.isfinite(scores)):
        raise ValueError("nonfinite realization scores")
    return scores, proxy


def _tail_evidence(samples, centered, m2, target):
    share = float(np.max(centered**2) / m2) if m2 > 0 else None
    passed = share is not None and share <= target["max_centered_variance_share"]
    evidence: dict[str, float | dict | None] = dict(
        min_score=float(samples.min()),
        max_score=float(samples.max()),
        max_centered_variance_share=share,
    )
    for side, compare in (("lower_tail", np.less_equal), ("upper_tail", np.greater_equal)):
        policy = target.get(side)
        if policy is not None:
            count = int(np.count_nonzero(compare(samples, policy["threshold"])))
            evidence[side] = dict(policy, observed_count=count)
            passed &= count >= policy["min_count"]
    return evidence, passed


def _statistic(samples, target, alpha):
    moments = RunningMoments()
    moments.add_block(samples)
    if not np.isfinite([moments.mean, moments.m2, moments.m4]).all():
        raise ValueError("nonfinite realization moments")
    raw = moments.variance_of_variance()
    if moments.m2 == 0 or raw is None:
        variance_statistic, half_width = None, None
    else:
        variance_statistic = raw + 1.0 / moments.n
        se = np.sqrt(moments.m2 / (moments.n - 1) / moments.n)
        half_width = float(t.ppf(1 - alpha / 2, moments.n - 1) * se)
    tails, passed = _tail_evidence(samples, samples - moments.mean, moments.m2, target)
    return dict(
        interval_center=moments.mean,
        half_width=half_width,
        variance_statistic=variance_statistic,
        variance_estimator=VARIANCE,
        tail_pass=passed,
        tail_evidence=tails,
        population_pass=moments.n >= target["min_realizations"],
    )


def realization_look(contract, campaign, index, records, *, elapsed_s, certificates: Mapping):
    """Compute a look with nominal Bonferroni allocation across scores and looks.

    Student-t coverage under skew and the observed-tail gates require campaign
    evidence at the frozen schedule.
    """
    counts = contract["looks"][index]
    size = next(iter(counts.values()))
    if len(records) < size:
        raise ValueError("missing complete realizations for the frozen look")
    prefix = records[:size]
    targets = contract["observables"]
    scores, proxy = _realization_components(campaign, prefix, targets)
    complete = scores if proxy is None else scores + proxy
    output = matched_output_scores(contract, prefix)
    if output is not None and certificates:
        raise ValueError("matched output readbacks supply the numerical certificates")
    alpha = (1 - contract["simultaneous_coverage"]) / (len(targets) * len(contract["looks"]))
    request_sha = canonical_json_digest(contract["request"])
    sample_sha = canonical_json_digest(prefix)
    statistics = {}
    for column, (name, target) in enumerate(targets.items()):
        interval = dict(
            observable=name,
            units=target["units"],
            interval_estimator=INTERVAL,
            independent_unit=campaign["unit"],
            request_sha256=request_sha,
            sample_sha256=sample_sha,
            estimator_domain=target.get("estimator_domain", "full"),
        )
        diagnostics = _statistic(complete[:, column], target, alpha)
        certificate = certificates.get(name)
        if output is not None:
            output_center = float(output[:, column].mean())
            full_center = cast(float, diagnostics["interval_center"])
            certificate = dict(
                interval,
                scope="matched_sample",
                bound=abs(output_center - full_center),
                evidence_sha256=target["certificate_evidence_sha256"],
                output_center=output_center,
            )
        statistics[name] = dict(diagnostics, interval=interval, certificate=certificate)
        if proxy is not None:
            statistics[name]["variance_terms"] = dict(
                residual=float(scores[:, column].var(ddof=1) / size),
                independent_proxy=float(proxy[:, column].var(ddof=1) / size),
            )
    return dict(counts=counts, elapsed_s=elapsed_s, statistics=statistics)
