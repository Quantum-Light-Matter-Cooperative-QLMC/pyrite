"""Resource and population forecasts for fixed spectral evidence."""

import math
import re

from ._convergence_resources import _integer, _positive
from ._spectral_equivalence import freeze_spectral_comparison, spectral_equivalence
from ._spectral_primary import (
    _open,
    _sealed,
    admit_populations,
    freeze_population,
    population_outcome,
)
from .precision import spectral_precision

PLAN_SCHEMA = "pyrite.spectral-precision-plan.v1"
BASELINE_D = dict(integrated=0.02, spectrum=0.02, core=0.05)
TIMING_PHASES = {"setup", "transport", "scoring", "reduction", "output", "warmup"}
WARM_REQUEST_PHASES = {"transport", "scoring", "reduction"}
WARM_REQUEST_KIND = "spectral-warm-request-v1"
WARM_REQUEST_ENDPOINTS = {
    "geant4": ("after warm-up BeamOn, before measured reseed", "worker tally merge complete"),
    "pyrite": (
        "after warm-up and audit, before first transport block",
        "final CUDA synchronization",
    ),
}


def warm_request_boundary(engine):
    """Describe the adapter interval charged once per warm spectral shard."""
    start, stop = WARM_REQUEST_ENDPOINTS[engine]
    return dict(
        kind=WARM_REQUEST_KIND,
        engine=engine,
        start=start,
        stop=stop,
        synchronized=True,
        included_phases=sorted(WARM_REQUEST_PHASES),
        excluded_phases=sorted(TIMING_PHASES - WARM_REQUEST_PHASES),
    )


def _timing_boundary(boundary):
    included = set(boundary["included_phases"])
    excluded = set(boundary["excluded_phases"])
    if (
        not boundary["start"]
        or not boundary["stop"]
        or boundary["synchronized"] is not True
        or included | excluded != TIMING_PHASES
        or included & excluded
        or not WARM_REQUEST_PHASES <= included
    ):
        raise ValueError(
            "timing boundary must define synchronized elapsed work and excluded phases"
        )
    normalized = dict(boundary, included_phases=sorted(included), excluded_phases=sorted(excluded))
    if boundary.get("kind") == WARM_REQUEST_KIND:
        engine = boundary.get("engine")
        if engine not in WARM_REQUEST_ENDPOINTS or normalized != warm_request_boundary(engine):
            raise ValueError("warm request boundary does not match the adapter's measured interval")
    return normalized


def _validate_profiling_repeats(repeats, pilot):
    if not repeats or len({run["id"] for run in repeats}) != len(repeats):
        raise ValueError("timing requires distinct measured repeats")
    for run in repeats:
        prof = _open(run["population"])
        if (
            prof["role"] != "profiling"
            or any(
                prof[key] != pilot[key]
                for key in ("scene", "arm", "edges_keV", "exact", "fine", "projections")
            )
            or run["n"] != sum(row["count"] for row in prof["shards"])
        ):
            raise ValueError("timing repeat must bind a separate, matching profiling population")


def _profiling_runtime_digest(repeats):
    digests = [run.get("runtime_sha256") for run in repeats]
    if all(digest is None for digest in digests):
        return None
    if (
        any(
            not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            for digest in digests
        )
        or len(set(digests)) != 1
    ):
        raise ValueError(
            "profiling repeats changed adapter runtime configuration or lack its digest"
        )
    return digests[0]


def _timing(config, pilot):
    """Keep measured rates and admit a forecast only at established saturation."""
    boundary = _timing_boundary(config["timing_boundary"])
    if (
        boundary.get("kind") == WARM_REQUEST_KIND
        and pilot["arm"] in WARM_REQUEST_ENDPOINTS
        and boundary["engine"] != pilot["arm"]
    ):
        raise ValueError("warm request boundary belongs to a different adapter")
    repeats = config["timing_repeats"]
    _validate_profiling_repeats(repeats, pilot)
    if not all(isinstance(config[key], str) and config[key] for key in ("hardware", "runtime")):
        raise ValueError("timing needs hardware and runtime identities")
    saturation = config["saturation_n"]
    if saturation is not None:
        _integer(saturation, "measured saturation onset")
    if any(run["status"] != "ok" for run in repeats):
        return dict(
            status="unqualified",
            reason="a timing repeat did not complete",
            timing_repeats=repeats,
            timing_boundary=boundary,
        )
    rates, peaks, device_peaks, capacities = [], [], [], []
    for run in repeats:
        if boundary.get("kind") == WARM_REQUEST_KIND and (
            not run.get("timing_boundary") or _timing_boundary(run["timing_boundary"]) != boundary
        ):
            raise ValueError("profiling repeat changed the adapter timing boundary")
        n = _integer(run["n"], "timing count")
        seconds = _positive(run["elapsed_s"], "measured elapsed")
        counts = [shard["count"] for shard in run["population"]["shards"]]
        if saturation is not None and min(counts) < saturation:
            raise ValueError("profiling shard below the measured saturation count")
        capacities.append(max(counts))
        rates.append(seconds / n)
        peaks.append(_integer(run["peak_memory_bytes"], "peak memory"))
        device_peaks.append(_integer(run["peak_device_bytes"], "device memory", zero=True))
    margin = _positive(config["memory_margin"], "memory margin")
    if margin < 1:
        raise ValueError("memory margin must be at least one")
    timing = dict(
        timing_boundary=boundary,
        timing_repeats=repeats,
        rates_s_per_primary=rates,
        saturation_n=saturation,
        host_bytes=math.ceil(max(peaks) * margin),
        device_bytes=math.ceil(max(device_peaks) * margin),
        hardware=config["hardware"],
        runtime=config["runtime"],
    )
    digest = _profiling_runtime_digest(repeats)
    if digest is not None:
        timing["runtime_sha256"] = digest
    if saturation is None:
        return dict(
            timing,
            status="unqualified",
            reason="profiling did not establish a saturation count",
            max_observed_shard_n=max(capacities),
        )
    return dict(timing, status="ok", seconds_per_primary=max(rates), capacity=min(capacities))


def _exceeded(limits, seconds, host, device):
    usage = dict(budget_s=seconds, max_host_bytes=host, max_device_bytes=device)
    return [key for key, value in usage.items() if value is not None and value > limits[key]]


def _scenario(n, timing, limits, repeats, batches, *, allow_split):
    saturation = timing["saturation_n"]
    capacity = timing["capacity"]
    per_batch = max(saturation, (n + batches - 1) // batches)
    shards_per_batch = (per_batch + capacity - 1) // capacity if allow_split else 1
    per_batch = max(per_batch, shards_per_batch * saturation)
    histories = per_batch * batches
    seconds = histories * timing["seconds_per_primary"]
    max_n = limits["max_n"]
    exceeded = _exceeded(limits, repeats * seconds, timing["host_bytes"], timing["device_bytes"])
    if per_batch > shards_per_batch * capacity:
        exceeded.append("shard_capacity")
    if max_n is not None and histories > max_n:
        exceeded.append("max_n")
    scenario = dict(
        status="over-budget" if exceeded else "planned",
        exceeded=exceeded,
        n=histories,
        seconds_per_repeat=seconds,
        batch_n=per_batch,
        total_n=repeats * histories,
        total_shards=repeats * batches * shards_per_batch,
        total_s=repeats * seconds,
        budget_s_per_primary=limits["budget_s"] / (repeats * histories),
    )
    if shards_per_batch > 1:
        scenario["shards_per_batch"] = shards_per_batch
    return scenario


def _budget_batch_limit(timing, limits, repeats, batches, *, allow_split):
    limit = math.floor(limits["budget_s"] / (repeats * batches * timing["seconds_per_primary"]))
    max_n = limits["max_n"]
    if max_n is not None:
        limit = min(limit, max_n // batches)
    capacity = timing["capacity"]
    if not allow_split:
        return min(capacity, limit)
    full, remainder = divmod(limit, capacity)
    # Between two feasible shard-count intervals, use the previous maximum.
    if remainder and limit < (full + 1) * timing["saturation_n"]:
        return full * capacity
    return limit


def _arm_plan(pilot, core, options, config):
    limits = options["limits"]
    repeats = options["repeats"]
    batches = options["batches"]
    targets = options["targets"]
    fixed_n = options["fixed_n"]
    allow_split = options.get("allow_multi_shard_batches", False)
    precision = spectral_precision(pilot, core, targets, pilot_alpha=options["alpha"])
    timing = (
        _timing(config, pilot["population"])
        if config is not None
        else dict(status="missing", reason="timing evidence unavailable")
    )
    scenarios = {}
    if timing["status"] != "ok":
        scenarios = {
            key: dict(status=timing["status"], reason=timing["reason"])
            for key in ("fixed_n", "fixed_budget", "equal_precision")
        }
        return dict(precision=precision, timing=timing, scenarios=scenarios)
    per_batch = _budget_batch_limit(timing, limits, repeats, batches, allow_split=allow_split)
    scenarios["fixed_budget"] = _scenario(
        per_batch * batches, timing, limits, repeats, batches, allow_split=allow_split
    )
    scenarios["fixed_n"] = _scenario(
        fixed_n, timing, limits, repeats, batches, allow_split=allow_split
    )
    if scenarios["fixed_n"]["n"] != fixed_n:
        scenarios["fixed_n"].update(
            status="unqualified", reason="fixed N incompatible with batches or saturation"
        )
    if precision["status"] == "forecast":
        binding, row = max(precision["metrics"].items(), key=lambda pair: pair[1]["required_n"])
        scenarios["equal_precision"] = _scenario(
            row["required_n"], timing, limits, repeats, batches, allow_split=allow_split
        )
        scenarios["equal_precision"]["binding"] = binding
    else:
        scenarios["equal_precision"] = dict(status=precision["status"])
    return dict(precision=precision, timing=timing, scenarios=scenarios)


def _confirmation_shards(batch_n, batches, shards_per_batch):
    size, extra = divmod(batch_n, shards_per_batch)
    start = 0
    for i in range(batches):
        batch = f"batch-{i}"
        for j in range(shards_per_batch):
            shard = batch if shards_per_batch == 1 else f"{batch}-shard-{j}"
            count = size + (j < extra)
            yield dict(id=shard, batch=batch, stream=shard, start=start, count=count)
            start += count


def _repeat_populations(pilot, scenarios, options):
    pop = pilot["population"]
    arm = pop["arm"]
    planned = {}
    for name, scenario in scenarios.items():
        if scenario["status"] != "planned":
            continue
        records = []
        for repeat in range(options["repeats"]):
            shards = list(
                _confirmation_shards(
                    scenario["batch_n"], options["batches"], scenario.get("shards_per_batch", 1)
                )
            )
            records.append(
                freeze_population(
                    scene=pop["scene"],
                    arm=arm,
                    role="confirmation",
                    namespace=f"{options['confirmation_namespace']}/{arm}/{name}/{repeat}",
                    edges_keV=pop["edges_keV"],
                    exact=pop["exact"],
                    fine=pop["fine"],
                    projections=pop["projections"],
                    shards=shards,
                )
            )
        planned[name] = records
    return planned


def _relative_rates(arms):
    if len(arms) != 2:
        return {}
    a, b = arms.values()
    ta, tb = a["timing"], b["timing"]
    if ta["status"] != "ok" or tb["status"] != "ok":
        return dict(status="unqualified", reason="both arms need qualified timing evidence")
    left, right = ta["timing_boundary"], tb["timing_boundary"]
    shared_warm_request = left.get("kind") == right.get("kind") == WARM_REQUEST_KIND
    if left != right and not shared_warm_request:
        return dict(status="unqualified", reason="incomparable timing boundaries")
    rate_ratio = tb["seconds_per_primary"] / ta["seconds_per_primary"]
    pa, pb = a["precision"]["metrics"], b["precision"]["metrics"]
    decomposed = {}
    for key in sorted(pa.keys() & pb.keys()):
        va, vb = pa[key]["variance_coefficient"], pb[key]["variance_coefficient"]
        if va and vb:
            decomposed[key] = dict(
                variance_ratio_right_over_left=vb / va,
                matched_rse_time_ratio_right_over_left=rate_ratio * vb / va,
            )
    return dict(
        status="comparable",
        seconds_per_primary_ratio_right_over_left=rate_ratio,
        precision_metrics=decomposed,
    )


def _check_options(options):
    for name in ("fixed_n", "repeats", "batches"):
        _integer(options[name], name)
    if options["batches"] < 3 or not options["confirmation_namespace"]:
        raise ValueError("require at least three independent batches and a frozen namespace")
    if not isinstance(options.get("allow_multi_shard_batches", False), bool):
        raise ValueError("allow_multi_shard_batches must be a boolean")
    limits = options["limits"]
    _positive(limits["budget_s"], "total repeat budget")
    if limits["max_n"] is not None:
        _integer(limits["max_n"], "max_n")
    for name in ("max_host_bytes", "max_device_bytes"):
        _integer(limits[name], name, zero=name == "max_device_bytes")


def plan_spectral_resources(pilots, core, options, timings, comparisons=()):
    """Forecast fixed-N, fixed-budget and equal-precision repeat populations."""
    _check_options(options)
    _open(core)
    pilot_populations = [_open(pilot)["population"] for pilot in pilots]
    admit_populations(*pilot_populations)
    arms = {}
    for pilot in pilots:
        arm = pilot["population"]["arm"]
        if arm in arms:
            raise ValueError("combine each arm's designated variance pilot before planning")
        row = _arm_plan(pilot, core, options, timings.get(arm))
        row["confirmation"] = _repeat_populations(pilot, row["scenarios"], options)
        arms[arm] = row
    confirmations = [
        pop for row in arms.values() for repeats in row["confirmation"].values() for pop in repeats
    ]
    other_populations = options.get("other_populations", [])
    admit_populations(
        *pilot_populations, *confirmations, *_profiling_populations(arms), *other_populations
    )
    return _sealed(
        dict(
            schema=PLAN_SCHEMA,
            core=core,
            options=options,
            arms=arms,
            arm_order=list(arms),
            relative_rates=_relative_rates(arms),
            pilots=pilot_populations,
            comparisons=_comparison_plans(arms, comparisons),
        )
    )


def _profiling_populations(arms):
    return [
        run["population"]
        for arm in arms.values()
        for run in arm["timing"].get("timing_repeats", ())
    ]


def _comparison_plans(arms, specifications):
    plans = []
    for spec in specifications:
        scenario = spec["scenario"]
        left = arms[spec["left"]]["confirmation"].get(scenario, [])
        right = arms[spec["right"]]["confirmation"].get(scenario, [])
        alpha = spec["alpha"] / max(1, len(left))
        tests = (
            [
                freeze_spectral_comparison(a, b, spec["tests"], alpha=alpha)
                for a, b in zip(left, right, strict=True)
            ]
            if left and right
            else []
        )
        plans.append(dict(specification=spec, repeats=tests))
    return plans


def _review_comparisons(comparisons, admitted):
    result = []
    for row in comparisons:
        repeats = []
        for plan in row["repeats"]:
            records = [admitted.get(plan[side]) for side in ("left", "right")]
            if any(record is None for record in records):
                repeats.append({test["id"]: dict(status="missing") for test in plan["tests"]})
            else:
                repeats.append(
                    spectral_equivalence(plan, *(record["evidence"] for record in records))
                )
        result.append(
            dict(
                specification=row["specification"],
                repeats=repeats,
                status="evaluated" if repeats else "unqualified",
            )
        )
    return result


def analyze_spectral_confirmation(plan, submissions):
    """Match every held-out repeat to its frozen count, role, streams and timing."""
    plan = _open(plan)
    if plan["schema"] != PLAN_SCHEMA:
        raise ValueError("unknown spectral precision plan")
    admitted = {}
    for submission in submissions:
        pop = _open(submission["evidence"])["population"]
        key = pop["sha256"]
        if key in admitted:
            raise ValueError("duplicate held-out repeat")
        admitted[key] = submission
    populations = [
        pop
        for row in plan["arms"].values()
        for group in row["confirmation"].values()
        for pop in group
    ]
    admit_populations(
        *plan["pilots"],
        *populations,
        *_profiling_populations(plan["arms"]),
        *plan["options"].get("other_populations", []),
    )
    if set(admitted) - {pop["sha256"] for pop in populations}:
        raise ValueError("unplanned confirmation population")
    for pop in populations:
        key = pop["sha256"]
        submission = admitted.get(key)
        if submission is None or submission["evidence"]["status"] != "ok":
            continue
        timing = plan["arms"][pop["arm"]]["timing"]
        reason = _held_out_admission(pop, submission, timing)
        if reason is not None:
            evidence = population_outcome(pop, "unqualified", reason)
            admitted[key] = dict(submission, evidence=evidence)
    return dict(
        arms={arm: _held_out(row, admitted, plan) for arm, row in plan["arms"].items()},
        comparisons=_review_comparisons(plan["comparisons"], admitted),
    )


def _held_out_admission(pop, submission, timing):
    """Use the same timing admission for precision and spectral equivalence."""
    expected = timing.get("runtime_sha256")
    if expected is not None and submission.get("runtime_sha256") != expected:
        return "held-out adapter runtime configuration changed"
    evidence = submission["evidence"]
    _open(evidence["population"])
    if evidence["moments"]["n"] != sum(row["count"] for row in pop["shards"]):
        raise ValueError("confirmation count differs from the frozen count")
    if _timing_boundary(submission["timing_boundary"]) != timing["timing_boundary"]:
        return "held-out timing boundary changed"
    return None


def _held_out(row, admitted, plan):
    targets, core = plan["options"]["targets"], plan["core"]
    result = {}
    for scenario, forecast in row["scenarios"].items():
        repeats = []
        for pop in row["confirmation"].get(scenario, []):
            submission = admitted.get(pop["sha256"])
            repeats.append(_assess_repeat(pop, submission, core, targets))
        review = dict(forecast=forecast, repeats=repeats)
        if repeats:
            review["resources"] = _observed_resources(repeats, plan["options"]["limits"])
        result[scenario] = review
    return result


def _observed_resources(repeats, limits):
    """Compare admitted warm intervals and peaks with the whole arm budget."""
    seconds = math.fsum(row["elapsed_s"] for row in repeats if "elapsed_s" in row)
    peaks = {
        key: max((row[key] for row in repeats if key in row), default=None)
        for key in ("peak_memory_bytes", "peak_device_bytes")
    }
    complete = all("elapsed_s" in row and peaks.keys() <= row.keys() for row in repeats)
    exceeded = _exceeded(limits, seconds, peaks["peak_memory_bytes"], peaks["peak_device_bytes"])
    return dict(
        status="over-budget" if exceeded else "within-budget" if complete else "incomplete",
        complete=complete,
        elapsed_s=seconds,
        exceeded=exceeded,
        **peaks,
    )


def _assess_repeat(pop, submission, core, targets):
    if submission is None:
        return dict(population=pop["sha256"], status="missing")
    evidence = submission["evidence"]
    if evidence["status"] != "ok":
        return dict(population=pop["sha256"], status=evidence["status"], reason=evidence["reason"])
    elapsed = _positive(submission["elapsed_s"], "held-out seconds")
    peaks = {
        key: _integer(submission[key], key, zero=key == "peak_device_bytes")
        for key in ("peak_memory_bytes", "peak_device_bytes")
        if key in submission
    }
    result = spectral_precision(evidence, core, targets, elapsed_s=elapsed)
    yield_rse = result["metrics"].get("integrated", {}).get("rse")
    return dict(
        population=pop["sha256"],
        elapsed_s=elapsed,
        yield_fom=1.0 / (elapsed * yield_rse**2) if yield_rse else None,
        **peaks,
        **result,
    )
