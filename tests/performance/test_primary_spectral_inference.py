"""Direct-array anchors for the forward benchmark's incident-primary statistics."""

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
import pytest

from pyrite.perf._spectral_equivalence import freeze_spectral_comparison, spectral_equivalence
from pyrite.perf._spectral_primary import (
    TOP,
    admit_populations,
    finish_shard,
    freeze_population,
    merge_population,
    population_outcome,
    population_statistics,
    pyrite_seed,
    reduce_block,
    replay_shard,
)
from pyrite.perf._spectral_resources import (
    analyze_spectral_confirmation,
    plan_spectral_resources,
    warm_request_boundary,
)
from pyrite.perf.comparison import spectral_comparison_record
from pyrite.perf.precision import freeze_spectral_core, grouped_scores, spectral_precision

# Correlated emissions, structural zeros, two actual photon energies in the
# first bin and zero-score incident primaries.
EXACT = ("integrated_yield", "integrated_energy_keV", "source", "low", "endpoint")
FINE = ("yield", "energy")
PROJECTIONS = {
    "integrated_yield": dict(fine="yield", bins=[0, 3]),
    "integrated_energy_keV": dict(fine="energy", bins=[0, 3]),
    "low": dict(fine="yield", bins=[0, 2]),
}


def _population(arm, role, namespace, batch_n, *, split=False):
    step = batch_n // 2 if split else batch_n
    shards = [
        dict(id=str(i), batch=str(start // batch_n), stream=str(i), start=start, count=step)
        for i, start in enumerate(range(0, 4 * batch_n, step))
    ]
    return freeze_population(
        scene="scene-with-explicit-endpoint",
        arm=arm,
        role=role,
        namespace=namespace,
        edges_keV=[1, 3, 6, 10],
        exact=EXACT,
        fine=FINE,
        shards=shards,
        projections=PROJECTIONS,
    )


def _scores(n, seed=722, scale=1.0):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.8, n).clip(max=6)
    ids = np.repeat(np.arange(n), counts)
    grouped = grouped_scores(ids, np.ones(ids.size), n)
    fine = np.column_stack([grouped, 2 * grouped, rng.poisson(0.2, n).clip(max=5)]) * scale
    energy = fine * [2.14, 5.03, 9.2]
    exact = dict(source=2 * fine.sum(axis=1) + rng.poisson(0.8, n), endpoint=np.zeros(n))
    return exact, {"yield": fine, "energy": energy}


@pytest.mark.parametrize(
    ("arm", "second_key", "match"),
    [
        ("geant4", 2**31 - 1 - 1_000_000, "Geant4 adapter seed"),
        ("geant4", 1_000_000, "Geant4 adapter seed"),
        ("pyrite", 2**62, "PyRITE primary RNG"),
        ("pyrite", 4354685564936845354, "PyRITE primary RNG"),
        ("pyrite", 2_000_000, "PyRITE primary RNG"),
    ],
)
def test_admission_rejects_colliding_adapter_streams(monkeypatch, arm, second_key, match):
    from pyrite.perf import _spectral_primary

    def population(namespace, role):
        return freeze_population(
            scene="scene",
            arm=arm,
            role=role,
            namespace=namespace,
            edges_keV=[1, 2],
            exact=["total"],
            fine=["count"],
            shards=[dict(id="0", batch="0", stream="0", start=0, count=3)],
        )

    pilot = population("first", "pilot")
    held_out = population("second", "confirmation")
    monkeypatch.setattr(
        _spectral_primary,
        "stream_key",
        lambda namespace, _: 0 if namespace == "first" else second_key,
    )
    if second_key == 4354685564936845354:
        from pyrite.montecarlo.transport.kinematics import stream_keys

        assert stream_keys(0, 3)[2] == stream_keys(second_key, 1)[0]
    with pytest.raises(ValueError, match=match):
        admit_populations(pilot, held_out)


def _evidence(pop, *, seed=722, scale=1.0, chunk=29, executor=None):
    n = sum(row["count"] for row in pop["shards"])
    exact, fine = _scores(n, seed, scale)
    shards = []
    for shard in pop["shards"]:
        start, stop = shard["start"], shard["start"] + shard["count"]
        blocks = []
        for offset in range(start, stop, chunk):
            sl = slice(offset, min(stop, offset + chunk))
            submit = (
                executor.submit if executor else lambda function, *args, **kw: function(*args, **kw)
            )
            blocks.append(
                submit(
                    reduce_block,
                    pop,
                    shard["id"],
                    offset,
                    exact={k: v[sl] for k, v in exact.items()},
                    fine={k: fine[k][sl] for k in FINE},
                )
            )
        results = [job.result() for job in blocks] if executor else blocks
        # Restart a worker from serialized block evidence.
        restored = json.loads(json.dumps(results))
        shards.append(finish_shard(pop, shard["id"], list(reversed(restored))))
    return spectral_comparison_record(pop, shards=list(reversed(shards))), shards


def test_thread_block_distributed_restart_match_direct_primary_arrays():
    serial = _population("pyrite", "pilot", "serial", 400)
    split = _population("pyrite", "pilot", "split", 400, split=True)
    exact, fine = _scores(1600)
    y, energy = fine["yield"], fine["energy"]
    matrix = np.column_stack(
        [y.sum(1), energy.sum(1), exact["source"], y[:, :2].sum(1), exact["endpoint"], y, energy]
    )
    centered = matrix - matrix.mean(0)
    serial_result, _ = _evidence(serial, chunk=400)
    with ThreadPoolExecutor(max_workers=2) as workers:
        threaded, _ = _evidence(split, chunk=23, executor=workers)
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as workers:
        distributed, _ = _evidence(split, chunk=800, executor=workers)
    for ev in (serial_result, threaded, distributed):
        statistics = population_statistics(ev, elapsed_s=2.0)
        assert statistics["n"] == len(matrix)
        np.testing.assert_allclose(statistics["mean"], matrix.mean(0), rtol=1e-13, atol=1e-14)
        for order in range(2, 5):
            np.testing.assert_allclose(
                ev["moments"][f"m{order}"],
                (centered**order).sum(0),
                rtol=2e-13,
                atol=1e-13,
            )
        np.testing.assert_array_equal(ev["moments"]["zeros"], (matrix == 0).sum(0))
        np.testing.assert_array_equal(ev["moments"]["top"], np.sort(matrix, axis=0)[-TOP:])
        np.testing.assert_allclose(
            statistics["covariance_mean"],
            np.cov(matrix[:, :5], rowvar=False) / len(matrix),
            rtol=1e-13,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            [b["mean"] for b in ev["batches"]],
            matrix.reshape(4, 400, -1).mean(1),
            rtol=1e-13,
            atol=1e-14,
        )
        diagnostic = statistics["diagnostics"]["integrated_yield"]
        x = matrix[:, 0]
        d = x - x.mean()
        assert [point[0] for point in ev["vov_prefixes"]] == [800, 1200, 1600]
        prefixes = [x[:end] - x[:end].mean() for end in (800, 1200, 1600)]
        prefix_vov = [(z**4).sum() / (z @ z) ** 2 - 1 / len(z) for z in prefixes]
        slope = np.polyfit(np.log([800, 1200, 1600]), np.log(prefix_vov), 1)[0]
        assert diagnostic["vov_trend_slope"] == pytest.approx(slope, abs=1e-12)
        assert diagnostic["vov"] == pytest.approx((d**4).sum() / (d @ d) ** 2 - 1 / len(x))
        assert diagnostic["shift"] == pytest.approx(
            (d**3).sum() / (2 * (d @ d) * len(x) * x.mean())
        )
        assert diagnostic["effective_count"] == pytest.approx(x.sum() ** 2 / (x @ x))
        assert diagnostic["largest_yield_share"] == pytest.approx(x.max() / x.sum())
        assert diagnostic["fom"] == pytest.approx(len(x) * x.mean() ** 2 / (2 * x.var(ddof=1)))


def test_frozen_shard_admission_rejects_missing_duplicate_and_reused_streams():
    pop = _population("a", "pilot", "same", 20, split=True)
    ev, shards = _evidence(pop, chunk=3)
    with pytest.raises(ValueError, match="missing, duplicate"):
        merge_population(pop, shards[1:])
    with pytest.raises(ValueError, match="missing, duplicate"):
        merge_population(pop, [*shards, shards[0]])
    tampered = dict(shards[0], start=4)
    with pytest.raises(ValueError, match="digest"):
        merge_population(pop, [tampered, *shards[1:]])
    with pytest.raises(ValueError, match="reused"):
        admit_populations(pop, _population("b", "confirmation", "same", 20))
    with pytest.raises(ValueError, match="reused"):
        admit_populations(ev["population"], ev["population"])
    with pytest.raises(ValueError, match="incomplete"):
        finish_shard(pop, "0", [])


def _core(pilots):
    return freeze_spectral_core(
        pilots, yield_field="yield", energy_field="energy", groups=[[0, 2], [2, 3]]
    )


TARGETS = dict(integrated=0.35, spectrum=0.35, core=0.45, energy=0.35)


def test_primary_precision_targets_match_norm_trace_and_merged_batch_variance():
    pilot, _ = _evidence(_population("a", "pilot", "p", 100))
    core = _core([pilot])
    assert core["core"] == [0, 1]
    assert all(v >= 0.95 for v in core["coverage_achieved"][0].values())
    forecast = spectral_precision(pilot, core, TARGETS, pilot_alpha=0.05)
    assert forecast["status"] == "forecast"
    held = spectral_precision(pilot, core, TARGETS)
    _, fine = _scores(400)
    scores = fine["yield"]
    expected = np.linalg.norm(scores.std(0, ddof=1)) / (20 * np.linalg.norm(scores.mean(0)))
    assert held["metrics"]["spectrum"]["rse"] == pytest.approx(expected)
    batch = scores[:, :2].sum(1).reshape(4, 100).mean(1)
    assert held["metrics"]["core:0:2"]["rse"] == pytest.approx(
        batch.std(ddof=1) / (2 * batch.mean())
    )
    assert all(forecast["metrics"][k]["rse"] >= row["rse"] for k, row in held["metrics"].items())


def test_precision_finds_integrated_fields_by_projection_and_refuses_flat_batches():
    # Engine names for the integrated fields; the core group's batch sums are
    # equal up to summation rounding, so their variance bound is degenerate.
    projections = dict(
        escape_yield=dict(fine="yield", bins=[0, 3]), escape_energy=dict(fine="energy", bins=[0, 3])
    )
    pop = freeze_population(
        scene="engine-names",
        arm="geant4",
        role="pilot",
        namespace="flat",
        edges_keV=[1, 3, 6, 10],
        exact=("escape_yield", "escape_energy", "source", "endpoint"),
        fine=FINE,
        shards=[
            dict(id=str(b), batch=str(b), stream=str(b), start=100 * b, count=100) for b in range(4)
        ],
        projections=projections,
    )
    rng = np.random.default_rng(5)
    shards = []
    for b in range(4):
        low = rng.permutation(np.r_[np.full(50, 0.1), np.full(50, 0.7)]) + 0.01 * b
        fine = np.column_stack([low, 0.8 - low, rng.random(100)])
        exact = dict(source=np.ones(100), endpoint=np.zeros(100))
        block = reduce_block(
            pop, str(b), 100 * b, exact=exact, fine={"yield": fine, "energy": 3 * fine}
        )
        shards.append(finish_shard(pop, str(b), [block]))
    pilot = spectral_comparison_record(pop, shards=shards)
    core = _core([pilot])
    assert 0 in core["core"]
    held = spectral_precision(pilot, core, TARGETS)
    assert held["metrics"]["integrated"]["rse"] > 0
    forecast = spectral_precision(pilot, core, TARGETS, pilot_alpha=0.05)
    assert forecast["metrics"]["core:0:2"]["required_n"] is None
    assert forecast["status"] == "unresolved"


def _tests():
    return [
        dict(id="yield", kind="linear", weights={"integrated_yield": 1}, margin=0.22),
        dict(id="cumulative", kind="linear", weights={"low": 1}, margin=0.22),
        dict(id="energy", kind="linear", weights={"integrated_energy_keV": 1}, margin=1.5),
        dict(
            id="survival",
            kind="ratio",
            numerator="integrated_yield",
            denominator="source",
            margin=0.05,
        ),
        dict(id="l1", kind="l1", field="yield", support=[6, 12, 5], margin=1.0),
        dict(id="tv", kind="tv", field="yield", support=[6, 12, 5], margin=0.2),
        dict(id="endpoint", kind="exact-zero", field="endpoint"),
    ]


def test_predeclared_tost_ratio_and_bounded_fine_distances():
    a = _population("a", "confirmation", "held-a", 10000)
    b = _population("b", "confirmation", "held-b", 10000)
    plan = freeze_spectral_comparison(a, b, _tests())
    av, _ = _evidence(a, chunk=10000)
    bv, _ = _evidence(b, seed=723, chunk=10000)
    comparisons = spectral_equivalence(plan, av, bv)
    assert comparisons["endpoint"]["status"] == "exact-zero"
    tiny = dict(_tests()[4], margin=1e-6)
    uncertain = spectral_equivalence(freeze_spectral_comparison(a, b, [tiny]), av, bv)
    assert uncertain["l1"]["status"] == "unresolved"
    assert uncertain["l1"]["interval"][0] == 0
    assert all(row["status"] == "equivalent" for k, row in comparisons.items() if k != "endpoint")
    exact, fine = _scores(40000)
    y, source = fine["yield"].sum(1), exact["source"]
    ratio = y.mean() / source.mean()
    assert comparisons["survival"]["arm_estimates"][0] == pytest.approx(ratio)
    first_var = (y - ratio * source).var(ddof=1) / (len(y) * source.mean() ** 2)
    exact, fine = _scores(40000, 723)
    y, source = fine["yield"].sum(1), exact["source"]
    ratio = y.mean() / source.mean()
    second_var = (y - ratio * source).var(ddof=1) / (len(y) * source.mean() ** 2)
    assert comparisons["survival"]["se"] ** 2 == pytest.approx(first_var + second_var)
    small_bound = [dict(id="l1", kind="l1", field="yield", support=[1, 2, 1], margin=1.0)]
    invalid = freeze_spectral_comparison(a, b, small_bound)
    with pytest.raises(ValueError, match="predeclared support"):
        spectral_equivalence(invalid, av, bv)
    altered, _ = _evidence(b, seed=723, scale=2.0, chunk=10000)
    linear = freeze_spectral_comparison(a, b, _tests()[:3])
    assert spectral_equivalence(linear, av, altered)["yield"]["status"] == "disagreement"
    failed = population_outcome(a, "unsupported", "runtime cannot score this field")
    assert (
        spectral_equivalence(plan, failed, bv)["yield"]["arms"]["left"]["status"] == "unsupported"
    )


def _timing(arm, scale=1):
    return dict(
        timing_boundary=dict(
            start="first shard launch",
            stop="last output close",
            synchronized=True,
            included_phases=["setup", "transport", "scoring", "reduction", "output"],
            excluded_phases=["warmup"],
        ),
        timing_repeats=[
            dict(
                id=f"r{r}",
                status="ok",
                n=500,
                population=_population(arm, "profiling", f"profile-{arm}-{r}", 125),
                elapsed_s=0.5 * scale * r,
                peak_memory_bytes=100,
                peak_device_bytes=0,
            )
            for r in (1, 2)
        ],
        saturation_n=10,
        memory_margin=1.2,
        hardware="cpu",
        runtime="test",
    )


def test_planner_freezes_scenarios_and_keeps_missing_and_failed_repeats():
    a, _ = _evidence(_population("a", "pilot", "pilot-a", 100))
    b, _ = _evidence(_population("b", "pilot", "pilot-b", 100), seed=723)
    options = dict(
        targets=TARGETS,
        fixed_n=400,
        repeats=2,
        batches=4,
        alpha=0.1,
        confirmation_namespace="held",
        limits=dict(
            budget_s=4.0,
            max_n=2000,
            max_host_bytes=200,
            max_device_bytes=0,
        ),
    )
    config = dict(left="a", right="b", scenario="fixed_n", alpha=0.05, tests=_tests()[:1])
    plan = plan_spectral_resources(
        [a, b],
        _core([a, b]),
        options,
        {"a": _timing("a"), "b": _timing("b", 2)},
        [config],
    )
    forecast = plan["arms"]["a"]
    assert forecast["scenarios"]["fixed_n"]["n"] == 400
    assert forecast["scenarios"]["fixed_budget"]["n"] == 500
    assert len(forecast["timing"]["timing_repeats"]) == 2
    assert plan["relative_rates"]["seconds_per_primary_ratio_right_over_left"] == 2
    assert forecast["scenarios"]["equal_precision"]["binding"] in forecast["precision"]["metrics"]
    limited = dict(options, limits=dict(options["limits"], max_host_bytes=100))
    constrained = plan_spectral_resources([a], _core([a]), limited, {"a": _timing("a")})
    assert constrained["arms"]["a"]["scenarios"]["fixed_n"]["status"] == "over-budget"
    assert constrained["arms"]["a"]["confirmation"] == {}
    a_pop, a_fail = forecast["confirmation"]["fixed_n"]
    b_pop = plan["arms"]["b"]["confirmation"]["fixed_n"][0]
    a_ev, _ = _evidence(a_pop, seed=912)
    b_ev, _ = _evidence(b_pop, seed=913)
    boundary = forecast["timing"]["timing_boundary"]
    submissions = [
        dict(evidence=ev, elapsed_s=0.81, timing_boundary=boundary) for ev in (a_ev, b_ev)
    ]
    submissions.append(dict(evidence=population_outcome(a_fail, "failed", "timeout")))
    report = analyze_spectral_confirmation(plan, submissions)
    repeats = report["arms"]["a"]["fixed_n"]["repeats"]
    assert repeats[0]["metrics"]["integrated"]["rse"] > 0
    assert repeats[0]["diagnostics"]["integrated_yield"]["fom"] > 0
    assert repeats[1]["status"] == "failed"
    assert report["arms"]["b"]["fixed_n"]["repeats"][1]["status"] == "missing"
    assert report["comparisons"][0]["repeats"][1]["yield"]["status"] == "missing"
    with pytest.raises(ValueError, match="duplicate"):
        analyze_spectral_confirmation(plan, [*submissions, submissions[0]])


def test_profiling_capacity_counts_per_shard():
    pilot, _ = _evidence(_population("a", "pilot", "pilot-capacity", 100))
    options = dict(
        targets=TARGETS,
        fixed_n=600,
        repeats=1,
        batches=4,
        alpha=0.1,
        confirmation_namespace="held-capacity",
        limits=dict(budget_s=4.0, max_n=2000, max_host_bytes=200, max_device_bytes=0),
    )
    timing = _timing("a")  # 500 primaries per repeat in four 125-primary shards
    plan = plan_spectral_resources([pilot], _core([pilot]), options, {"a": timing})
    arm = plan["arms"]["a"]
    assert arm["timing"]["capacity"] == 125
    assert arm["scenarios"]["fixed_budget"]["n"] == 500
    assert arm["scenarios"]["fixed_n"]["status"] == "over-budget"
    timing["saturation_n"] = 126
    with pytest.raises(ValueError, match="shard below"):
        plan_spectral_resources([pilot], _core([pilot]), options, {"a": timing})


def test_split_confirmation_batches_keep_primary_counts_and_independent_batches():
    pilot, _ = _evidence(_population("a", "pilot", "pilot-split", 100))
    core = _core([pilot])
    timing = dict(_timing("a"), saturation_n=75)
    options = dict(
        targets=TARGETS,
        fixed_n=604,
        repeats=2,
        batches=4,
        alpha=0.1,
        confirmation_namespace="held-split",
        limits=dict(budget_s=3.0, max_n=604, max_host_bytes=200, max_device_bytes=0),
    )
    baseline = plan_spectral_resources([pilot], core, options, {"a": timing})["arms"]["a"]
    assert baseline["scenarios"]["fixed_budget"]["n"] == 500
    assert baseline["scenarios"]["fixed_n"]["status"] == "over-budget"
    options["allow_multi_shard_batches"] = True
    plan = plan_spectral_resources([pilot], core, options, {"a": timing})
    arm = plan["arms"]["a"]
    assert arm["scenarios"]["fixed_budget"]["n"] == 604
    assert arm["scenarios"]["fixed_n"]["seconds_per_repeat"] == pytest.approx(1.208)
    pop = arm["confirmation"]["fixed_n"][0]
    assert [row["count"] for row in pop["shards"]] == [76, 75] * 4
    assert [row["batch"] for row in pop["shards"]] == [f"batch-{i // 2}" for i in range(8)]
    assert len({row["stream"] for row in pop["shards"]}) == 8
    evidence, _ = _evidence(pop, seed=621)
    assert [batch["n"] for batch in evidence["batches"]] == [151] * 4
    report = analyze_spectral_confirmation(
        plan, [dict(evidence=evidence, elapsed_s=1.2, timing_boundary=timing["timing_boundary"])]
    )
    held_out = report["arms"]["a"]["fixed_n"]["repeats"][0]
    assert held_out["n"] == 604 and held_out["elapsed_s"] == 1.2

    # A 151-primary batch cannot be split into saturated shards if the
    # minimum is 80. Stay below the fixed budget or reject the fixed count.
    timing["saturation_n"] = 80
    gap = plan_spectral_resources([pilot], core, options, {"a": timing})["arms"]["a"]
    assert gap["scenarios"]["fixed_budget"]["n"] == 500
    assert gap["scenarios"]["fixed_n"]["status"] == "unqualified"
    assert "fixed_n" not in gap["confirmation"]
    assert gap["confirmation"]["fixed_budget"] == baseline["confirmation"]["fixed_budget"]

    # Tune this synthetic fixture's targets to a raw forecast of 602.
    metrics = arm["precision"]["metrics"].values()
    ratio = max(row["variance_coefficient"] / row["target"] ** 2 for row in metrics)
    scale = (ratio / 601.5) ** 0.5
    options["targets"] = {name: target * scale for name, target in TARGETS.items()}
    options["limits"]["max_n"] = 640
    rounded = plan_spectral_resources([pilot], core, options, {"a": timing})["arms"]["a"]
    forecast = rounded["scenarios"]["equal_precision"]
    assert max(row["required_n"] for row in rounded["precision"]["metrics"].values()) == 602
    assert forecast["status"] == "planned" and forecast["n"] == 640
    assert all(
        shard["count"] == 80 for shard in rounded["confirmation"]["equal_precision"][0]["shards"]
    )
    uncapped = dict(options, limits=dict(options["limits"], max_n=None))
    row = plan_spectral_resources([pilot], core, uncapped, {"a": timing})["arms"]["a"]
    assert row["scenarios"]["equal_precision"] == forecast
    assert row["scenarios"]["fixed_budget"]["n"] == 748

    for cap in (
        dict(max_n=639),
        dict(max_n=None, budget_s=2.55),
        dict(max_host_bytes=119),
    ):
        limited = dict(options, limits=dict(options["limits"], **cap))
        row = plan_spectral_resources([pilot], core, limited, {"a": timing})["arms"]["a"]
        assert row["scenarios"]["equal_precision"]["status"] == "over-budget"
        assert "equal_precision" not in row["confirmation"]


def test_planner_keeps_pilot_and_rates_without_a_qualified_timing_model():
    pilots = [_evidence(_population(arm, "pilot", f"pilot-{arm}", 100))[0] for arm in ("a", "b")]
    options = dict(
        targets=TARGETS,
        fixed_n=400,
        repeats=1,
        batches=4,
        alpha=0.1,
        confirmation_namespace="held-unsaturated",
        limits=dict(budget_s=4.0, max_n=2000, max_host_bytes=200, max_device_bytes=0),
        allow_multi_shard_batches=True,
    )
    timing = dict(_timing("a"), saturation_n=None)
    core = _core(pilots)
    plan = plan_spectral_resources(pilots, core, options, {"a": timing})
    a, b = (plan["arms"][arm] for arm in ("a", "b"))
    assert a["timing"]["status"] == "unqualified"
    assert a["timing"]["rates_s_per_primary"] == [0.001, 0.002]
    assert a["timing"]["max_observed_shard_n"] == 125
    assert a["timing"]["host_bytes"] == 120
    assert "seconds_per_primary" not in a["timing"]
    assert b["timing"]["status"] == "missing"
    assert plan["relative_rates"]["status"] == "unqualified"
    for arm, pilot in zip((a, b), pilots, strict=True):
        assert arm["precision"] == spectral_precision(pilot, core, TARGETS, pilot_alpha=0.1)
        assert arm["scenarios"]["equal_precision"]["status"] == arm["timing"]["status"]
        assert arm["confirmation"] == {}


def test_adapters_share_a_warm_request_without_sharing_endpoint_labels():
    arms = ("geant4", "pyrite")
    pilots = [_evidence(_population(arm, "pilot", f"pilot-warm-{arm}", 100))[0] for arm in arms]
    options = dict(
        targets=TARGETS,
        fixed_n=400,
        repeats=1,
        batches=4,
        alpha=0.1,
        confirmation_namespace="held-warm",
        limits=dict(budget_s=4.0, max_n=2000, max_host_bytes=200, max_device_bytes=0),
    )
    timings = {
        arm: dict(_timing(arm, scale), timing_boundary=warm_request_boundary(arm))
        for scale, arm in enumerate(arms, start=1)
    }
    for arm, timing in timings.items():
        for run in timing["timing_repeats"]:
            run["timing_boundary"] = warm_request_boundary(arm)
            run["runtime_sha256"] = "1" * 64
    core = _core(pilots)
    comparison = dict(
        scenario="fixed_n", left="geant4", right="pyrite", alpha=0.05, tests=_tests()[-1:]
    )
    plan = plan_spectral_resources(pilots, core, options, timings, [comparison])
    assert plan["relative_rates"]["seconds_per_primary_ratio_right_over_left"] == 2
    row = plan["arms"]["pyrite"]
    population = row["confirmation"]["fixed_n"][0]
    evidence, _ = _evidence(population)
    submission = dict(
        evidence=evidence,
        elapsed_s=1,
        timing_boundary=warm_request_boundary("geant4"),
        runtime_sha256="1" * 64,
    )
    left_pop = plan["arms"]["geant4"]["confirmation"]["fixed_n"][0]
    left_evidence, _ = _evidence(left_pop)
    submissions = [dict(submission, evidence=left_evidence), submission]
    report = analyze_spectral_confirmation(plan, submissions)
    repeat = report["arms"]["pyrite"]["fixed_n"]["repeats"][0]
    assert repeat["status"] == "unqualified"
    assert repeat["reason"] == "held-out timing boundary changed"
    result = report["comparisons"][0]["repeats"][0]["endpoint"]
    assert result["status"] == "unqualified"
    assert result["arms"]["right"]["reason"] == repeat["reason"]
    submission["timing_boundary"] = warm_request_boundary("pyrite")
    for identity in (None, "2" * 64):
        submission["runtime_sha256"] = identity
        report = analyze_spectral_confirmation(plan, submissions)
        repeat = report["arms"]["pyrite"]["fixed_n"]["repeats"][0]
        assert repeat["status"] == "unqualified"
        assert repeat["reason"] == "held-out adapter runtime configuration changed"
        result = report["comparisons"][0]["repeats"][0]["endpoint"]
        assert result["status"] == "unqualified"
        assert result["arms"]["right"]["reason"] == repeat["reason"]
    submission["runtime_sha256"] = "1" * 64
    report = analyze_spectral_confirmation(plan, submissions)
    assert report["arms"]["pyrite"]["fixed_n"]["repeats"][0]["elapsed_s"] == 1
    assert report["comparisons"][0]["repeats"][0]["endpoint"]["status"] == "exact-zero"

    run = timings["pyrite"]["timing_repeats"][0]
    for identity in (None, "2" * 64):
        run["runtime_sha256"] = identity
        with pytest.raises(ValueError, match="profiling repeats changed adapter runtime"):
            plan_spectral_resources(pilots, core, options, timings)
    run["runtime_sha256"] = "1" * 64
    run["timing_boundary"] = warm_request_boundary("geant4")
    with pytest.raises(ValueError, match="profiling repeat changed"):
        plan_spectral_resources(pilots, core, options, timings)
    timings["pyrite"]["timing_boundary"]["stop"] = "after serialization"
    with pytest.raises(ValueError, match="measured interval"):
        plan_spectral_resources(pilots, core, options, timings)


def test_spectral_scripts_plan_and_analyze_without_legacy_inputs(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    pilot, _ = _evidence(_population("a", "pilot", "cli-pilot", 100))
    pilot_path = tmp_path / "pilot.json"
    pilot_path.write_text(json.dumps(pilot))
    options = dict(
        targets=TARGETS,
        fixed_n=400,
        repeats=1,
        batches=4,
        alpha=0.1,
        confirmation_namespace="cli-held",
        limits=dict(budget_s=3.0, max_n=2000, max_host_bytes=200, max_device_bytes=0),
    )
    spec = dict(
        core=dict(yield_field="yield", energy_field="energy", groups=[[0, 2], [2, 3]]),
        options=options,
        timings={"a": _timing("a")},
    )
    scripts = Path(__file__).resolve().parents[2] / "checks" / "geant4_performance"
    spec_path, plan_path, report_path = (
        tmp_path / f"{name}.json" for name in ("spec", "plan", "report")
    )
    spec_path.write_text(json.dumps(spec))
    subprocess.run(
        [
            sys.executable,
            scripts / "precision_plan.py",
            "--spectral",
            spec_path,
            pilot_path,
            "--output",
            plan_path,
        ],
        check=True,
    )
    pop = json.loads(plan_path.read_text())["arms"]["a"]["confirmation"]["fixed_n"][0]
    held, _ = _evidence(pop, seed=621)
    held_path = tmp_path / "held.json"
    held_path.write_text(
        json.dumps(
            dict(
                evidence=held,
                elapsed_s=0.9,
                timing_boundary=spec["timings"]["a"]["timing_boundary"],
            )
        )
    )
    subprocess.run(
        [
            sys.executable,
            scripts / "analyze.py",
            "--spectral",
            "--plan",
            plan_path,
            held_path,
            "--output",
            report_path,
        ],
        check=True,
    )
    out = json.loads(report_path.read_text())["arms"]["a"]["fixed_n"]["repeats"][0]
    assert out["n"] == 400 and out["status"] == "met"

    # A profiling repeat cannot reuse a pilot's underlying declared stream.
    reused = _population("a", "profiling", "cli-pilot", 100)
    run = spec["timings"]["a"]["timing_repeats"][0]
    run.update(population=reused, n=400)
    with pytest.raises(ValueError, match="reused"):
        plan_spectral_resources([pilot], _core([pilot]), options, spec["timings"])


@pytest.mark.parametrize(
    ("arm", "role", "engine"),
    [
        ("geant4", "profiling", "geant4"),
        ("pyrite", "confirmation", "pyrite-cuda"),
        ("pyrite", "confirmation", "pyrite-cpu"),
    ],
)
def test_assemble_spectral_adapter_records(tmp_path, arm, role, engine):
    import subprocess
    import sys
    from pathlib import Path

    from pyrite._util.hashing import file_sha256
    from pyrite.perf._spectral_primary import geant4_seed

    pop = _population(arm, role, f"assemble-{arm}", 8)
    expected, shards = _evidence(pop)
    population_path = tmp_path / "population.json"
    population_path.write_text(json.dumps(pop))
    paths = []
    for i, (declared, evidence) in enumerate(zip(pop["shards"], shards, strict=True)):
        artifact = tmp_path / f"{i}.primary.json"
        artifact.write_text(json.dumps(evidence))
        path = tmp_path / f"{i}.json"
        record = dict(
            engine=engine,
            purpose=role,
            primary_evidence=dict(
                path=artifact.name,
                population_sha256=pop["sha256"],
                shard=declared["id"],
                namespace=pop["namespace"],
                sha256=file_sha256(artifact),
            ),
            timing_boundary=warm_request_boundary(arm),
            warmup_histories=2,
            timings_s=dict(warm_request=i + 1),
        )
        key = pop["namespace"], declared["stream"]
        if arm == "geant4":
            record.update(
                schema="pyrite.geant4-performance.spectral-shard.v1",
                request_sha256=pop["scene"],
                shard=dict(
                    first_primary=declared["start"],
                    histories=declared["count"],
                    seed=geant4_seed(*key),
                ),
                executable_sha256="exe",
                threads=8,
                source_cotally=False,
                memory=dict(peak_rss_kib=101 + i),
            )
        else:
            record.update(
                schema="pyrite.geant4-performance.forward-sample.v1",
                forward_request=dict(request_sha256=pop["scene"]),
                histories=declared["count"],
                seed=pyrite_seed(*key),
                device="CUDA",
                controls={},
                table_audit={},
                forward_pool="clear",
                cone_scoring={},
                peak_rss_kib=101 + i,
                vram_telemetry=dict(peak_device_used_bytes=2048)
                if engine == "pyrite-cuda"
                else None,
            )
        path.write_text(json.dumps(record))
        paths.append(path)
    script = Path(__file__).resolve().parents[2] / "checks/geant4_performance/precision_plan.py"
    command = [sys.executable, script, "--assemble-spectral", population_path, *reversed(paths)]
    result = json.loads(subprocess.check_output(command))
    assert result["elapsed_s"] == 10
    assert result["peak_memory_bytes"] == 104 * 1024
    assert result["timing_boundary"] == warm_request_boundary(arm)
    assert len(result["runtime_sha256"]) == 64
    if role == "profiling":
        assert result["status"] == "ok" and result["n"] == 32 and result["population"] == pop
        assert result["peak_device_bytes"] == 0
    else:
        assert result["evidence"] == expected
        assert result["peak_device_bytes"] == (2048 if engine == "pyrite-cuda" else 0)
        record["engine"] = "pyrite-cpu" if engine == "pyrite-cuda" else "pyrite-cuda"
        paths[-1].write_text(json.dumps(record))
        mixed = subprocess.run(command, capture_output=True, text=True, check=False)
        assert mixed.returncode == 2
        assert "spectral population has mixed adapters" in mixed.stderr
        record["engine"] = engine
    record["runtime_provenance"] = {"deployment": "new"}
    paths[-1].write_text(json.dumps(record))
    inconsistent = subprocess.run(command, capture_output=True, text=True, check=False)
    assert inconsistent.returncode == 2
    assert "warm shards changed adapter runtime configuration" in inconsistent.stderr
    del record["runtime_provenance"]
    record["threads" if arm == "geant4" else "forward_pool"] = 16 if arm == "geant4" else "keep"
    paths[-1].write_text(json.dumps(record))
    inconsistent = subprocess.run(command, capture_output=True, text=True, check=False)
    assert inconsistent.returncode == 2
    assert "warm shards changed adapter runtime configuration" in inconsistent.stderr
    artifact.write_text(artifact.read_text() + "\n")
    corrupted = subprocess.run(command, capture_output=True, text=True, check=False)
    assert corrupted.returncode == 2
    assert "primary evidence file digest differs" in corrupted.stderr


def test_pyrite_replay_shards_match_direct_reduction_and_refuse_drift():
    """#1664 replay arrays (counts, eV sums) seal as the shared keV fine fields."""
    edges = [1.0, 3.0, 6.0, 10.0]
    layout = dict(
        scene="forward-request",
        arm="pyrite",
        role="pilot",
        namespace="pyrite-pilot",
        edges_keV=edges,
        exact=["escape_yield", "escape_energy", "escape_low"],
        fine=["escape_count", "escape_energy_keV"],
        projections={
            "escape_yield": dict(fine="escape_count", bins=[0, 3]),
            "escape_energy": dict(fine="escape_energy_keV", bins=[0, 3]),
            "escape_low": dict(fine="escape_count", bins=[0, 2]),
        },
        shards=[
            dict(id=f"b{i}", batch=f"b{i}", stream=f"s{i}", start=300 * i, count=300)
            for i in range(3)
        ],
    )
    population = freeze_population(**layout)
    eV = [1e3 * edge for edge in edges]
    rng = np.random.default_rng(1664)
    records, direct = [], []
    for i in range(3):
        _, fine = _scores(300, seed=900 + i)
        photons = fine["yield"]
        energy_eV = photons * rng.uniform(1e3, 1e4, photons.shape)
        scores = dict(
            primary_ids=np.arange(300),
            escape_photons=photons,
            escape_energy_eV=energy_eV,
            source_photons=np.zeros_like(photons),
        )
        seed = pyrite_seed("pyrite-pilot", f"s{i}")
        assert 0 <= seed < 2**62
        records.append(
            replay_shard(population, f"b{i}", scores, bin_edges_eV=eV, seed=seed, block=37)
        )
        block = reduce_block(
            population,
            f"b{i}",
            300 * i,
            exact={},
            fine=dict(escape_count=photons, escape_energy_keV=energy_eV * 1e-3),
        )
        direct.append(finish_shard(population, f"b{i}", [block]))
    left = population_statistics(merge_population(population, records))
    right = population_statistics(merge_population(population, direct))
    for key in ("mean", "covariance_mean", "variance_mean"):
        np.testing.assert_allclose(left[key], right[key], rtol=1e-10, atol=1e-15)

    good = dict(primary_ids=np.arange(300), escape_photons=photons, escape_energy_eV=energy_eV)
    seed = pyrite_seed("pyrite-pilot", "s0")
    with pytest.raises(ValueError, match="frozen stream's seed"):
        replay_shard(population, "b0", good, bin_edges_eV=eV, seed=seed + 1)
    with pytest.raises(ValueError, match="edges"):
        replay_shard(population, "b0", good, bin_edges_eV=[e * 1.001 for e in eV], seed=seed)
    shifted = dict(good, primary_ids=np.arange(1, 301))
    with pytest.raises(ValueError, match="primaries in order"):
        replay_shard(population, "b0", shifted, bin_edges_eV=eV, seed=seed)
    source_only = dict(primary_ids=np.arange(300), source_photons=photons)
    with pytest.raises(ValueError, match="not in this PyRITE replay"):
        replay_shard(population, "b0", source_only, bin_edges_eV=eV, seed=seed)
    projections = dict(escape_yield=layout["projections"]["escape_yield"])
    aggregate = freeze_population(
        **dict(layout, exact=["transmitted", "escape_yield"], projections=projections)
    )
    with pytest.raises(ValueError, match="projections"):
        replay_shard(
            aggregate,
            "b0",
            good,
            bin_edges_eV=eV,
            seed=pyrite_seed("pyrite-pilot", "s0"),
        )


def test_spectral_plan_binds_profile_layout_and_audits_actual_repeat_budget():
    pilot, _ = _evidence(_population("a", "pilot", "variance", 100))
    options = dict(
        targets=TARGETS,
        fixed_n=400,
        repeats=2,
        batches=4,
        alpha=0.1,
        confirmation_namespace="held-limits",
        limits=dict(budget_s=2.0, max_n=None, max_host_bytes=200, max_device_bytes=0),
    )
    core = _core([pilot])
    timing = _timing("a")
    run = timing["timing_repeats"][0]
    pop = run["population"]
    run["population"] = freeze_population(
        **{
            key: pop[key]
            for key in (
                "scene",
                "arm",
                "namespace",
                "role",
                "exact",
                "fine",
                "shards",
                "projections",
            )
        },
        edges_keV=[1, 2, 6, 10],
    )
    with pytest.raises(ValueError, match="matching profiling"):
        plan_spectral_resources([pilot], core, options, {"a": timing})

    plan = plan_spectral_resources([pilot], core, options, {"a": _timing("a")})
    arm = plan["arms"]["a"]
    forecast = arm["scenarios"]["fixed_n"]
    assert forecast["total_n"] == 800
    assert forecast["total_shards"] == 8
    assert forecast["total_s"] == pytest.approx(1.6)
    assert forecast["budget_s_per_primary"] == pytest.approx(2.0 / 800)
    submissions = [
        dict(
            evidence=_evidence(pop, seed=910 + i)[0],
            timing_boundary=timing["timing_boundary"],
            elapsed_s=1.0,
            peak_memory_bytes=200,
            peak_device_bytes=0,
        )
        for i, pop in enumerate(arm["confirmation"]["fixed_n"])
    ]

    def result():
        return analyze_spectral_confirmation(plan, submissions)["arms"]["a"]["fixed_n"]

    assert result()["resources"]["status"] == "within-budget"
    del submissions[0]["peak_memory_bytes"]
    assert result()["resources"]["status"] == "incomplete"
    submissions[0].update(elapsed_s=1.1, peak_memory_bytes=201, peak_device_bytes=1)
    observed = result()
    assert observed["resources"]["exceeded"] == ["budget_s", "max_host_bytes", "max_device_bytes"]
    assert observed["resources"]["status"] == "over-budget"
    assert observed["resources"]["elapsed_s"] == pytest.approx(2.1)
    assert observed["repeats"][0]["peak_memory_bytes"] == 201
    assert observed["repeats"][0]["metrics"]["integrated"]["rse"] > 0
    submissions.pop()
    assert result()["resources"]["exceeded"] == ["max_host_bytes", "max_device_bytes"]
    assert result()["repeats"][1]["status"] == "missing"
