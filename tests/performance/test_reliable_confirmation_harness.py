"""CPU-only tests of the sealed confirmation runner and its recovery receipts."""

from pathlib import Path

import numpy as np
import pytest

from pyrite._util.hashing import file_sha256
from scripts.reliable_precision.audit import audit
from scripts.reliable_precision.driver import check_reservation, run_campaigns, session
from scripts.reliable_precision.live_confirmation import Interrupted, live_attempt
from scripts.reliable_precision.protocol import declare, read_json, save


class SpectrumWorker:
    def __init__(self, *, stop=None):
        self.stop = stop
        self.scored = []

    @staticmethod
    def stream(offset):
        return dict(entry=f"entry-{offset}", continuation=str(offset))

    def __call__(self, action, **message):
        if action == "streams":
            return [self.stream(offset) for offset in message["offsets"]]
        if action == "setup":
            return {}
        if action == "memory":
            return dict(rss_bytes=1234, cgroup_memory_bytes=5678)
        assert action == "score"
        offset = message["offset"]
        self.scored.append(offset)
        if offset == self.stop:
            raise Interrupted("worker_exit", "forced worker exit")
        directory = Path(message["directory"])
        hashes = {}
        for label, delta in (("full", 0), ("output", 0.1)):
            path = directory / f"{offset}-{label}.npz"
            np.savez(path, E_grid=[1.0, 2.0], spec=[1 + offset % 2 + delta] * 2)
            hashes[label] = file_sha256(path)
        return dict(stream=self.stream(offset), draws=2, sha256=hashes)


@pytest.fixture
def sealed(tmp_path):
    bundle = tmp_path / "bundle"
    policy = dict(
        revision="test",
        tables={"Si": "test"},
        scene="test",
        precision="float64",
        normalization="per incident",
        runtime="test",
        lock_sha256="test",
        seeds={},
        line_grid_sha256={"1": "test"},
        brem_grid_sha256={"1": "test"},
        hkl_sha256={"1": "test"},
    )
    save(bundle / "policy.json", policy)
    save(
        bundle / "reference.json",
        dict(
            process_wall_s=0.2,
            policy=dict(
                source_policy_sha256=file_sha256(bundle / "policy.json"), continuation_seeds={}
            ),
            observations={"yield": {"interval": [1.6, 1.6]}},
        ),
    )
    save(
        bundle / "scales.json",
        dict(observables=["yield"], independent_scales=[100], inputs_sha256="test"),
    )
    save(bundle / "exclusions.json", ["999"])
    save(bundle / "device.json", {"name": "test"})
    save(
        bundle / "config.json",
        dict(
            backend="cuda",
            budget_s=1,
            cap_scale=2,
            coverage=0.95,
            fixture={"factory": "fixture"},
            relative_target=1,
            variance_target=1,
            min_realizations=4,
            max_centered_variance_share=0.9,
            scoring=dict(full={"policy": "full"}, output={"policy": "output"}),
            observables={
                "yield": dict(
                    grid="E_grid", field="spec", band_eV=[1, 2], method="trapezoid", rtol=1e-12
                )
            },
            arms={
                "test-arm": dict(
                    unit="iid_realization",
                    draws=2,
                    looks=[4],
                    warmup_offset=10,
                    campaign_starts=[20, 30, 40],
                )
            },
        ),
    )
    root = tmp_path / "run"
    runtime = {"test": "cpu fixture"}
    seal = declare(SpectrumWorker(), bundle, runtime)
    save(root / "seal.json", seal)
    return root, bundle, runtime, seal


def run(worker, root, bundle, runtime, seal):
    with session(root, seal) as (row, persist):
        check_reservation(worker, root, bundle, runtime)
        run_campaigns(worker, root, seal, row, persist)


def file_bytes(directory):
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def paired_config(bundle):
    config = read_json(bundle / "config.json")
    control = config["arms"]["test-arm"]
    config["arms"]["candidate"] = dict(control, warmup_offset=50, campaign_starts=[60, 70, 80])
    config["confirmation"] = dict(
        alpha_per_bound=0.0125, attainment_floor=0.1, conditional_coverage_floor=0.1
    )
    config["timing_contrast"] = dict(control="test-arm", candidate="candidate")
    return config


def test_paired_order_and_incomplete_contrast_survive_resume(sealed):
    root, bundle, runtime, _ = sealed
    config = paired_config(bundle)
    save(bundle / "config.json", config)
    seal = declare(SpectrumWorker(), bundle, runtime)
    save(root / "seal.json", seal)
    worker = SpectrumWorker(stop=31)
    with pytest.raises(Interrupted):
        run(worker, root, bundle, runtime, seal)
    # Control first in pair 0, candidate first in pair 1. Warm-ups are outside timing.
    assert worker.scored == [10, 50, 20, 21, 22, 23, 60, 61, 62, 63, 70, 71, 72, 73, 30, 31]
    partial = audit(root)["timing_contrast"]
    assert partial["status"] == "unresolved"
    assert partial["faster_arm"] is None
    assert partial["difference_interval_s"] is None

    resumed = SpectrumWorker()
    run(resumed, root, bundle, runtime, seal)
    assert resumed.scored == [10, 50, 30, 31, 32, 33, 40, 41, 42, 43, 80, 81, 82, 83]
    result = audit(root)["timing_contrast"]
    assert result["pairs"] == 3
    assert result["budget_s"] == 2
    assert result["confidence_level"] == 0.95
    assert set(result["mean_time_s"]) == {"test-arm", "candidate"}


@pytest.mark.parametrize("error", ["no_gates", "unequal_counts", "same_arm", "unknown_arm"])
def test_malformed_comparison_cannot_be_sealed(sealed, error):
    _, bundle, runtime, _ = sealed
    config = paired_config(bundle)
    if error == "no_gates":
        del config["confirmation"]
    elif error == "unequal_counts":
        config["arms"]["candidate"]["campaign_starts"].pop()
    elif error == "same_arm":
        config["timing_contrast"]["control"] = "candidate"
    else:
        config["timing_contrast"]["control"] = "unknown"
    save(bundle / "config.json", config)
    with pytest.raises(ValueError, match="timing contrast"):
        declare(SpectrumWorker(), bundle, runtime)


def test_capped_contrast_pairs_ids_charges_failures_and_requires_both_gates():
    from scripts.reliable_precision.timing import timing_contrast

    def arm(times):
        attempts = [
            dict(campaign=str(i), status="success", time_to_reliable_precision_s=value)
            if value is not None
            else dict(campaign=str(i), status="operational_failure")
            for i, value in enumerate(times)
        ]
        return dict(
            confirmation_gates=dict(comparison_eligible=True),
            completion=dict(status="observed", budget_s=10, attempts=attempts),
        )

    plan = dict(control="a", candidate="b", confidence_level=0.95)
    results = {"a": arm([7, 8, 8, None]), "b": arm([1, 2, 3, 3])}
    results["b"]["completion"]["attempts"].reverse()
    report = timing_contrast(plan, results)
    assert report["mean_time_s"] == {"a": 8.25, "b": 2.25}
    assert report["mean_difference_s"] == 6
    # Differences 6, 6, 5, 7, standard error sqrt(1/6), t(.975, 3).
    half = 3.1824463053 / np.sqrt(6)
    assert report["difference_interval_s"] == pytest.approx([6 - half, 6 + half])
    assert report["status"] == "qualified"
    assert report["faster_arm"] == "b"
    assert timing_contrast(plan, {"a": results["b"], "b": results["a"]})["faster_arm"] == "a"

    for eligible in (False, None):
        results["a"]["confirmation_gates"]["comparison_eligible"] = eligible
        unresolved = timing_contrast(plan, results)
        assert unresolved["faster_arm"] is None
        assert unresolved["status"] == "unresolved"
    results["a"] = arm([1, 1, 4, 3])
    assert timing_contrast(plan, results)["faster_arm"] is None
    results["a"] = arm([2, 3, 4, 4])
    constant = timing_contrast(plan, results)
    assert constant["faster_arm"] is None
    assert constant["difference_interval_s"] is None
    results["b"]["completion"]["budget_s"] = 9
    with pytest.raises(ValueError, match="budget"):
        timing_contrast(plan, results)


def test_resume_keeps_completed_attempts_and_restarts_on_reserved_streams(sealed):
    root, bundle, runtime, seal = sealed
    first = SpectrumWorker(stop=31)
    with pytest.raises(Interrupted, match="forced worker exit"):
        run(first, root, bundle, runtime, seal)
    assert first.scored == [10, 20, 21, 22, 23, 30, 31]
    completed = root / "0-test-arm"
    original = file_bytes(completed)
    partial = audit(root)
    assert partial["arms"]["test-arm"]["completion"]["outcome_counts"]["missing"] == 2
    (event,) = partial["interruptions"]
    assert event["classification"] == "worker_exit"
    assert event["campaign"] == "1"
    retained = root / "interruptions" / event["id"]
    assert list(read_json(retained / "acquisition.json")) == ["1"]

    resumed = SpectrumWorker()
    run(resumed, root, bundle, runtime, seal)
    assert resumed.scored == [10, 30, 31, 32, 33, 40, 41, 42, 43]
    assert file_bytes(completed) == original
    assert read_json(root / "seal.json") == seal
    final = audit(root)
    arm = final["arms"]["test-arm"]
    assert final["seal_sha256"] == seal["sha256"]
    assert arm["completion"]["outcome_counts"]["success"] == 3
    assert arm["completion"]["outcome_counts"]["missing"] == 0
    assert {event["status"] for event in final["sessions"]} == {"interrupted", "completed"}
    memory = read_json(root / "1-test-arm" / "memory" / "1.json")
    assert memory["worker"] == {"rss_bytes": 1234, "cgroup_memory_bytes": 5678}
    assert set(memory["driver"]) == {"rss_bytes", "cgroup_memory_bytes"}

    (completed / "acquisition.json").write_bytes(original[Path("acquisition.json")] + b" ")
    refused = SpectrumWorker()
    with pytest.raises(ValueError, match="artifact digest"):
        run(refused, root, bundle, runtime, seal)
    assert refused.scored == []


def test_resume_recovers_unpublished_completion_and_retains_unclean_exit(sealed):
    root, bundle, runtime, seal = sealed
    first = SpectrumWorker(stop=31)
    with pytest.raises(Interrupted):
        run(first, root, bundle, runtime, seal)
    completed = root / "0-test-arm"
    original = file_bytes(completed)
    # Simulate a kill between writing the completion receipt and publishing the directory.
    staged = root / ".inflight" / completed.name / "unpublished"
    completed.rename(staged)
    (event_path,) = (root / "interruptions").glob("*/interruption.json")
    abandoned = root / ".inflight" / "1-test-arm" / event_path.parent.name
    event_path.unlink()
    event_path.parent.rename(abandoned)
    (prior,) = (root / "sessions").glob("*.json")
    save(prior, {**read_json(prior), "status": "running"})
    resumed = SpectrumWorker()
    run(resumed, root, bundle, runtime, seal)
    assert resumed.scored[:2] == [10, 30]
    assert file_bytes(completed) == original
    (event,) = audit(root)["interruptions"]
    assert event["classification"] == "unclean_exit"
    assert (root / "interruptions" / event["id"] / "acquisition.json").is_file()


def test_modified_inputs_cannot_reseal_or_score(sealed):
    root, bundle, runtime, seal = sealed
    config = read_json(bundle / "config.json")
    config["cap_scale"] = 9
    save(bundle / "config.json", config)
    worker = SpectrumWorker()
    with pytest.raises(ValueError, match="digests differ"):
        run(worker, root, bundle, runtime, seal)
    assert worker.scored == []


def test_diagnostic_work_is_outside_the_trial_clock(sealed, tmp_path):
    from scripts.reliable_precision.live_confirmation import LiveArtifacts

    _, _, _, seal = sealed
    contract = seal["contracts"]["test-arm"]
    worker = SpectrumWorker()
    ticks = 0.0

    def clock():
        nonlocal ticks
        ticks += 0.01
        return ticks

    def rpc(action, **message):
        nonlocal ticks
        if action == "memory":
            ticks += 100
        return worker(action, **message)

    staging = tmp_path / "clock"
    staging.mkdir()
    report = live_attempt(
        staging, "0", contract, [20, 21, 22, 23], LiveArtifacts(rpc, contract, "0"), clock=clock
    )
    assert ticks > 400
    assert report["status"] == "success"
    assert report["output"]["elapsed_s"] == pytest.approx(0.07)


def test_archived_22398_decisions_pass_through_live_loop(tmp_path):
    import gzip
    import json

    from scripts.reliable_precision.smoke import replay_tuning_campaign

    fixture = Path(__file__).resolve().parents[1] / "data" / "performance" / "22398-32-99.json.gz"
    with gzip.open(fixture, "rt", encoding="utf-8") as source:
        archive = json.load(source)
    assert len(archive["cases"]) == 12
    for repeat, case in archive["cases"].items():
        replay_tuning_campaign(
            tmp_path / repeat,
            repeat,
            archive["contract"],
            archive["plan"][repeat],
            case["steps"],
            case["expected"],
        )


def test_ordinary_worker_reserves_distinct_current_science_streams():
    from scripts.reliable_precision.worker import source

    arm = {"method": "iid", "unit": "iid_realization", "seed": 18_980_517}
    first, seed, options, weight = source({"Ne": 3}, arm, 1980000)
    assert first["continuation"] == str(seed)
    assert options == {}
    assert weight == 1
    assert first == source({"Ne": 3}, arm, 1980000)[0]
    assert first != source({"Ne": 3}, arm, 1980001)[0]


@pytest.mark.parametrize(("cells", "threshold"), [(4, 1e-8), (8, 1e-8), (8, 1e-9)])
def test_pruning_pair_scores_one_unpruned_transport_and_saves_bound(
    tmp_path, monkeypatch, cells, threshold
):
    from pyrite._util.hashing import canonical_json_digest
    from scripts.reliable_precision import worker
    from scripts.reliable_precision.spectral_readback import check_omission, read_fields

    grid = np.array([100.0, 200.0])
    case = dict(
        Ne=128,
        Ne_brem=128,
        cxr_source="none",
        hkl_list=[],
        E_grid_line=grid,
        E_grid_brem=grid,
        bremsstrahlung_model="bremslib",
    )
    config = dict(
        full={"continuum": "analog"},
        output={
            "continuum": "bremslib-final-continuum-pruning-v1",
            "threshold": threshold,
            "coarsen": [cells, cells],
        },
    )
    digest = {"fixed": canonical_json_digest(grid.tolist())}
    pins = dict(
        line_grid_sha256=digest,
        brem_grid_sha256=digest,
        hkl_sha256={"fixed": canonical_json_digest([])},
    )
    with pytest.raises(ValueError, match="invalid matched"):
        worker.scoring_policy(
            case, {**config, "output": {**config["output"], "coarsen": [16, 16]}}, pins
        )
    policies = worker.scoring_policy(case, config, pins)
    with pytest.raises(ValueError, match="brem_grid"):
        worker.scoring_policy(case, config, {**pins, "brem_grid_sha256": {}})
    with pytest.raises(ValueError, match="unpruned"):
        worker.scoring_policy({**case, "absorption_pruning": {}}, config, pins)
    segments = {"n_missed": 0}
    calls = []

    def transport(request, **kwargs):
        assert "absorption_pruning" not in request
        calls.append("transport")
        return {"segs": segments}

    def score(request, rows):
        assert rows["segs"] is segments
        calls.append("output" if "absorption_pruning" in request else "full")
        return dict.fromkeys(worker.FIELDS, grid)

    monkeypatch.setattr(worker.runner, "_transport_case", transport)
    monkeypatch.setattr(worker.runner, "_spectrum_case", score)
    arm = {"method": "iid", "seed": 1939}
    with pytest.raises(FloatingPointError, match="missing continuum certificate"):
        worker.score(case, policies, arm, 1, tmp_path)
    calls.clear()

    def certified(request, rows, coarsen):
        assert coarsen == (cells, cells)
        assert request["absorption_pruning"]["threshold"] == threshold
        assert "_certificate_cells" not in request
        return score(request, rows), grid * 1e-7

    monkeypatch.setattr(worker, "certified_output", certified)
    row = worker.score(case, policies, arm, 2, tmp_path)
    assert calls == ["transport", "full", "output"]
    full, output = (
        read_fields(tmp_path / f"2-{label}.npz", row["sha256"][label])
        for label in ("full", "output")
    )
    assert "brem_omission_bound" not in full
    np.testing.assert_array_equal(output["brem_omission_bound"], grid * 1e-7)
    check_omission(full, output)
    with pytest.raises(ValueError, match="ordinary"):
        worker.score(case, policies, {**arm, "conditioned": True}, 3, tmp_path)


@pytest.mark.parametrize("failure", ["missing", "nonfinite", "negative", "budget", "score", "axis"])
def test_continuum_readback_fails_closed(failure):
    from scripts.reliable_precision.spectral_readback import check_omission

    full = dict(E_grid_brem=np.array([100.0, 200.0]), brem_wide=np.array([1.0, 0.0]))
    output = {**full, "brem_omission_bound": np.array([1e-6, 1e-16])}
    check_omission(full, output)
    if failure == "missing":
        del output["brem_omission_bound"]
    elif failure == "axis":
        output["E_grid_brem"] = np.array([100.0, 201.0])
    elif failure == "score":
        output["brem_wide"] = np.array([1.0, 1e-5])
    else:
        output["brem_omission_bound"][1] = {
            "nonfinite": np.nan,
            "negative": -1e-16,
            "budget": 2e-15,
        }[failure]
    with pytest.raises(FloatingPointError):
        check_omission(full, output)
