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
