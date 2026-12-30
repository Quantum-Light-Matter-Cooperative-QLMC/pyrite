"""Dask history shards: exact join across process workers, per-shard resume (#1387)."""

import json
import os
from dataclasses import replace
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.detectors import EnergyBins
from pyrite.execution import CaseArtifactStore, DaskConfig, RetryPolicy
from pyrite.execution.dask import single_native_thread
from pyrite.execution.dask_shards import ShardedDaskExecutor
from pyrite.execution.shards import HistoryShardStore, ShardPolicy, shard_content_key
from pyrite.montecarlo import runner
from pyrite.montecarlo.realization import TransportRealization, bind_realization
from pyrite.montecarlo.runner.history_shards import (
    run_case_from_shards,
    shard_ranges,
    transport_history_shard,
)
from pyrite.montecarlo.runner.scheduling import _UNTIMED_OUTPUT_KEYS
from tests.helpers.backend import ON_DEVICE
from tests.helpers.runner import spread_replay_case

KEY = "c" * 64


def _case(*, material="hopg", n_families=None, energy_bins=None):
    # The native and mixed-device checks keep the original sample.
    case = spread_replay_case(
        11,
        6,
        material=material,
        n_families=n_families,
        energy_bins=EnergyBins() if energy_bins is None else energy_bins,
        thickness_ang=1e4,
    )
    return bind_realization(case, TransportRealization())


def _replay_case():
    return bind_realization(spread_replay_case(11, 6), TransportRealization())


def _assert_identical(got, ref, path=""):
    assert set(got) == set(ref)
    for key, value in ref.items():
        where = f"{path}.{key}"
        if where in {".line_grid_diagnostic.cache", ".line_grid_resolved.cache"}:
            # Separate worker processes need not have the same cache warmth.
            assert got[key] in {"hit", "miss"}
            continue
        if where == "._shard_scoring.grid_pass":
            # Whether the plan read the shards or hit the speed cache (#1395).
            assert got[key] is None or isinstance(got[key], dict)
            continue
        if isinstance(value, dict):
            _assert_identical(got[key], value, where)
        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(got[key], value, err_msg=where)
        elif isinstance(value, int | float | str | bool):
            assert got[key] == value, where


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    distributed = pytest.importorskip("distributed")
    # Process workers start before the per-test cache override and outlive it.
    worker_cache = tmp_path_factory.mktemp("dask-worker-cache")
    with (
        distributed.LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
            memory_limit="2GiB",
            env={"PYRITE_CACHE_DIR": str(worker_cache)},
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        client.wait_for_workers(2, timeout=60)
        yield client


def _executor(root, client, **policy):
    return ShardedDaskExecutor(
        CaseArtifactStore(root),
        lambda case: KEY,
        config=DaskConfig(),
        retry_policy=RetryPolicy(max_attempts=2),
        client=client,
        sharding=ShardPolicy(**policy),
    )


def _ferrite_rng_shard(case, span, site):
    import numba

    from pyrite._native_cpu import load_rng_cpu

    calls = []
    with pytest.MonkeyPatch.context() as patch, single_native_thread():
        patch.setenv("PYRITE_FERRITE_RNG", "1")
        native = load_rng_cpu()
        compiled = import_module("_pyrite_ferrite._pyrite_ferrite")
        spec = compiled.__spec__
        assert isinstance(spec.loader, ExtensionFileLoader)
        assert Path(spec.origin).resolve().is_relative_to(site)
        stream_keys = native.stream_keys

        def record(seed, count, start):
            calls.append((start, count, numba.get_num_threads()))
            return stream_keys(seed, count, start)

        patch.setattr(native, "stream_keys", record)
        rows = transport_history_shard(case, *span)
    return os.getpid(), calls, rows


@pytest.mark.slow
@pytest.mark.skipif(
    ON_DEVICE or "PYRITE_TEST_FERRITE_DASK_SITE" not in os.environ,
    reason="requires an explicitly staged Ferrite wheel and CPU backend",
)
def test_installed_ferrite_rng_replays_across_dask_history_workers(client, monkeypatch):
    site = Path(os.environ["PYRITE_TEST_FERRITE_DASK_SITE"]).resolve()
    # Use released free-atom tables and bound scoring independently of the
    # material's automatic reflection and grid selection.
    case = _case(
        material="mos2",
        n_families=2,
        energy_bins=EnergyBins(
            cxr=np.linspace(500.0, 8000.0, 96), brem=np.linspace(500.0, 30000.0, 64)
        ),
    )
    ranges = shard_ranges(case, 6)
    workers = sorted(client.scheduler_info()["workers"])

    # Submit the later range first and join in history order.
    jobs = [
        client.submit(_ferrite_rng_shard, case, span, site, workers=[worker], pure=False)
        for span, worker in reversed(list(zip(ranges, workers, strict=True)))
    ]
    histories = client.gather(jobs)[::-1]
    assert len({pid for pid, _, _ in histories}) == 2
    for (start, stop), (pid, calls, _) in zip(ranges, histories, strict=True):
        assert pid != os.getpid()
        assert set(calls) == {(start, stop - start, 1)}

    replay_pid, replay_calls, replay_rows = client.submit(
        _ferrite_rng_shard, case, ranges[0], site, workers=[workers[1]], pure=False
    ).result()
    assert replay_pid == histories[1][0]
    assert set(replay_calls) == set(histories[0][1])
    _assert_identical(replay_rows, histories[0][2])

    monkeypatch.setenv("PYRITE_FERRITE_RNG", "1")
    reference = runner.run_case(case, transport_core="per-electron")
    for key in _UNTIMED_OUTPUT_KEYS:
        reference.pop(key, None)
    joined = run_case_from_shards(case, [rows for _, _, rows in histories])
    _assert_identical(joined, reference)


def _observe_native_shard(run_dir, shard_index, site):
    import numba

    from pyrite._native_cpu import load_native_cpu
    from pyrite.execution.dask_shards import _worker_run_shard

    compiled = import_module("_pyrite_ferrite._pyrite_ferrite")
    spec = compiled.__spec__
    assert isinstance(spec.loader, ExtensionFileLoader)
    assert Path(spec.origin).resolve().is_relative_to(site)
    native = load_native_cpu(force=True)
    batch = native.transport_electron_batch
    calls = []

    def record(launch, *args):
        calls.append(numba.get_num_threads())
        return batch(launch, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("PYRITE_FERRITE_TRANSPORT", raising=False)
        patch.setattr(native, "transport_electron_batch", record)
        _worker_run_shard(run_dir, 0, shard_index)
    return os.getpid(), calls


def _ferrite_case():
    case = dict(
        _case(
            n_families=2,
            energy_bins=EnergyBins(
                cxr=np.linspace(500.0, 8000.0, 96), brem=np.linspace(500.0, 30000.0, 64)
            ),
        )
    )
    case.pop("transport_realization")
    return case


def test_staged_ferrite_transport_has_distinct_artifact_identity(tmp_path, monkeypatch):
    from pyrite.campaign.profiles import case_content_key
    from pyrite.execution.dask_shards import _stage, _staged

    case = _ferrite_case()
    store = CaseArtifactStore(tmp_path)
    policy = ShardPolicy(shard_electrons=6)
    monkeypatch.delenv("PYRITE_FERRITE_DASK_TRANSPORT", raising=False)
    ordinary = ShardedDaskExecutor(store, case_content_key, sharding=policy)
    monkeypatch.setenv("PYRITE_FERRITE_DASK_TRANSPORT", "1")
    ferrite = ShardedDaskExecutor(store, case_content_key, sharding=policy)
    monkeypatch.delenv("PYRITE_FERRITE_DASK_TRANSPORT")
    plans = []
    for executor in (ordinary, ferrite):
        marked = bind_realization(case, executor.transport_realization)
        run_dir, _ = _stage(executor, [marked], [case_content_key(marked)])
        plan, entry = _staged(str(run_dir), 0)
        assert plan["transport_realization"] == dict(executor.transport_realization)
        plans.append(entry)
    baseline, native = plans
    assert baseline["content_key"] != native["content_key"]
    assert set(baseline["shard_keys"]).isdisjoint(native["shard_keys"])


@pytest.mark.slow
@pytest.mark.skipif(
    ON_DEVICE or "PYRITE_TEST_FERRITE_DASK_SITE" not in os.environ,
    reason="requires an explicitly staged Ferrite wheel and CPU backend",
)
def test_installed_ferrite_producer_replays_across_dask_history_workers(
    tmp_path, client, monkeypatch
):
    from pyrite.campaign.profiles import case_content_key
    from pyrite.execution.dask_shards import _stage

    case = _ferrite_case()
    site = Path(os.environ["PYRITE_TEST_FERRITE_DASK_SITE"]).resolve()
    monkeypatch.setenv("PYRITE_FERRITE_DASK_TRANSPORT", "1")
    with single_native_thread():
        executor = ShardedDaskExecutor(
            CaseArtifactStore(tmp_path),
            case_content_key,
            client=client,
            sharding=ShardPolicy(shard_electrons=6, keep_shards=True),
        )
        marked = bind_realization(case, executor.transport_realization)
        key = case_content_key(marked)
        run_dir, (entry,) = _stage(executor, [marked], [key])
        workers = sorted(client.scheduler_info()["workers"])
        shards = HistoryShardStore(tmp_path)
        first_key, second_key = entry["shard_keys"]

        # Publish the later range first, then replay the earlier range on the
        # other process after its original artifact is removed.
        def submit(index, worker):
            return client.submit(
                _observe_native_shard, str(run_dir), index, site, workers=[worker], pure=False
            ).result()

        second_pid, second_calls = submit(1, workers[1])
        first_pid, first_calls = submit(0, workers[0])
        assert len({first_pid, second_pid, os.getpid()}) == 3
        original = shards.reference("hopg", first_key)
        assert original is not None
        original_rows = shards.load(original, expected_content_key=first_key)
        assert original_rows["Ne"] == 6
        assert np.all((0 <= original_rows["electron_id"]) & (original_rows["electron_id"] < 6))
        shards.remove(original)
        replay_pid, replay_calls = submit(0, workers[1])
        replay = shards.reference("hopg", first_key)
        assert replay is not None
        assert replay_pid == second_pid
        assert all(set(calls) == {1} for calls in (first_calls, second_calls, replay_calls))
        _assert_identical(shards.load(replay, expected_content_key=first_key), original_rows)

        second_path = shards.path_for("hopg", second_key)
        stamp = _stamp(second_path)
        (output,) = executor.execute([case])
        assert _stamp(second_path) == stamp
        reference = runner.run_case(marked)
        for name in _UNTIMED_OUTPUT_KEYS:
            reference.pop(name, None)
        _assert_identical(executor.store.load(output), reference)


@pytest.mark.slow
def test_sharded_dask_case_equals_the_single_run_and_resumes(tmp_path, client):
    case = _replay_case()
    ref = runner.run_case(case, transport_core="per-electron")
    for key in _UNTIMED_OUTPUT_KEYS:
        ref.pop(key, None)

    # An interrupted earlier run published two of the three shards (11 = 4+4+3).
    ranges = shard_ranges(case, 4)
    assert ranges == [(0, 4), (4, 8), (8, 11)]
    shards = HistoryShardStore(tmp_path)
    keys = [shard_content_key(KEY, *span, "per-electron") for span in ranges]
    early = {}
    for span, key in zip(ranges[::2], keys[::2], strict=True):
        shards.publish("hopg", key, transport_history_shard(case, *span))
        early[key] = _stamp(shards.path_for("hopg", key))

    executor = _executor(tmp_path, client, shard_electrons=4, block_electrons=3, keep_shards=True)
    delivered = []
    refs = executor.execute([case], callback=lambda i, *_: delivered.append(i))
    assert delivered == [0]
    _assert_identical(executor.store.load(refs[0]), ref)
    for key, stamp in early.items():  # resumed, not recomputed
        assert _stamp(shards.path_for("hopg", key)) == stamp
    assert shards.reference("hopg", keys[1]) is not None

    # A published case is delivered without submitting any work.
    again = _executor(tmp_path, client, shard_electrons=4)
    events = []
    assert again.execute([case], on_activity=events.append)[0] == refs[0]
    assert events[-2]["completed_cases"] == 1
    assert events[-2]["completed_shard_tasks"] == 0

    # Without keep_shards the join removes its consumed shards.
    case_path = executor.store.path_for("hopg", KEY)
    os.remove(case_path.with_suffix(".json"))
    os.remove(case_path)
    fresh = _executor(tmp_path, client, shard_electrons=4)
    _assert_identical(fresh.store.load(fresh.execute([case])[0]), ref)
    assert all(shards.reference("hopg", key) is None for key in keys)


@pytest.mark.slow
def test_unshardable_case_fails_before_submission(tmp_path, client):
    case = _case()
    executor = _executor(tmp_path, client, shard_electrons=4)
    with pytest.raises(ValueError, match="adaptive"):
        executor.execute([{**case, "adaptive_precision": {}}])
    assert executor.last_run_dir is None


def test_device_scored_policy_marks_cases_and_routes_joins_to_gpu_workers(tmp_path):
    from pyrite.execution.dask_shards import _task_resources

    with pytest.raises(ValueError, match="scoring"):
        ShardPolicy(shard_electrons=4, scoring="tpu")
    executor = SimpleNamespace(sharding=ShardPolicy(shard_electrons=4, scoring="gpu"))
    for stage in ("join", "plan", "score"):
        assert _task_resources(executor, stage) == {"GPU": 1}
    assert _task_resources(executor, "transport") is None
    executor.sharding = ShardPolicy(shard_electrons=4)
    assert _task_resources(executor, "join") is None
    device = _executor(tmp_path, None, shard_electrons=4, scoring="gpu")
    assert device.transport_realization == TransportRealization(scoring="gpu")


def test_shard_policy_refuses_other_cores():
    with pytest.raises(ValueError, match="per-electron"):
        ShardPolicy(shard_electrons=4, transport_core="lockstep")
    with pytest.raises(ValueError, match="shard_electrons"):
        ShardPolicy(shard_electrons=0)


@pytest.mark.slow
def test_submission_is_bounded_and_identical_cases_share_work(tmp_path, client, monkeypatch):
    case = _replay_case()
    executor = _executor(tmp_path, client, shard_electrons=4)
    executor.config = replace(executor.config, max_in_flight=1)
    submit = client.submit
    tasks = []

    def bounded_submit(fn, *args, **kwargs):
        assert len(executor._futures) < 1
        tasks.append(fn.__name__)
        return submit(fn, *args, **kwargs)

    monkeypatch.setattr(client, "submit", bounded_submit)
    delivered = []
    events = []
    refs = executor.execute(
        [case, case], callback=lambda i, *_: delivered.append(i), on_activity=events.append
    )
    assert events[0]["completed_shard_tasks"] == 0
    assert events[-1]["phase"] == "idle"
    assert [
        (event["completed_shard_tasks"], event["completed_cases"]) for event in events[:-1]
    ] == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 2)]
    assert events[1]["last_shard_stage"] == "transport"
    assert events[-2]["last_shard_stage"] == "join"
    assert refs[0] == refs[1]
    assert delivered == [0, 1]
    assert tasks.count("_worker_run_shard") == 3
    assert tasks.count("_worker_join_case") == 1
    assert executor._futures == []


@pytest.mark.parametrize("task", ["join", "shard", "coordinator"])
def test_concurrent_task_reuses_winner_after_shard_cleanup(tmp_path, monkeypatch, task):
    from dataclasses import asdict

    from pyrite.execution.artifacts import ArtifactIntegrityError
    from pyrite.execution.dask_shards import _stage, _submit, _worker_join_case, _worker_run_shard

    case = _case()
    executor = _executor(tmp_path, None, shard_electrons=4)
    run_dir, entries = _stage(executor, [case], [KEY])
    shards = HistoryShardStore(tmp_path)
    for key in entries[0]["shard_keys"]:
        shards.publish("hopg", key, {"Ne": 4})
    winner = {"spec": np.array([1.0, 2.0])}

    def load_after_other_join_finished(store, ref, **kwargs):
        executor.store.publish("hopg", KEY, winner)
        store.remove(ref)
        raise ArtifactIntegrityError("concurrent join removed the shard")

    monkeypatch.setattr(HistoryShardStore, "load", load_after_other_join_finished)
    if task == "join":
        result = _worker_join_case(str(run_dir), 0)
    else:
        # The same race can happen when a shard worker verifies its receipt.
        verify = HistoryShardStore.verify

        def verify_after_other_join_finished(store, ref):
            return load_after_other_join_finished(store, ref)

        monkeypatch.setattr(HistoryShardStore, "verify", verify_after_other_join_finished)
        if task == "shard":
            result = _worker_run_shard(str(run_dir), 0, 0)
        else:
            results = [None]
            pending = _submit(executor, [case], entries, results, None, {})
            assert not pending.ready
            result = asdict(results[0])
        monkeypatch.setattr(HistoryShardStore, "verify", verify)
    ref = executor.store.reference("hopg", KEY)
    assert result == asdict(ref)
    np.testing.assert_array_equal(executor.store.load(ref)["spec"], winner["spec"])


@pytest.mark.slow
def test_sharded_final_cannot_reuse_ordinary_artifact(tmp_path, client):
    from pyrite.campaign.profiles import case_content_key
    from pyrite.execution import DaskExecutor

    marked = dict(_replay_case())
    # Fix coordinates so this identity regression is independent of ordinary
    # unmarked cores' historical population-grid speed-cache behavior.
    marked.pop("line_grid_policy", None)
    ordinary = dict(marked)
    ordinary.pop("transport_realization")
    store = CaseArtifactStore(tmp_path)
    ordinary_key = case_content_key(ordinary)
    lockstep = runner.run_case(ordinary, transport_core="lockstep")
    prior = store.publish("hopg", ordinary_key, lockstep)
    executor = ShardedDaskExecutor(
        store, case_content_key, client=client, sharding=ShardPolicy(shard_electrons=4)
    )
    [ref] = executor.execute([ordinary])
    assert ref.content_key == case_content_key(marked)
    assert ref.content_key != prior.content_key
    assert "spec" in store.load(ref)
    np.testing.assert_array_equal(store.load(prior)["spec"], lockstep["spec"])
    # Reverse direction: a store containing only a marked result cannot
    # satisfy ordinary Dask's unmarked request.
    reverse = CaseArtifactStore(tmp_path / "reverse")
    reverse.publish("hopg", ref.content_key, store.load(ref))
    ordinary_executor = DaskExecutor(reverse, case_content_key, client=client)
    [ordinary_ref] = ordinary_executor.execute([ordinary])
    assert ordinary_ref.content_key == ordinary_key
    assert ordinary_ref.content_key != ref.content_key
    np.testing.assert_array_equal(reverse.load(ordinary_ref)["spec"], lockstep["spec"])


def test_staged_plan_rejects_legacy_format_or_unmarked_input(tmp_path):
    from pyrite.execution.dask_shards import _stage, _staged

    executor = _executor(tmp_path, None, shard_electrons=4)
    run_dir, _ = _stage(executor, [_case()], [KEY])
    path = run_dir / "plan.json"
    plan = json.loads(path.read_text())
    assert plan["format"] == "pyrite.dask.shards.v2"
    assert plan["transport_realization"] == dict(executor.transport_realization)
    plan["format"] = "pyrite.dask.shards.v1"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="invalid Dask staged"):
        _staged(str(run_dir), 0)
    plan["format"] = "pyrite.dask.shards.v2"
    plan["transport_realization"] = None
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="mismatch"):
        _staged(str(run_dir), 0)


@pytest.mark.slow
@pytest.mark.parametrize("size", [4, 5])
def test_shard_sum_dask_case_equals_the_in_process_run_and_resumes(tmp_path, client, size):
    """#1395: shards transport, plan, score and merge on process workers.

    The result equals the marked case's in-process run bit for bit (11 = 4+4+3
    and 5+5+1); a rerun after an interruption reuses the published plan and
    spectra; without ``keep_shards`` the merge removes every payload.
    """
    from pyrite.execution.shards import shard_plan_key, shard_spectrum_key
    from pyrite.montecarlo.runner.shard_scoring import (
        resolve_shard_plan,
        score_history_shard,
    )

    plain = dict(spread_replay_case(11, 6))
    realization = TransportRealization(reduction="shard-sum", shard_electrons=size)
    marked = bind_realization(plain, realization)
    ref = runner.run_case(marked)

    # An interrupted run published every shard, the plan and the first spectrum.
    ranges = shard_ranges(marked, size)
    shards = HistoryShardStore(tmp_path)
    rows = [transport_history_shard(marked, *span) for span in ranges]
    for span, segments in zip(ranges, rows, strict=True):
        shards.publish("hopg", shard_content_key(KEY, *span, "per-electron"), segments)
    plan = resolve_shard_plan(marked, lambda: iter(rows))
    shards.publish("hopg", shard_plan_key(KEY), {"plan": plan})
    first = shard_spectrum_key(KEY, *ranges[0], plan.digest)
    shards.publish("hopg", first, score_history_shard(marked, rows[0], plan))
    stamp = _stamp(shards.path_for("hopg", first))

    executor = _executor(
        tmp_path, client, shard_electrons=size, reduction="shard-sum", keep_shards=True
    )
    assert executor.transport_realization == realization
    got = executor.store.load(executor.execute([plain])[0])
    _assert_identical(got, ref)
    assert _stamp(shards.path_for("hopg", first)) == stamp  # resumed, not rescored

    case_path = executor.store.path_for("hopg", KEY)
    os.remove(case_path.with_suffix(".json"))
    os.remove(case_path)
    fresh = _executor(tmp_path, client, shard_electrons=size, reduction="shard-sum")
    _assert_identical(fresh.store.load(fresh.execute([plain])[0]), ref)
    leftover = list((tmp_path / "hopg" / ".history-shards").rglob("*.pkl"))
    assert leftover == []


def test_shard_sum_refuses_an_unscorable_case(tmp_path):
    case = {**_case(), "coherent_emission": True}
    case.pop("transport_realization")
    executor = _executor(tmp_path, None, shard_electrons=4, reduction="shard-sum")
    with pytest.raises(ValueError, match="shard by shard"):
        executor.execute([case])


@pytest.mark.slow
def test_shard_sum_selection_runs_on_the_workers(tmp_path, client):
    """#1395: an automatic selection's pilots run as per-shard subtasks of the plan
    task, and the result still equals the in-process marked run bit for bit."""
    from tests.montecarlo.runner.test_reflection_selection_spectrum import SELECTION, _transported

    plain, _ = _transported()
    plain = {
        k: v for k, v in plain.items() if k not in ("line_grid_policy", "transport_realization")
    }
    plain = {**plain, "reflection_selection": {**SELECTION, "automatic": True}}
    marked = bind_realization(plain, TransportRealization(reduction="shard-sum", shard_electrons=3))
    ref = runner.run_case(marked)
    client.get_task_stream()  # start recording
    executor = _executor(tmp_path, client, shard_electrons=3, reduction="shard-sum")
    got = executor.store.load(executor.execute([plain])[0])
    _assert_identical(got, ref)
    plan = json.loads((executor.last_run_dir / "plan.json").read_text())
    provenance = json.loads((executor.last_run_dir / "execution.json").read_text())
    assert provenance["continuum_scoring"] == plan["continuum_scoring"]
    names = {
        task["key"][0] if isinstance(task["key"], tuple) else task["key"]
        for task in client.get_task_stream()
    }
    assert any(str(name).startswith("_selection_part") for name in names)
