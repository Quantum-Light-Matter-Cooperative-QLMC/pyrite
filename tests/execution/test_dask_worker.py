"""Worker-side staged artifact recovery without a Dask cluster or GPU."""

import json
import sys
from contextlib import nullcontext
from types import ModuleType

import numpy as np
import pytest

from pyrite.execution import CaseArtifactStore, directional_content_key
from pyrite.execution import dask as backend
from pyrite.execution._scoring_policy import PLAN_KEY, requested_scoring_policy
from pyrite.execution.artifacts import ArtifactIntegrityError, directional_store
from pyrite.execution.slurm import _atomic_json, _save_input


def _stage(tmp_path, monkeypatch, records):
    _save_input(tmp_path / "inputs" / "0.h5", records)
    _atomic_json(
        tmp_path / "plan.json",
        {
            "format": "pyrite.dask.v1",
            PLAN_KEY: requested_scoring_policy(),
            "tasks": 1,
            "cases_per_task": len(records),
            "artifact_root": str(tmp_path / "store"),
            "resources": {"gpu_count": 0},
            "local_workers": 0,
        },
    )
    package = ModuleType("pyrite.montecarlo")
    monkeypatch.setitem(sys.modules, "pyrite.montecarlo", package)
    monkeypatch.setattr(backend, "_native_thread_cap", nullcontext)
    return CaseArtifactStore(tmp_path / "store"), package


def _record(index, *, directional=False):
    key = f"{index + 1:064x}"
    record = {"index": index, "case": {"crystal": "hopg", "x": index}, "content_key": key}
    if directional:
        directions = np.array([[1.0, 0.0, 0.0]])
        record.update(directions=directions, direction_key=directional_content_key(key, directions))
    return record


def test_worker_retries_only_incomplete_artifact_pairs(tmp_path, monkeypatch):
    records = [_record(0, directional=True), _record(1), _record(2, directional=True)]
    store, package = _stage(tmp_path, monkeypatch, records)
    calls = []

    def run_cases(cases, *, callback, observation_directions, **options):
        assert options == {
            "progress": False,
            "keep_results": False,
            "max_workers": 0,
            "engine": "cpu",
        }
        calls.append([case["x"] for case in cases])
        for i, case in enumerate(cases):
            output = {"value": case["x"]}
            if observation_directions[i] is not None:
                output["directional"] = {"value": case["x"]}
            callback(i, case, output)

    package.run_cases = run_cases
    # Scalar from a failed directional publication, plus one complete scalar-only case.
    store.publish("hopg", records[0]["content_key"], {"value": 99})
    store.publish("hopg", records[1]["content_key"], {"value": 1})
    refs = backend._worker_run_unit(str(tmp_path), 0)
    assert calls == [[0, 2]]
    assert [ref["index"] for ref in refs] == [1, 0, 2]
    assert all(set(ref) == {"index", "reference"} for ref in refs)
    assert store.load(store.reference("hopg", records[0]["content_key"])) == {"value": 99}
    for index in (0, 2):
        direction = directional_store(store).reference("hopg", records[index]["direction_key"])
        assert directional_store(store).load(direction) == {"directional": {"value": index}}
    assert [ref["index"] for ref in backend._worker_run_unit(str(tmp_path), 0)] == [0, 1, 2]
    assert calls == [[0, 2]]


def test_worker_missing_direction_leaves_scalar_committed(tmp_path, monkeypatch):
    record = _record(0, directional=True)
    store, package = _stage(tmp_path, monkeypatch, [record])

    def run_cases(cases, *, callback, **options):
        callback(0, cases[0], {"value": 7})

    package.run_cases = run_cases
    with pytest.raises(RuntimeError, match="omitted requested directional output"):
        backend._worker_run_unit(str(tmp_path), 0)
    assert store.load(store.reference("hopg", record["content_key"])) == {"value": 7}
    assert directional_store(store).reference("hopg", record["direction_key"]) is None


def test_worker_validates_directional_survivor_without_scalar(tmp_path, monkeypatch):
    record = _record(0, directional=True)
    store, package = _stage(tmp_path, monkeypatch, [record])
    directions = directional_store(store)
    directions.publish("hopg", record["direction_key"], {"directional": {"value": 0}})
    path = directions.path_for("hopg", record["direction_key"])
    with path.open("ab") as stream:
        stream.write(b"tampered")

    def run_cases(*args, **kwargs):
        pytest.fail("corrupt survivor must not be recomputed")

    package.run_cases = run_cases
    with pytest.raises(ArtifactIntegrityError):
        backend._worker_run_unit(str(tmp_path), 0)
    assert store.reference("hopg", record["content_key"]) is None


def test_worker_applies_staged_numba_cap_and_restores_previous(tmp_path, monkeypatch):
    import numba

    native_thread_cap = backend._native_thread_cap
    _, package = _stage(tmp_path, monkeypatch, [_record(0)])
    monkeypatch.setattr(backend, "_native_thread_cap", native_thread_cap)
    path = tmp_path / "plan.json"
    plan = json.loads(path.read_text())
    plan["numba_threads_per_task"] = 4
    _atomic_json(path, plan)

    def run_cases(cases, *, callback, **options):
        assert numba.get_num_threads() == min(4, numba.config.NUMBA_NUM_THREADS)
        callback(0, cases[0], {"value": 1})

    package.run_cases = run_cases
    original = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        backend._worker_run_unit(str(tmp_path), 0)
        assert numba.get_num_threads() == 1
    finally:
        numba.set_num_threads(original)
