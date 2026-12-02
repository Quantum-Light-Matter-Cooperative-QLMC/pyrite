"""Worker artifact recovery is shared, but scheduler wire contracts stay separate."""

import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from types import ModuleType

import pytest

from pyrite.execution import dask, slurm_worker
from pyrite.execution._scoring_policy import PLAN_KEY, requested_scoring_policy
from pyrite.execution.artifacts import (
    ArtifactIntegrityError,
    CaseArtifactStore,
    directional_content_key,
    directional_store,
)
from pyrite.execution.model import ResourceRequest
from pyrite.execution.slurm import _atomic_json, _save_input


@pytest.fixture
def staged(tmp_path, monkeypatch):
    store = CaseArtifactStore(tmp_path / "shared")
    root = tmp_path / "unit"
    directions = [[1.0, 0.0, 0.0]]
    rows = [
        {"index": i, "case": {"crystal": "hopg", "seed": i}, "content_key": f"{i + 1:064x}"}
        for i in range(3)
    ]
    for row in rows[1:]:
        row["directions"] = directions
        row["direction_key"] = directional_content_key(row["content_key"], directions)
    _save_input(root / "inputs" / "0.h5", rows)
    monkeypatch.setattr(dask, "single_native_thread", nullcontext)
    monkeypatch.delenv("PYRITE_SLURM_ATTEMPT", raising=False)
    return store, root, rows


def _run(backend, store, root):
    _atomic_json(
        root / "plan.json",
        {
            "format": "pyrite.dask.v1" if backend == "dask" else "pyrite.slurm-array.v1",
            PLAN_KEY: requested_scoring_policy(),
            "tasks": 1,
            "cases_per_task": 3,
            "artifact_root": str(store.root),
            "resources": asdict(ResourceRequest()),
            "local_workers": 0,
        },
    )
    if backend == "dask":
        return dask._worker_run_unit(str(root), 0)
    slurm_worker.execute_unit(root, 0)
    return json.loads((root / "status" / "0.json").read_text())["case_refs"]


def _runner(monkeypatch, run_cases):
    module = ModuleType("pyrite.montecarlo")
    module.run_cases = run_cases
    monkeypatch.setitem(sys.modules, "pyrite.montecarlo", module)


@pytest.mark.parametrize("backend", ["slurm", "dask"])
def test_worker_recovers_both_halves_and_preserves_reference_order(staged, monkeypatch, backend):
    store, root, rows = staged
    first = store.publish("hopg", rows[0]["content_key"], {"value": 10})
    scalar = store.publish("hopg", rows[1]["content_key"], {"value": 11})
    directional_store(store).publish(
        "hopg", rows[2]["direction_key"], {"directional": {"value": 12}}
    )
    calls = []

    def run_cases(cases, *, callback, **kwargs):
        calls.append([case["seed"] for case in cases])
        assert kwargs["observation_directions"] == [rows[1]["directions"], rows[2]["directions"]]
        assert kwargs["keep_results"] is False
        for i in reversed(range(len(cases))):
            callback(i, cases[i], {"value": 99, "directional": {"value": 99}})

    _runner(monkeypatch, run_cases)
    refs = _run(backend, store, root)
    assert [ref["index"] for ref in refs] == [0, 2, 1]
    if backend == "dask":
        assert refs[0] == {"index": 0, "reference": asdict(first)}
    else:
        assert refs[0] == {"index": 0, "key": first.content_key}
    assert store.load(scalar) == {"value": 11}
    dstore = directional_store(store)
    dref = dstore.reference("hopg", rows[2]["direction_key"])
    assert dref is not None
    assert dstore.load(dref) == {"directional": {"value": 12}}
    assert [ref["index"] for ref in _run(backend, store, root)] == [0, 1, 2]
    assert calls == [[1, 2]]


@pytest.mark.parametrize("backend", ["slurm", "dask"])
def test_corrupt_directional_only_survivor_fails_before_dispatch(staged, monkeypatch, backend):
    store, root, rows = staged
    first = store.publish("hopg", rows[0]["content_key"], {"value": 10})
    dstore = directional_store(store)
    dref = dstore.publish("hopg", rows[1]["direction_key"], {"directional": {"value": 11}})
    with dstore.path_for(dref.material, dref.content_key).open("ab") as stream:
        stream.write(b"tampered")

    def run_cases(*_args, **_kwargs):
        pytest.fail("corrupt survivor must prevent dispatch")

    _runner(monkeypatch, run_cases)
    if backend == "dask":
        with pytest.raises(ArtifactIntegrityError, match="digest or length mismatch"):
            _run(backend, store, root)
    else:
        with pytest.raises(RuntimeError, match="SLURM array unit 0 failed"):
            _run(backend, store, root)
        status = json.loads((root / "status" / "0.json").read_text())
        assert status["state"] == "failed"
        assert status["case_refs"] == [{"index": 0, "key": first.content_key}]
        assert "ArtifactIntegrityError" in status["error"]
    assert store.reference("hopg", rows[1]["content_key"]) is None


@pytest.mark.parametrize("backend", ["slurm", "dask"])
def test_worker_missing_directional_output_leaves_scalar_committed(staged, monkeypatch, backend):
    store, root, rows = staged

    def run_cases(cases, *, callback, **_kwargs):
        for i, case in enumerate(cases):
            callback(i, case, {"value": i})

    _runner(monkeypatch, run_cases)
    match = (
        "Dask worker omitted requested directional output"
        if backend == "dask"
        else "SLURM array unit 0 failed"
    )
    with pytest.raises(RuntimeError, match=match):
        _run(backend, store, root)
    ref = store.reference("hopg", rows[1]["content_key"])
    assert ref is not None
    assert store.load(ref) == {"value": 1}
    assert directional_store(store).reference("hopg", rows[1]["direction_key"]) is None
    if backend == "slurm":
        status = json.loads((root / "status" / "0.json").read_text())
        assert status["case_refs"] == [{"index": 0, "key": rows[0]["content_key"]}]
        assert "worker returned no requested directional spectra" in status["error"]
