"""CPU-only coverage for the experimental free-threaded scoring trial."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from checks import free_threaded_lanes as probe
from pyrite.montecarlo.runner import _thread_runtime


def test_preflight_refuses_wrong_abi_forced_or_restored_gil(monkeypatch):
    monkeypatch.delenv("PYTHON_GIL", raising=False)
    monkeypatch.setattr(probe, "sys", SimpleNamespace(version_info=(3, 14), _xoptions={}))
    monkeypatch.setattr(probe.sysconfig, "get_config_var", lambda name: 0)
    with pytest.raises(RuntimeError, match="py314t"):
        probe._require_free_threading()
    monkeypatch.setattr(probe.sysconfig, "get_config_var", lambda name: 1)
    probe.sys._is_gil_enabled = lambda: False
    probe._require_free_threading()
    monkeypatch.setenv("PYTHON_GIL", "0")
    with pytest.raises(RuntimeError, match="overrides"):
        probe._require_free_threading()
    monkeypatch.delenv("PYTHON_GIL")
    probe.sys._is_gil_enabled = lambda: True
    with pytest.raises(RuntimeError, match="GIL was enabled"):
        probe._require_free_threading()
    monkeypatch.setattr(_thread_runtime.sys, "_is_gil_enabled", lambda: False)
    with pytest.raises(ValueError, match="GIL-enabled"):
        _thread_runtime.validate_thread_runtime(4)
    monkeypatch.delenv("PYRITE_EXPERIMENTAL_FREE_THREADING", raising=False)
    with pytest.raises(ValueError, match="PYRITE_EXPERIMENTAL_FREE_THREADING"):
        _thread_runtime.validate_thread_runtime(4, 2, free_threading=True)


def _output(line=0.0):
    values = np.array([1.0])
    return dict(
        spec=np.array([line]),
        spec_characteristic=values,
        brem=values,
        brem_wide=values,
        E_grid=values,
        E_grid_brem=values,
        n_segments=10,
    )


def test_pair_order_excludes_warmup_and_rejects_one_bit(monkeypatch):
    monkeypatch.setattr(probe, "_require_free_threading", lambda: None)
    order = []
    clock = 0

    def run(arm):
        nonlocal clock
        clock += 10000 if arm not in order else 100 if arm.endswith("1") else 50
        order.append(arm)
        return _output(), {}

    monkeypatch.setattr(probe, "perf_counter_ns", lambda: clock)

    def sample_pool():
        nonlocal clock
        clock += 1234
        return dict(pool_reserved_bytes=len(order))

    report = probe._measure(probe.ARMS, 2, run, lambda: None, pool_stats=sample_pool)
    assert [sample["pool_reserved_bytes"] for sample in report["samples"]] == list(range(1, 13))
    assert order == [*probe.ARMS, *probe.ARMS, *reversed(probe.ARMS)]
    times = probe._timings(report["samples"])
    assert times["lanes"]["paired_speedups"] == [2, 2]
    assert times["score-lanes"]["median_speedup"] == 2

    def changed(arm):
        return _output(-0.0 if arm.endswith("2") else 0.0), {}

    with pytest.raises(RuntimeError, match="parity failure"):
        probe._measure(probe.ARMS, 1, changed, lambda: None)


def test_requested_lanes_must_all_score():
    with pytest.raises(RuntimeError, match="expected 2 scoring threads"):
        probe._lane_stats({7: [(1, 2)]}, 2, 7)
    stats = probe._lane_stats({7: [(0, 10), (20, 30)], 8: [(5, 25)]}, 2, 7)
    assert stats == dict(blocks_per_lane=[1, 2], host_overlap_ns=10, peak_slots=7)


def test_score_log_records_each_thread_even_on_failure():
    log = probe._ScoreLog()

    def fail(index, payload):
        raise MemoryError("injected")

    assert log.wrap(lambda index, payload: index + payload)(1, 2) == 3
    with pytest.raises(MemoryError):
        log.wrap(fail)(0, 0)
    assert [len(spans) for spans in log.intervals.values()] == [2]


def test_profiles_use_independent_warm_runs_and_reject_missing_evidence(monkeypatch, tmp_path):
    from checks import _lane_trace

    commands = []

    def invoke(command, *, check):
        assert check
        commands.append(command)
        if "--output" in command:
            path = command[command.index("--output") + 1]
            probe.Path(path).write_text(json.dumps(dict(reference="digest", lane_tids=[7])))

    def empty(database, repeats, *, lane_tids):
        assert repeats == 3 and lane_tids == [7]
        return dict(cuda_runtime=None, cuda_driver=None, lock_wait=None, ioctl=None)

    monkeypatch.setattr(probe.subprocess, "run", invoke)
    monkeypatch.setattr(_lane_trace, "summarize_trace", empty)
    output = tmp_path / "mc.json"
    with pytest.raises(RuntimeError, match="missing lane trace evidence"):
        probe._collect(output, 7)
    assert "--profile-arm" not in commands[0]
    profiles = [c for c in commands if "--profile-arm" in c]
    assert [c[c.index("--profile-arm") + 1] for c in profiles] == list(probe.ARMS)
    assert all("--capture-range=cudaProfilerApi" in c for c in profiles)
    assert set(json.loads(output.read_text())["traces"]) == set(probe.ARMS)
