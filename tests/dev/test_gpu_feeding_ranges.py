"""CPU-only checks of the #1962 measurement contract."""

import json
import sys
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace

import pytest

from checks import gpu_feeding_probe as probe
from checks import streamed_scoring_memory
from pyrite.execution.history_gpu import HistoryGPUExecutor
from pyrite.montecarlo import runner
from pyrite.montecarlo.realization import effective_core_pin
from pyrite.montecarlo.runner import _thread_pipeline


@pytest.mark.parametrize("source", ["none", "mc"])
def test_rank_complete_warm_arms_and_compare_same_deadline(monkeypatch, tmp_path, source):
    now = 0
    seen = set()

    def run(cases, publish, stop, arm, cost):
        nonlocal now
        assert all(c.get("cxr_source", "mc") == source for c in cases)
        if arm == "resident" and arm in seen:
            raise MemoryError("refused after first use")
        for index, case in enumerate(cases):
            if stop is not None and stop():
                break
            now += cost if arm in seen else 10_000
            seen.add(arm)
            publish(
                index,
                case,
                dict(
                    spec=[float(source == "mc")],
                    brem_wide=[1.0],
                    spec_characteristic=[0.0],
                    n_segments=2,
                ),
            )

    def hybrid(self, cases, *, callback, should_stop, **kwargs):
        assert kwargs == dict(max_workers=4, progress=False, keep_results=False)
        arm = "eager" if self.eager else "joined" if self.block_electrons is None else "ranges"
        if self.block_electrons is not None:
            runner._segments_on_device({"L_ang": [1.0]})
        run(cases, callback, should_stop, arm, 100 if arm == "joined" else 80)

    def resident(cases, publish, stop, cp, block, *, overlap=False):
        arm = "resident" if block is None else "overlap" if overlap else "stream"
        run(cases, publish, stop, arm, 1 if block is None else 60 if overlap else 70)

    monkeypatch.setattr(probe, "_resident_cases", resident)
    monkeypatch.setattr(probe, "perf_counter_ns", lambda: now)
    monkeypatch.setattr(probe, "_MemorySampler", lambda: nullcontext(SimpleNamespace(report=dict)))
    monkeypatch.setattr(
        streamed_scoring_memory, "_PoolPeak", lambda: nullcontext(SimpleNamespace(used_peak=0))
    )
    monkeypatch.setattr(HistoryGPUExecutor, "execute", hybrid)
    monkeypatch.setenv("PYRITE_MATH", "reproducible")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_PRECISION", "fp64")
    monkeypatch.setenv("STREAM_CXR", source)
    monkeypatch.setenv("STREAM_GRID", "final")
    monkeypatch.delenv("PYRITE_STREAM_CHECKPOINT_DIR", raising=False)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)
    cp = SimpleNamespace(
        ndarray=list,
        get_default_memory_pool=lambda: SimpleNamespace(used_bytes=lambda: 42),
        cuda=SimpleNamespace(Device=lambda: SimpleNamespace(synchronize=lambda: None)),
    )
    monkeypatch.setattr(
        _thread_pipeline, "_validate_device", lambda backend: SimpleNamespace(cp=cp)
    )
    monkeypatch.setattr(probe, "_environment", lambda backend: {})
    output = tmp_path / "ranges.json"
    argv = "probe ranges --histories 10 --range-block 5 --workers 4 --cases 4 --backend cuda --repeats 2"
    monkeypatch.setattr(sys, "argv", [*argv.split(), "--output", str(output)])
    probe.main()
    report = json.loads(output.read_text())
    assert report["provenance"]["cxr_source"] == source
    assert bool(report["provenance"]["reflection_count"]) == (source == "mc")
    samples = report["samples"]
    assert [s["arm"] for s in samples if s["error"]] == ["resident"]
    profiles = [s for s in samples if s["profile"]]
    assert {s["arm"] for s in profiles} == {"joined", "ranges", "eager", "overlap-5"}
    assert all(s["fastest_resident"] == "overlap-5" for s in profiles)
    assert [s["upload_failure"]["after_bytes"] for s in profiles if "upload_failure" in s] == [
        42,
        42,
    ]
    assert profiles[0]["warm_speedup_vs_resident"]["eager"] == 0.75
    assert profiles[0]["warm_speedup_vs_joined"]["eager"] == 1.25
    deadlines = {s["arm"]: s for s in samples if s["deadline_ns"]}
    assert len(deadlines) == 4 and all(s["deadline_ns"] == 150 for s in deadlines.values())
    assert deadlines["joined"]["drain_ns"] == 50
    assert deadlines["eager"]["delivered"] == [0, 1]
    assert deadlines["overlap-5"]["late"] == 1
    assert all(not s["delivered"] for s in samples if s["deadline_ns"] == 0)


@pytest.mark.parametrize("eager", [False, True])
def test_profile_tracks_worker_lifetime_and_wait(eager):
    from pyrite.montecarlo.runner._thread_feed import run_thread_feed
    from pyrite.montecarlo.transport._host_reservations import HostReservationLedger

    trace = probe.Trace(None, False, 0)
    ledger = HostReservationLedger(4096, 128, headroom=lambda: 4096)
    with ExitStack() as scope:
        trace.thread(scope, ranges=True)
        run_thread_feed(
            ledger,
            [64] * 5,
            workers=2,
            depth=3,
            prepare=lambda i, token: lambda: ({"L_ang": SimpleNamespace(size=1)}, 8),
            score=lambda i, rows: i,
            deliver=lambda i, result: None,
            synchronize=lambda: None,
            ready_first=eager,
        )
    metrics = trace.range_metrics()
    assert metrics["pool_to_first_worker_ns"] >= 0
    assert metrics["pool_shutdown_ns"] >= 0
    assert metrics["coordinator_wait_ns"] == sum(
        row["consume"] - row["wait"] for row in trace.events.values()
    )
    assert len(trace.events) == 5


def test_upload_failure_rejects_retained_device_bytes(monkeypatch):
    used = iter([100, 200])
    cp = SimpleNamespace(
        ndarray=list,
        get_default_memory_pool=lambda: SimpleNamespace(used_bytes=used.__next__),
        cuda=SimpleNamespace(Device=lambda: SimpleNamespace(synchronize=lambda: None)),
    )
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)

    def execute(cases, publish, stop):
        runner._segments_on_device({"L_ang": [1.0]})

    with pytest.raises(RuntimeError, match="live GPU bytes 100 -> 200"):
        probe._range_upload_failure(execute, {}, cp)


def test_resident_arm_refuses_downloaded_rows_and_restores_pin(monkeypatch):
    def run(case, **kwargs):
        assert kwargs == dict(keep_segments_on_device=True, transport_core="cuda")
        assert effective_core_pin() == "cuda"
        return runner._spectrum_case(case, {"segs": {"L_ang": []}})

    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "per-electron")
    monkeypatch.setattr(runner, "run_case", run)
    with pytest.raises(RuntimeError, match="host rows"):
        probe._resident_cases([{}], None, None, SimpleNamespace(ndarray=tuple), None)
    assert effective_core_pin() == "per-electron"
