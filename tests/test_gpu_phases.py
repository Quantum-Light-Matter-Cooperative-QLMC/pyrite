"""Opt-in GPU phase instrumentation (#1623): no-op path, recorder, capture window.

The CUDA tracer is replaced by a recording fake so the range, event and
profiler contracts are pinned on CPU-only hosts; the real CUDA path is covered
by ``tests/montecarlo/spectrum/test_brem_fp64_fused_1566.py`` under
``PYRITE_TEST_BACKEND=cuda``.
"""

import tracemalloc
from types import SimpleNamespace

import pytest

from pyrite import _gpu_phases as gp


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.delenv(gp.PHASES_ENV, raising=False)
    monkeypatch.delenv(gp.NSYS_ENV, raising=False)
    gp.refresh_from_environment()
    yield
    monkeypatch.delenv(gp.PHASES_ENV, raising=False)
    monkeypatch.delenv(gp.NSYS_ENV, raising=False)
    gp.refresh_from_environment()


class _FakeEvent:
    def __init__(self, log, clock):
        self.log, self.clock, self.time = log, clock, None

    def record(self):
        self.clock[0] += 1.0
        self.time = self.clock[0]

    def synchronize(self):
        self.log.append(("sync", self.time))


class _FakeCuda(gp._DeviceTracer):
    name = "cuda"
    events = True
    profiler = True

    def __init__(self, ranges=True):
        self.ranges = ranges
        self.log = []
        self.clock = [0.0]

    def push(self, message):
        self.log.append(("push", message))

    def pop(self):
        self.log.append(("pop",))

    def event_pair(self):
        return _FakeEvent(self.log, self.clock), _FakeEvent(self.log, self.clock)

    def elapsed_ms(self, pair):
        return pair[1].time - pair[0].time

    def wait(self, pair):
        pair[1].synchronize()

    def start_profiler(self):
        self.log.append(("profiler", "start"))

    def stop_profiler(self):
        self.log.append(("profiler", "stop"))

    def synchronize(self):
        self.log.append(("device_sync",))


def _install(tracer):
    gp._STATE.tracer = tracer
    return tracer


def test_disabled_phase_is_shared_noop_without_allocation():
    assert not gp.enabled()
    first = gp.phase("brems.fused_kernel", kernel="fp64_band")
    assert first is gp.phase("brems.row_tile")
    with first:
        pass
    tracemalloc.start()
    try:
        before = tracemalloc.take_snapshot()
        for _ in range(1000):
            with gp.phase("brems.row_tile"):
                pass
        after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()
    grown = [
        stat
        for stat in after.compare_to(before, "filename")
        if stat.traceback[0].filename == gp.__file__ and stat.size_diff > 0
    ]
    assert grown == []
    assert gp._STATE.tracer is None  # no backend probe on the disabled path


@pytest.mark.parametrize(
    ("name", "value", "on"),
    [
        (gp.PHASES_ENV, "1", True),
        (gp.PHASES_ENV, " 0 ", False),
        (gp.PHASES_ENV, "", False),
        (gp.NSYS_ENV, "1", True),
    ],
)
def test_environment_switches(monkeypatch, name, value, on):
    monkeypatch.setenv(name, value)
    assert gp.refresh_from_environment() is on
    assert gp.enabled() is on


def test_cpu_backend_emits_no_ranges_and_times_host_only(monkeypatch):
    monkeypatch.setenv(gp.PHASES_ENV, "1")
    gp.refresh_from_environment()
    if gp.backend_name() != "cpu":
        pytest.skip("host-only path; the device path is covered by the fused scorer tests")
    with gp.phase("brems.row_tile"):
        pass
    with gp.phase_timing() as recorder:
        assert not recorder.events
        with gp.phase("brems.row_tile"):
            pass
    (record,) = recorder.resolve()
    assert record.gpu_ms is None and record.cpu_submit_ms >= 0.0


@pytest.mark.parametrize("backend", ["cpu", "rocm"])
def test_capture_window_requires_cuda(backend):
    _install(gp._NamedTracer(backend))
    with pytest.raises(RuntimeError, match="requires CUDA"):
        gp.capture_window(lambda: None, reps=1, kernels=("fp64_band",))


def test_hip_window_records_events_without_waiting_and_uses_sdk_ranges(monkeypatch):
    from pyrite import _roctx

    log = []
    clock = [0.0]
    cp = SimpleNamespace(
        cuda=SimpleNamespace(
            Event=lambda: _FakeEvent(log, clock),
            get_elapsed_time=lambda start, end: end.time - start.time,
        )
    )
    markers = SimpleNamespace(
        roctxRangePushA=lambda label: log.append(("push", label)),
        roctxRangePop=lambda: log.append(("pop",)),
    )
    monkeypatch.setattr(_roctx, "load_markers", lambda: (markers, None))
    tracer = _install(gp._HipTracer(cp, ranges=False))

    def score():
        with gp.phase("brems.fused_kernel", kernel="fp64_band"):
            log.append(("score",))

    report = gp.capture_window(
        score,
        reps=2,
        kernels=("fp64_band",),
        events=True,
        synchronize=lambda: log.append(("caller_sync",)),
    )
    assert report.kernels == {"fp64_band": 2}
    assert all(record.gpu_ms > 0 for record in report.records)
    assert log.count(("score",)) == 3 and log.count(("caller_sync",)) == 4
    assert ("push", b"capture.window") in log and ("push", b"brems.fused_kernel") in log
    assert not any(item[0] == "sync" for item in log)
    assert not tracer.ranges


def test_hip_refuses_capture_if_only_stubbed_markers_exist(monkeypatch):
    from pyrite import _roctx

    monkeypatch.setenv("PYRITE_ROCM_SHIM_STATE", "roctx-stub=1 roctracer-stub=1")

    def missing(_path):
        raise OSError("library not found")

    monkeypatch.setattr(_roctx.ctypes, "CDLL", missing)
    _install(gp._HipTracer(None, ranges=False))
    with pytest.raises(RuntimeError, match="legacy no-op shim: roctx, roctracer"):
        gp.capture_window(lambda: pytest.fail("workload ran"), reps=1, kernels=("fp64_band",))


def test_arm_prefix_and_names_are_machine_parseable():
    tracer = _install(_FakeCuda())
    gp.refresh_from_environment()
    _install(tracer)
    with gp.phase_timing(events=False) as recorder:
        with gp.phase_arm("ref"), gp.phase("brems.fused_kernel"):
            pass
        with gp.phase_arm("cand", "p0_all"), gp.phase("brems.row_tile.angular_gather"):
            pass
    names = [r.name for r in recorder.resolve()]
    assert names == ["ref/brems.fused_kernel", "cand.p0_all/brems.row_tile.angular_gather"]
    parsed = [gp.RANGE_NAME.match(name).groupdict() for name in names]
    assert parsed[1] == {"role": "cand", "arm": "p0_all", "phase": "brems.row_tile.angular_gather"}
    with pytest.raises(ValueError, match="role"):
        with gp.phase_arm("baseline"):
            pass
    with pytest.raises(ValueError, match="arm id"):
        with gp.phase_arm("cand", "a/b"):
            pass


def test_nested_events_resolve_with_one_wait_and_summary_does_not_double_count(monkeypatch):
    monkeypatch.setenv(gp.PHASES_ENV, "1")
    gp.refresh_from_environment()
    tracer = _install(_FakeCuda())
    with gp.phase_timing(capacity=8) as recorder:
        with gp.phase("brems.fused_score"):
            for _ in range(2):
                with gp.phase("brems.row_tile"):
                    with gp.phase("brems.row_tile"):  # recursion counts once
                        pass
                    with gp.phase("brems.fused_kernel", kernel="fp64_band"):
                        pass
        # Recording issued no synchronization of any kind.
        assert not [entry for entry in tracer.log if "sync" in entry[0]]
        records = recorder.resolve()
    waits = [entry for entry in tracer.log if entry[0] == "sync"]
    assert len(waits) == 1
    pushes = [entry[1] for entry in tracer.log if entry[0] == "push"]
    assert len(pushes) == len([e for e in tracer.log if e[0] == "pop"]) == 7
    assert [r.depth for r in records] == [0, 1, 2, 2, 1, 2, 2]
    assert records[2].parent == 1
    assert recorder.launches == {"fp64_band": 2}
    summary = gp.PhaseRecorder.summary(records)
    assert summary["phases"]["brems.row_tile"]["calls"] == 2
    assert summary["phases"]["brems.fused_kernel"]["calls"] == 2
    assert summary["top_level"]["calls"] == 1
    assert summary["top_level"]["gpu_ms"] == records[0].gpu_ms
    assert all(r.gpu_ms is not None and r.gpu_ms > 0 for r in records)


def test_pool_is_bounded_and_reused():
    tracer = _install(_FakeCuda(ranges=False))
    with gp.phase_timing(capacity=2) as recorder:
        pool = list(recorder._pool)
        for _ in range(3):
            with gp.phase("brems.row_tile", kernel="fp64_spectrum"):
                pass
        assert recorder.dropped == 1
        assert recorder.launches == {"fp64_spectrum": 3}
        assert len(recorder.resolve()) == 2
        recorder.reset()
        with gp.phase("brems.row_tile"):
            pass
        assert recorder._pool == pool and len(recorder.resolve()) == 1
    assert not [entry for entry in tracer.log if entry[0] in ("push", "pop")]


def test_exception_closes_ranges():
    tracer = _install(_FakeCuda())
    with gp.phase_timing() as recorder:
        with pytest.raises(KeyError), gp.phase("brems.row_tile"):
            raise KeyError
        assert recorder._stack == []
    assert [entry[0] for entry in tracer.log if entry[0] in ("push", "pop")] == ["push", "pop"]
    assert not gp.enabled()
    with gp.phase_timing(), pytest.raises(RuntimeError, match="already active"):
        with gp.phase_timing():
            pass


def test_capture_window_brackets_only_warmed_reps():
    tracer = _install(_FakeCuda(ranges=False))
    calls = []

    def score():
        calls.append("profiling" if tracer.window else "warm")
        with gp.phase("brems.fused_kernel", kernel="fp64_band"):
            pass

    tracer.window = False
    original_start, original_stop = tracer.start_profiler, tracer.stop_profiler

    def start():
        original_start()
        tracer.window = True

    def stop():
        original_stop()
        tracer.window = False

    tracer.start_profiler, tracer.stop_profiler = start, stop
    report = gp.capture_window(score, reps=3, warmup=2, kernels=("fp64_band",))
    assert calls == ["warm", "warm", "profiling", "profiling", "profiling"]
    assert report.reps == 3 and len(report.wall_s) == 3
    assert report.kernels == {"fp64_band": 3}
    reps = [r for r in report.records if r.name == gp.CAPTURE_REP_RANGE]
    assert len(reps) == 3 and all(r.depth == 1 for r in reps)
    assert [e for e in tracer.log if e[0] == "profiler"] == [
        ("profiler", "start"),
        ("profiler", "stop"),
    ]
    # NVTX is forced on inside the window only.
    pushes = [e[1] for e in tracer.log if e[0] == "push"]
    assert pushes.count(gp.CAPTURE_REP_RANGE) == 3
    assert pushes.count("brems.fused_kernel") == 3
    assert tracer.ranges is False


def test_capture_window_fails_loudly_without_named_kernel():
    tracer = _install(_FakeCuda())

    def score():
        with gp.phase("brems.fused_kernel", kernel="fp64_spectrum"):
            pass

    with pytest.raises(RuntimeError, match="did not launch fp64_band"):
        gp.capture_window(score, reps=2, kernels=("fp64_band",))
    assert [e for e in tracer.log if e[0] == "profiler"][-1] == ("profiler", "stop")
    with pytest.raises(ValueError, match="reps >= 1"):
        gp.capture_window(score, reps=0, kernels=("fp64_band",))
    with pytest.raises(ValueError, match="kernel name"):
        gp.capture_window(score, reps=1, kernels=())


def test_recorder_ignores_other_threads():
    import threading

    _install(_FakeCuda(ranges=False))
    with gp.phase_timing() as recorder:
        worker = threading.Thread(target=lambda: gp.phase("brems.row_tile").__enter__())
        worker.start()
        worker.join()
        with gp.phase("brems.fused_kernel"):
            pass
    assert [r.name for r in recorder.resolve()] == ["brems.fused_kernel"]
