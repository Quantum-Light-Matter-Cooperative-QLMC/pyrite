"""Join real feed/lease/claims with controlled transport and spectrum doubles."""

import importlib.util
import sys
from contextvars import copy_context
from threading import get_ident
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from pyrite import _device_access as access
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import _thread_feed, _thread_run, scheduling
from pyrite.montecarlo.runner import _thread_pipeline as pipeline
from pyrite.montecarlo.runner._dispatch_record import SweepDispatch
from pyrite.montecarlo.runner._thread_transport import PendingThreadTransport
from pyrite.montecarlo.transport._host_array_claims import (
    host_array_claims,
    transport_reservation_scope,
)
from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)
from pyrite.montecarlo.transport._scorer_host_claims import charge_scorer_host_staging
from pyrite.montecarlo.transport._thread_table_pins import ThreadTablePins


@pytest.fixture
def integrated(monkeypatch):
    owner = get_ident()
    ledger = HostReservationLedger(4096, 512, headroom=lambda: 1 << 30)
    rows = []
    events = []
    monkeypatch.setattr(_thread_run, "validate_thread_runtime", lambda workers, lanes=1, **_: "tbb")
    monkeypatch.setattr(pipeline, "_validate_device", lambda backend: object())
    monkeypatch.setattr(scheduling, "_device_budget_fallback", lambda cases, engine: None)
    monkeypatch.setattr(scheduling, "_ensure_pool_limit", lambda: None)
    monkeypatch.setattr(pipeline, "_pipeline_host_ledger", lambda **kwargs: ledger)
    monkeypatch.setattr(pipeline, "_warm_worker_dispatch", lambda *_: events.append("warm"))

    def pins(cases):
        access.require_device_access("prepare tables")
        result = ThreadTablePins()
        result.seal()
        events.append("prepare")
        return result

    def prepare(case, token, *, record_timing):
        context = copy_context()

        def task():
            assert get_ident() != owner
            with (
                access.cpu_transport_worker_scope(),
                access.runner_entry_scope("transport"),
                transport_reservation_scope(token),
                host_array_claims(32, "rows") as track,
            ):
                values = track(np.full(4, case["seed"], dtype=np.int64))
                return PendingThreadTransport(case, {"segs": {"rows": values}}, owner)

        return lambda: context.run(task)

    @access.guard_scoring_entry
    def score(case, payload, record_timing):
        assert get_ident() == owner
        assert case["_spectrum_phase_cache"] == {}
        charge_scorer_host_staging(32, "synthetic staging")
        rows.append(ref(payload["segs"]["rows"]))
        events.append(f"score{case['seed']}")
        # No alias in output: the *slot* must retain transport until sync.
        return {"value": int(payload["segs"]["rows"][0])}

    def sync(backend):
        access.require_device_access("drain")
        assert get_ident() == owner
        if rows:
            assert rows[-1]() is not None
        events.append("sync")

    monkeypatch.setattr(pipeline, "prepare_thread_table_pins", pins)
    monkeypatch.setattr(pipeline, "prepare_thread_transport", prepare)
    from pyrite.montecarlo.runner import _thread_transport

    monkeypatch.setattr(_thread_transport, "_complete_photons", lambda *_: events.append("photons"))
    monkeypatch.setattr(runner, "_spectrum_case", score)
    monkeypatch.setattr(pipeline, "_synchronize_device", sync)
    return SimpleNamespace(ledger=ledger, rows=rows, events=events)


def _execute(callback, **options):
    return pipeline.run_thread_pipeline_qualification(
        [{"seed": i} for i in range(4)],
        workers=2,
        depth=3,
        budget=pipeline.ThreadPipelineBudget(64, 512),
        callback=callback,
        **options,
    )


def test_real_feed_integration(integrated):
    delivered = []

    def callback(index, case, output):
        assert integrated.events[-1] == "sync"
        delivered.append((index, case["seed"], output["value"]))
        with pytest.raises(access.DeviceOwnershipError, match="exclusive thread pipeline"):
            with access.runner_entry_scope():
                pytest.fail("callback reentered runner")

    report = _execute(callback)
    assert delivered == [(i, i, i) for i in range(4)]
    assert report.stats.delivered == 4
    assert report.stats.peak_slots == 3
    assert report.reservations.closed
    assert report.reservations.peak_reserved_bytes == 512 + 3 * 64
    assert all(watcher() is None for watcher in integrated.rows)
    assert integrated.events[:3] == ["prepare", "sync", "warm"]
    with access.runner_entry_scope():
        pass


def test_stop_drains_and_reports_actual_depth(integrated):
    seen = []
    report = _execute(
        lambda index, case, output: seen.append(index), should_stop=lambda: len(seen) >= 1
    )
    assert seen == [0]
    assert report.depth == report.stats.peak_slots == 1
    assert report.stats.stopped and report.reservations.closed


def test_callback_failure_releases_payload_and_lease(integrated):
    def fail(index, case, output):
        raise RuntimeError("callback failure")

    with pytest.raises(RuntimeError, match="callback failure"):
        _execute(fail)
    assert integrated.ledger.snapshot().closed
    assert all(watcher() is None for watcher in integrated.rows)
    with access.runner_entry_scope():
        pass


def test_persistent_drain_poisons_legacy_runner(integrated, monkeypatch):
    # No reset in production. Isolate the deliberate poison to this test.
    for name in ("_poisoned", "_lease", "_owner"):
        monkeypatch.setattr(access, name, getattr(access, name))
    monkeypatch.setattr(_thread_feed, "_QUARANTINED", [])
    original_sync = pipeline._synchronize_device

    def fail(backend):
        if integrated.rows:
            raise RuntimeError("GPU drain failed")
        original_sync(backend)

    monkeypatch.setattr(pipeline, "_synchronize_device", fail)
    with pytest.raises(RuntimeError, match="GPU drain failed"):
        _execute(lambda *args: pytest.fail("published before drain"))
    assert not integrated.ledger.snapshot().closed
    assert integrated.rows[0]() is not None
    assert _thread_feed.thread_feed_poisoned()
    with pytest.raises(access.DeviceOwnershipError, match="restart process"):
        access.require_device_access("upload")
    with pytest.raises(access.DeviceOwnershipError, match="restart process"):
        with access.runner_entry_scope():
            pytest.fail("poisoned process accepted a run")


_DEFERRED_IMPORT = """
try:
    import pyrite_missing_optional_dependency_1602  # noqa: F401
except ImportError as error:
    DEFERRED = error  # Optuna's try_import keeps this for the process lifetime
"""


def _install_lazy_cupyx(path, source, monkeypatch):
    """Register ``cupyx`` the way CuPy does: ``importlib.util.LazyLoader``."""
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("cupyx", path)
    loader = importlib.util.LazyLoader(spec.loader)
    spec.loader = loader
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "cupyx", module)
    return module


@pytest.fixture
def lazy_cupyx(tmp_path, monkeypatch, integrated):
    """CuPy's lazily registered ``cupyx``, first touched inside scoring (#1602)."""
    module = _install_lazy_cupyx(tmp_path / "lazy_cupyx_1602.py", _DEFERRED_IMPORT, monkeypatch)
    score = runner._spectrum_case

    def touching(case, payload, record_timing):
        _ = sys.modules["cupyx"].__doc__  # a CuPy kernel path reaching cupyx
        return score(case, payload, record_timing)

    monkeypatch.setattr(runner, "_spectrum_case", touching)
    return module


@pytest.mark.parametrize("backend", ["cuda", "rocm", "cpu", "sycl"])
def test_direct_score_releases_first_payload_after_lazy_import(tmp_path, monkeypatch, backend):
    from pyrite.montecarlo.runner import case_driver

    module = _install_lazy_cupyx(tmp_path / "cupyx.py", _DEFERRED_IMPORT, monkeypatch)
    lazy_type = type(module)
    monkeypatch.setattr(case_driver, "BACKEND", SimpleNamespace(name=backend))
    monkeypatch.setattr(runner, "_TIMING", False)

    def score(case, payload, record_timing):
        if backend in ("cuda", "rocm"):
            _ = module.__doc__  # first device gather touches cupyx
        return {"count": payload["segs"]["rows"].size}

    monkeypatch.setattr(case_driver, "_spectrum_case_impl", score)
    rows = np.arange(4)
    watch = ref(rows)
    result = runner._spectrum_case({}, {"segs": {"rows": rows}})
    del rows
    assert result["count"] == 4
    assert watch() is None
    if backend in ("cpu", "sycl"):
        assert type(module) is lazy_type


def test_lazy_import_in_scoring_pins_first_payload(integrated, lazy_cupyx, monkeypatch):
    # The mechanism itself: an import completed under scoring keeps its frames.
    for name in ("_poisoned", "_lease", "_owner"):
        monkeypatch.setattr(access, name, getattr(access, name))
    monkeypatch.setattr(_thread_feed, "_QUARANTINED", [])
    monkeypatch.setattr(pipeline, "_complete_lazy_device_imports", lambda: None)
    with pytest.raises(ReservationInvariantError, match="live allocation claims"):
        _execute(lambda *args: None)
    assert integrated.rows[0]() is not None
    assert all(watcher() is None for watcher in integrated.rows[1:])


def test_lazy_device_imports_finish_before_payloads(integrated, lazy_cupyx):
    report = _execute(lambda *args: None)
    assert report.stats.delivered == 4 and report.reservations.closed
    assert all(watcher() is None for watcher in integrated.rows)
    # The kept traceback ends at the helper thread, never in coordinator frames.
    frame = lazy_cupyx.DEFERRED.__traceback__.tb_frame
    names = []
    while frame is not None:
        names.append(frame.f_code.co_name)
        frame = frame.f_back
    assert "_bootstrap" in names
    assert "run_thread_pipeline_qualification" not in names


def test_lazy_device_import_failure_refused(tmp_path, monkeypatch):
    source = "raise RuntimeError('broken optional import')\n"
    _install_lazy_cupyx(tmp_path / "broken_cupyx_1602.py", source, monkeypatch)
    with pytest.raises(ImportError, match="broken optional import"):
        pipeline._complete_lazy_device_imports()


def test_drain_prunes_completed_pinned_transfers():
    calls = []
    runtime = SimpleNamespace(
        getDevice=lambda: 0, deviceSynchronize=lambda: calls.append("synchronize")
    )
    cuda = SimpleNamespace(runtime=runtime, alloc_pinned_memory=lambda n: calls.append(n))
    pipeline._synchronize_device(SimpleNamespace(cp=SimpleNamespace(cuda=cuda)))
    assert calls == ["synchronize", 0]


def test_cuda_requires_explicit_selection_and_one_device(monkeypatch):
    runtime = SimpleNamespace(getDeviceCount=lambda: 1, getDevice=lambda: 0)
    backend = SimpleNamespace(
        name="cuda", cp=SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))
    )
    monkeypatch.setattr(pipeline, "CuPyBackend", SimpleNamespace)
    monkeypatch.setattr(pipeline, "BACKEND", backend)

    with pytest.raises(ValueError, match="requires CuPy backend 'rocm'"):
        pipeline._validate_device()
    monkeypatch.setenv("PYRITE_MC_BACKEND", "auto")
    with pytest.raises(ValueError, match="requires explicit PYRITE_MC_BACKEND=cuda"):
        pipeline._validate_device("cuda")
    monkeypatch.setenv("PYRITE_MC_BACKEND", "cuda")
    assert pipeline._validate_device("cuda") is backend
    runtime.getDeviceCount = lambda: 2
    with pytest.raises(ValueError, match="requires exactly one visible GPU"):
        pipeline._validate_device("cuda")


@pytest.mark.parametrize("task,scorer", [(0, 1), (1, 0), (-1, 1), (True, 1), (1.5, 1)])
def test_invalid_envelopes(task, scorer):
    with pytest.raises(ValueError, match="positive integer"):
        pipeline.ThreadPipelineBudget(task, scorer)


def test_worker_dispatch_refuses_cold_and_disk_cached_overloads(tmp_path, monkeypatch):
    from numba import config, njit
    from numba.core.dispatcher import Dispatcher

    if config.DISABLE_JIT:
        pytest.skip("Numba dispatchers require JIT compilation")

    attributes = dict(vars(Dispatcher))
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "thread_dispatch_1645.py").write_text(
        "def increment(value):\n    return value + 1\n"
    )
    from thread_dispatch_1645 import increment

    warm = njit(cache=True)(increment)
    assert warm(1) == 2
    disk_only = njit(cache=True)(increment)
    with pipeline._freeze_worker_dispatch(), access.cpu_transport_worker_scope():
        assert warm(1) == 2
        for dispatcher, value in ((warm, 1.5), (disk_only, 1)):
            with pytest.raises(access.DeviceOwnershipError, match="cold Numba dispatcher"):
                dispatcher(value)
        assert not disk_only.signatures
    assert dict(vars(Dispatcher)) == attributes
    assert disk_only(1) == 2


def test_payload_envelope_uses_pre_completion_columns():
    payload = {
        "segs": {
            "rows": np.zeros(8, dtype=np.int32),
            "hard_radiative_direction": np.zeros((8, 3)),
            "metadata": {},
        }
    }
    pending = PendingThreadTransport({}, payload, get_ident())
    pending.check_payload_bytes((32, 32))
    with pytest.raises(ValueError, match="payload 32 bytes is outside"):
        pending.check_payload_bytes((33, 64))
    with pytest.raises(ValueError, match="payload 32 bytes is outside"):
        pending.check_payload_bytes((1, 31))


@pytest.mark.parametrize("engine", ["auto", "cpu"])
def test_explicit_thread_requires_forced_gpu(engine):
    from pyrite.montecarlo import run_cases

    with pytest.raises(ValueError, match="engine='gpu'"):
        run_cases([], engine=engine, gpu_transport_executor="thread")


@pytest.fixture
def cuda_fixture(monkeypatch):
    from checks import streamed_scoring_memory

    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "per-electron")
    monkeypatch.setenv("PYRITE_MATH", "reproducible")
    return streamed_scoring_memory._case(
        "hopg", 20_000, 30.0, seed=0, point_spot=True, fixed_reflections=True
    )


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("Ne", 4096, "20,000 or 40,000"),
        ("Ne", 30_000, "20,000 or 40,000"),
        ("Ne", 80_000, "20,000 or 40,000"),
        ("Ne_brem", 40_000, "equal positive fixed"),
        ("channeling", {}, "channeling"),
        ("crystal_width_mm", 1.0, "crystal_width_mm"),
        ("composition", [("Si", 0.1)], "carbon"),
    ],
)
def test_public_refusal_reports_reason(cuda_fixture, key, value, reason):
    reports = []
    with pytest.raises(ValueError, match=reason):
        runner.run_cases(
            [{**cuda_fixture, key: value}],
            engine="gpu",
            gpu_transport_executor="thread",
            keep_results=False,
            callback=lambda *_: None,
            on_runtime=reports.append,
        )
    (report,) = reports
    assert report["executor"] is None
    assert reason in report["refusal_reason"]


@pytest.mark.parametrize("backend_name", ["rocm", "intel", "numpy"])
def test_cuda_policy_rejects_other_backends(monkeypatch, backend_name):
    monkeypatch.setattr(pipeline, "BACKEND", SimpleNamespace(name=backend_name))
    with pytest.raises(ValueError, match=f"requires CuPy backend 'cuda'; found '{backend_name}'"):
        pipeline._validate_device("cuda")


def test_cuda_policy_rejects_multiple_devices(monkeypatch):
    backend = SimpleNamespace(
        name="cuda",
        cp=SimpleNamespace(
            cuda=SimpleNamespace(
                runtime=SimpleNamespace(getDeviceCount=lambda: 2),
            )
        ),
    )
    monkeypatch.setattr(pipeline, "CuPyBackend", SimpleNamespace)
    monkeypatch.setattr(pipeline, "BACKEND", backend)
    monkeypatch.setenv("PYRITE_MC_BACKEND", "cuda")
    with pytest.raises(ValueError, match="exactly one visible GPU"):
        pipeline._validate_device("cuda")


@pytest.mark.parametrize(
    "limit,startup,reason",
    [
        (None, b"", "memory.max"),
        (8 << 30, b"", "memory.max"),
        (24 << 30, b"", "at process startup"),
        (
            24 << 30,
            b"MALLOC_MMAP_THRESHOLD_=16777216\0GLIBC_TUNABLES=glibc.malloc.mmap_threshold=123",
            "conflicting malloc tunables",
        ),
    ],
)
def test_cuda_policy_checks_cgroup_and_startup(monkeypatch, limit, startup, reason):
    monkeypatch.setattr(pipeline, "_cgroup_limit_bytes", lambda: limit)
    monkeypatch.setattr(pipeline.os, "confstr", lambda _: "glibc test")
    monkeypatch.setattr(pipeline.Path, "read_bytes", lambda _: startup)
    monkeypatch.setenv("MALLOC_MMAP_THRESHOLD_", "16777216")
    with pytest.raises(ValueError, match=reason):
        pipeline._validate_host_policy()


@pytest.mark.parametrize(
    "workers, bounded, depth", [(2, False, 4), (2, True, 1), (6, False, 8), (6, True, 1)]
)
def test_public_thread_path_owns_real_feed(
    integrated, cuda_fixture, monkeypatch, workers, bounded, depth
):
    from pyrite.montecarlo.runner import host_cpus

    monkeypatch.setattr(host_cpus, "_usable_cpus", lambda: 12)
    monkeypatch.setattr(pipeline, "REAL", np.float32)
    monkeypatch.setattr(
        pipeline,
        "_validate_device",
        lambda _: SimpleNamespace(device=SimpleNamespace(name="NVIDIA GeForce RTX 5080")),
    )
    monkeypatch.setattr(pipeline, "_validate_host_policy", lambda: 24 << 30)
    monkeypatch.setattr(pipeline, "host_headroom_bytes", lambda: 24 << 30)
    monkeypatch.setattr(pipeline, "validate_thread_runtime", lambda _: "tbb")
    monkeypatch.setattr(pipeline, "_CUDA_BUDGET", pipeline.ThreadPipelineBudget(64, 512, (32, 32)))
    cases = [{**cuda_fixture, "name": "alias", "seed": index} for index in range(8)]
    reports, outputs = [], []
    dispatch = SweepDispatch("thread", bounded)
    result = runner.run_cases(
        cases,
        engine="gpu",
        max_workers=workers,
        gpu_transport_executor="thread",
        keep_results=False,
        callback=lambda _, case, out: outputs.append((case["seed"], out)),
        on_runtime=reports.append,
        should_stop=(lambda: len(outputs) >= 2) if bounded else None,
        _dispatch_record=dispatch,
    )
    assert result == [None] * len(cases)
    count = 2 if bounded else len(cases)
    assert outputs == [(index, {"value": index}) for index in range(count)]
    assert dispatch.execution_mode == "gpu-pipeline"
    assert dispatch.feeder == "thread"
    assert dispatch.effective_workers == workers
    assert dispatch.prefetch_depth == depth
    assert dispatch.dispatched_case_count == count
    assert dispatch.started
    (report,) = reports
    assert report["executor"] == "thread"
    assert report["workers"] == workers
    assert report["depth"] == depth
    assert report["budget"]["payload_bytes"] == (32, 32)
    assert report["reservations"]["closed"]


@pytest.mark.parametrize(
    "cpus, device, real, headroom, reason",
    [
        (11, "NVIDIA GeForce RTX 5080", np.float32, 1024, "12 usable CPUs"),
        (12, "NVIDIA GeForce RTX 5090", np.float32, 1024, "RTX 5080 with FP32"),
        (12, "NVIDIA GeForce RTX 5080", np.float64, 1024, "RTX 5080 with FP32"),
        (12, "NVIDIA GeForce RTX 5080", np.float32, 1023, "1024 bytes of host headroom"),
    ],
)
def test_explicit_six_refusal_reports_reason(
    admittable, monkeypatch, cpus, device, real, headroom, reason
):
    from pyrite.montecarlo.runner import host_cpus

    monkeypatch.setattr(host_cpus, "_usable_cpus", lambda: cpus)
    monkeypatch.setattr(pipeline, "REAL", real)
    monkeypatch.setattr(
        pipeline, "_validate_device", lambda _: SimpleNamespace(device=SimpleNamespace(name=device))
    )
    monkeypatch.setattr(pipeline, "host_headroom_bytes", lambda: headroom)
    reports = []
    with pytest.raises(ValueError, match=reason):
        runner.run_cases(
            admittable * 2,
            engine="gpu",
            gpu_transport_executor="thread",
            on_runtime=reports.append,
            **_streaming(max_workers=6),
        )
    (report,) = reports
    assert report["executor"] is None
    assert reason in report["refusal_reason"]


def test_public_payload_refusal_drains_before_photon_completion(
    integrated, cuda_fixture, monkeypatch
):
    monkeypatch.setattr(pipeline, "_validate_host_policy", lambda: 24 << 30)
    monkeypatch.setattr(pipeline, "host_headroom_bytes", lambda: 24 << 30)
    monkeypatch.setattr(pipeline, "validate_thread_runtime", lambda _: "tbb")
    monkeypatch.setattr(pipeline, "_CUDA_BUDGET", pipeline.ThreadPipelineBudget(64, 512, (33, 64)))
    reports = []
    with pytest.raises(ValueError, match="payload 32 bytes is outside"):
        runner.run_cases(
            [cuda_fixture],
            engine="gpu",
            max_workers=2,
            gpu_transport_executor="thread",
            keep_results=False,
            callback=lambda *_: pytest.fail("refused payload delivered"),
            on_runtime=reports.append,
        )
    assert integrated.ledger.snapshot().closed
    assert "photons" not in integrated.events
    assert "payload 32 bytes is outside" in reports[0]["refusal_reason"]


def test_public_gate_refuses_free_threaded_build(monkeypatch):
    monkeypatch.setattr(pipeline.sysconfig, "get_config_var", lambda key: key == "Py_GIL_DISABLED")
    with pytest.raises(ValueError, match="standard GIL-enabled Python build"):
        pipeline.admit_cuda_thread_pipeline([], 2, engine="gpu")


# --- Default "auto" executor (#1705) -----------------------------------------


class _ProcessRoute(Exception):
    """Raised where the process route begins, so no real transport runs."""


@pytest.fixture
def admittable(integrated, cuda_fixture, monkeypatch):
    """Every #1667 admission gate passes; the thread route uses test doubles."""
    monkeypatch.setattr(pipeline, "_validate_host_policy", lambda: 24 << 30)
    monkeypatch.setattr(pipeline, "host_headroom_bytes", lambda: 24 << 30)
    monkeypatch.setattr(pipeline, "validate_thread_runtime", lambda _: "tbb")
    monkeypatch.setattr(pipeline, "_CUDA_BUDGET", pipeline.ThreadPipelineBudget(64, 512, (32, 32)))
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    from pyrite.montecarlo.runner import host_cpus

    monkeypatch.setattr(host_cpus, "_usable_cpus", lambda: 8)

    def process_route(cases):
        raise _ProcessRoute

    monkeypatch.setattr(scheduling, "admit_axial_channeling_cases", process_route)
    return [{**cuda_fixture, "seed": index} for index in range(4)]


def _streaming(**overrides):
    options = {
        "max_workers": 2,
        "keep_results": False,
        "callback": lambda *_: None,
        "progress": False,
    }
    return options | overrides


@pytest.mark.parametrize("engine", ["auto", "gpu"])
def test_auto_default_selects_admitted_thread_route(admittable, engine):
    reports, outputs = [], []
    result = runner.run_cases(
        admittable,
        engine=engine,
        **_streaming(callback=lambda _, case, out: outputs.append(out)),
        on_runtime=reports.append,
    )
    assert result == [None] * 4
    assert outputs == [{"value": index} for index in range(4)]
    (report,) = reports
    assert report["executor"] == "thread"
    assert report["requested_executor"] == "auto"
    assert report["refusal_reason"] is None
    assert report["reservations"]["closed"]


def test_explicit_thread_report_names_requested_executor(admittable):
    reports = []
    runner.run_cases(
        admittable,
        engine="gpu",
        gpu_transport_executor="thread",
        **_streaming(),
        on_runtime=reports.append,
    )
    assert reports[0]["requested_executor"] == "thread"


def _set(target, name, value):
    return lambda monkeypatch: monkeypatch.setattr(target, name, value)


def _refuse_lease(monkeypatch):
    def scope():
        raise access.DeviceOwnershipError("exclusive runner lease requires an idle interpreter")

    monkeypatch.setattr(pipeline, "exclusive_runner_scope", scope)


def _host_policy(monkeypatch):
    def refuse():
        raise ValueError(
            "thread pipeline requires a visible cgroup v2 memory.max of at least 24 GiB"
        )

    monkeypatch.setattr(pipeline, "_validate_host_policy", refuse)


@pytest.mark.parametrize(
    "case_overrides,options,patch,reason",
    [
        ({"Ne": 4096}, {}, None, "20,000 or 40,000"),
        ({"channeling": {}}, {}, None, "channeling"),
        ({"composition": [("Si", 0.1)]}, {}, None, "carbon"),
        ({}, {"keep_results": True}, None, "keep_results=False"),
        ({}, {"callback": None}, None, "non-retaining coordinator callback"),
        ({}, {"transport_only": True}, None, "without capture or directions"),
        ({}, {"on_case_error": lambda *_: True}, None, "abort-on-error"),
        ({}, {"engine": "cpu"}, None, "requires a GPU engine"),
        ({}, {"max_workers": 0}, None, "2 or 4 workers"),
        ({}, {"max_workers": 6}, None, "2 or 4 workers"),
        ({}, {}, _host_policy, "memory.max"),
        ({}, {}, _set(pipeline, "host_headroom_bytes", lambda: 0), "host headroom"),
        ({}, {}, _set(runner._RESOURCE_POLICY, "gpu", False), "requires a GPU engine"),
        ({}, {}, _refuse_lease, "idle interpreter"),
        (
            {},
            {},
            _set(sys, "_is_gil_enabled", lambda: False),
            "standard GIL-enabled Python build",
        ),
    ],
)
def test_auto_falls_back_to_process_with_reason(
    admittable, monkeypatch, case_overrides, options, patch, reason
):
    if patch is not None:
        patch(monkeypatch)
    monkeypatch.setattr(
        pipeline, "_run_thread_pipeline", lambda *a, **k: pytest.fail("thread route ran")
    )
    reports = []
    cases = [{**case, **case_overrides} for case in admittable]
    run_options = _streaming(**options)
    with pytest.raises(_ProcessRoute):
        runner.run_cases(cases, on_runtime=reports.append, **run_options)
    (report,) = reports
    assert report["executor"] == "process"
    assert report["requested_executor"] == "auto"
    assert reason in report["fallback_reason"]
    assert "engine" in report and "effective_workers" in report


def test_explicit_process_never_consults_thread_admission(admittable, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("explicit process consulted thread admission")

    monkeypatch.setattr(pipeline, "admit_cuda_thread_pipeline", forbidden)
    reports = []
    with pytest.raises(_ProcessRoute):
        runner.run_cases(
            admittable, gpu_transport_executor="process", on_runtime=reports.append, **_streaming()
        )
    assert reports == []
    plan = runner.runtime_plan(admittable, 2, gpu_transport_executor="process")
    assert "executor" not in plan and "fallback_reason" not in plan


def test_invalid_executor_value_is_refused():
    with pytest.raises(ValueError, match="'auto', 'process' or 'thread'"):
        runner.run_cases([], gpu_transport_executor="threads")


def test_auto_runtime_plan_reports_resolution(admittable):
    plan = runner.runtime_plan(admittable, 2)
    assert plan["executor"] == "thread"
    assert plan["requested_executor"] == "auto"
    fallback = runner.runtime_plan([{**case, "Ne": 4096} for case in admittable], 2)
    assert fallback["executor"] == "process"
    assert fallback["requested_executor"] == "auto"
    assert "20,000 or 40,000" in fallback["fallback_reason"]
    assert fallback["engine"] in ("gpu-pipeline", "serial")


def test_auto_payload_gate_aborts_without_downgrade(admittable, monkeypatch, integrated):
    monkeypatch.setattr(pipeline, "_CUDA_BUDGET", pipeline.ThreadPipelineBudget(64, 512, (33, 64)))
    reports = []
    with pytest.raises(ValueError, match="payload 32 bytes is outside") as raised:
        runner.run_cases(
            admittable[:1],
            **_streaming(callback=lambda *_: pytest.fail("refused payload delivered")),
            on_runtime=reports.append,
        )
    assert any("never downgrades" in note for note in raised.value.__notes__)
    assert integrated.ledger.snapshot().closed
    assert "photons" not in integrated.events
    (report,) = reports
    assert report["requested_executor"] == "auto"
    assert "payload 32 bytes is outside" in report["refusal_reason"]


def test_auto_missing_fixture_field_falls_back(admittable):
    cases = [{k: v for k, v in case.items() if k != "E_cut_lines_keV"} for case in admittable]
    plan = runner.runtime_plan(cases, 2)
    assert plan["executor"] == "process"
    assert "E_cut_lines_keV" in plan["fallback_reason"]


def test_auto_infeasible_host_budget_falls_back(admittable, monkeypatch):
    budget = pipeline.ThreadPipelineBudget(1 << 60, 512, (32, 32))
    from pyrite.montecarlo.runner import pool

    monkeypatch.setattr(pipeline, "_CUDA_BUDGET", budget)
    monkeypatch.setattr(pipeline, "host_headroom_bytes", lambda: 1 << 62)
    # The fixture stubs the ledger; this refusal comes from the real one.
    monkeypatch.setattr(pipeline, "_pipeline_host_ledger", pool._pipeline_host_ledger)
    plan = runner.runtime_plan(admittable, 2)
    assert plan["executor"] == "process"
    assert "scorer reservation" in plan["fallback_reason"]


@pytest.mark.parametrize("progress", [True, False])
def test_auto_thread_route_honors_progress(admittable, monkeypatch, progress):
    updates = []

    class Bar:
        def update(self, count):
            updates.append(count)

        def close(self):
            updates.append("closed")

    monkeypatch.delenv("PYRITE_LOCAL_DASHBOARD", raising=False)
    monkeypatch.setattr(scheduling, "_progress_bar", lambda **_: Bar())
    runner.run_cases(admittable, **_streaming(progress=progress))
    assert updates == ([1, 1, 1, 1, "closed"] if progress else [])
