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
    monkeypatch.setattr(_thread_run, "validate_thread_runtime", lambda workers: "tbb")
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
                return PendingThreadTransport(case, {"segs": values}, owner)

        return lambda: context.run(task)

    @access.guard_scoring_entry
    def score(case, payload, record_timing):
        assert get_ident() == owner
        assert case["_spectrum_phase_cache"] == {}
        charge_scorer_host_staging(32, "synthetic staging")
        rows.append(ref(payload["segs"]))
        events.append(f"score{case['seed']}")
        # No alias in output: the *slot* must retain transport until sync.
        return {"value": int(payload["segs"][0])}

    def sync(backend):
        access.require_device_access("drain")
        assert get_ident() == owner
        if rows:
            assert rows[-1]() is not None
        events.append("sync")

    monkeypatch.setattr(pipeline, "prepare_thread_table_pins", pins)
    monkeypatch.setattr(pipeline, "prepare_thread_transport", prepare)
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
    from numba import njit
    from numba.core.dispatcher import Dispatcher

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
