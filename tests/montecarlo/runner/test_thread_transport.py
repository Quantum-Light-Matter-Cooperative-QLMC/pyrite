"""Focused ownership, context and pending-payload tests (no accelerator required)."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Barrier, get_ident, local
from types import SimpleNamespace

import numba
import numpy as np
import pytest

from pyrite import _backend
from pyrite._device_access import (
    DeviceOwnershipError,
    cpu_transport_worker_active,
    cpu_transport_worker_scope,
    require_device_access,
)
from pyrite._physics_fallback import _AUDIT, FallbackAudit
from pyrite.montecarlo import runner
from pyrite.montecarlo.realization import core_pin_override, effective_core_pin
from pyrite.montecarlo.runner import _thread_transport, case_tables, recovery
from pyrite.montecarlo.transport import hard_radiative
from pyrite.montecarlo.transport._host_array_claims import active_transport_reservation
from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)


@pytest.fixture(autouse=True)
def explicit_core_pin(monkeypatch):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "per-electron")


@pytest.fixture
def ledger():
    return HostReservationLedger(100, 10, headroom=lambda: 100)


@pytest.fixture
def thread_mask(monkeypatch):
    mask = local()
    monkeypatch.setattr(numba, "get_num_threads", lambda: getattr(mask, "count", 3))
    monkeypatch.setattr(numba, "set_num_threads", lambda count: setattr(mask, "count", count))
    return mask


def test_role_is_task_local_and_resets_after_error():
    def worker():
        def fail():
            with cpu_transport_worker_scope():
                require_device_access("probe a device")

        with pytest.raises(DeviceOwnershipError, match="probe"):
            fail()
        assert not cpu_transport_worker_active()
        require_device_access("probe a device")

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(worker).result(timeout=5)
        require_device_access("probe a device")


@pytest.mark.parametrize(
    "method,args",
    [
        ("synchronize", ()),
        ("release_memory", ()),
        ("set_memory_limit", (0.5,)),
        ("set_memory_limit_bytes", (1024,)),
        ("memory_limit_bytes", ()),
        ("device_bytes_outside_pool", ()),
        ("allocator_stats", ()),
    ],
)
def test_cupy_methods_refuse_before_touching_device(method, args):
    # No cp attribute: any unguarded device action would raise AttributeError.
    backend = object.__new__(_backend.CuPyBackend)
    with cpu_transport_worker_scope():
        with pytest.raises(DeviceOwnershipError, match="CPU transport worker"):
            getattr(backend, method)(*args)


def test_probe_and_backend_switch_refused():
    def switch():
        with runner._cpu_spectrum_backend():
            pytest.fail("global backend switch entered")

    with cpu_transport_worker_scope():
        with pytest.raises(DeviceOwnershipError, match="probe a CuPy"):
            _backend.select_cupy_backend()
        with pytest.raises(DeviceOwnershipError, match="switch process-wide"):
            switch()
        assert _backend.select_backend("cpu").name == "cpu"


def test_gpu_oom_on_worker_does_not_release_pool(monkeypatch):
    class InjectedOOM(RuntimeError):
        pass

    def transport(_resident):
        raise InjectedOOM("injected device failure")

    def forbidden():
        pytest.fail("worker attempted device cleanup")

    monkeypatch.setattr(runner, "_is_gpu_oom", lambda error: isinstance(error, InjectedOOM))
    monkeypatch.setattr(runner, "BACKEND", SimpleNamespace(release_memory=forbidden))
    with cpu_transport_worker_scope():
        with pytest.raises(DeviceOwnershipError, match="recover a GPU transport") as caught:
            recovery.transport_with_recovery(transport, False)
    assert isinstance(caught.value.__context__, InjectedOOM)


@pytest.mark.usefixtures("thread_mask")
def test_fresh_context_and_owned_handoff(monkeypatch, ledger):
    sentinel = ContextVar("test_sentinel")
    gate = Barrier(2, timeout=5)
    seen = []
    owner = get_ident()

    def transport(case, record_timing, **kwargs):
        assert get_ident() != owner
        assert cpu_transport_worker_active()
        assert effective_core_pin() == "per-electron"
        assert numba.get_num_threads() == 1
        assert runner._TRANSPORT_PROGRESS.get() is None
        assert runner._SPECTRUM_PROGRESS.get() is None
        assert recovery._ENGINE.get() == "gpu"
        assert kwargs == {
            "transport_core": "per-electron",
            "engine_options": {"_complete_hard_photons": False},
        }
        audit = _AUDIT.get()
        assert isinstance(audit, FallbackAudit) and not audit.allow
        seen.append((case["seed"], sentinel.get(), audit, active_transport_reservation()))
        gate.wait()
        return {"segs": {"value": np.array([case["seed"]])}}

    monkeypatch.setattr(runner, "_transport_case", transport)
    tokens = [ledger.reserve(20, str(seed)) for seed in (1, 2)]
    progress = runner._TRANSPORT_PROGRESS.set(object())
    try:
        with core_pin_override("per-electron"), ThreadPoolExecutor(max_workers=2) as pool:
            futures = []
            for seed, token in enumerate(tokens, 1):
                context_token = sentinel.set(seed * 10)
                try:
                    task = _thread_transport.prepare_thread_transport({"seed": seed}, token)
                finally:
                    sentinel.reset(context_token)
                futures.append(pool.submit(task))
            results = [future.result(timeout=5) for future in futures]
            for seed, result in enumerate(results, 1):
                assert result.finish()["segs"]["value"].tolist() == [seed]
                with pytest.raises(ReservationInvariantError, match="already consumed"):
                    result.finish()
        assert runner._TRANSPORT_PROGRESS.get() is not None
    finally:
        runner._TRANSPORT_PROGRESS.reset(progress)
    assert _AUDIT.get() is None
    assert sorted((seed, value) for seed, value, *_ in seen) == [(1, 10), (2, 20)]
    assert seen[0][2] is not seen[1][2]
    assert {row[3] for row in seen} == set(tokens)
    for token in tokens:
        token.release()
    ledger.close()


@pytest.mark.usefixtures("thread_mask")
def test_worker_failure_restores_native_mask(monkeypatch, ledger):
    token = ledger.reserve(20, "failure")

    def fail(*args, **kwargs):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(runner, "_transport_case", fail)
    with core_pin_override("per-electron"), ThreadPoolExecutor(max_workers=1) as pool:
        task = _thread_transport.prepare_thread_transport({"seed": 1}, token)
        with pytest.raises(RuntimeError, match="injected failure"):
            pool.submit(task).result(timeout=5)
        assert pool.submit(numba.get_num_threads).result(timeout=5) == 3
        assert not pool.submit(cpu_transport_worker_active).result(timeout=5)
    token.release()
    ledger.close()


@pytest.mark.parametrize(
    "options,match",
    [
        ({"math": "fast"}, "reproducible"),
        ({"transport_realization": {}}, "transport_realization"),
        ({"line_grid_policy": {}}, "line_grid_policy"),
        ({"adaptive_precision": {}}, "adaptive_precision"),
        ({"pair_production_model": "test"}, "pair_production_model"),
        ({"long_offsets_fs": np.array([0.0])}, "long_offsets_fs"),
    ],
)
def test_refuse_unqualified_phase_routes(options, match):
    with core_pin_override("per-electron"):
        with pytest.raises(ValueError, match=match):
            _thread_transport.validate_worker_case(options)


def test_handoff_completes_only_on_coordinator(monkeypatch):
    case = {"seed": 9, "radiative_model": "bremslib-soft-hard"}
    table = SimpleNamespace(atomic_number=6, key="key", digest="sha")
    segments = {"radiative": {"bremslib_tables": (("C", 6, "key", "sha"),)}}
    owner = get_ident()
    completed = []

    def complete(rows, tables, seed, *, _array_module):
        assert get_ident() == owner
        assert _array_module is np
        assert tables["C"] is table and seed == 9
        rows["hard_radiative_direction"] = np.zeros((1, 3))
        completed.append(seed)

    monkeypatch.setattr(case_tables, "_case_bremslib_tables", lambda case: {"C": table})
    monkeypatch.setattr(hard_radiative, "complete_hard_radiative_events", complete)
    pending = _thread_transport.PendingThreadTransport(case, {"segs": segments}, owner)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(DeviceOwnershipError, match="coordinator"):
            pool.submit(pending.finish).result(timeout=5)
    assert completed == []
    assert pending.finish()["segs"] is segments
    assert completed == [9]
    with pytest.raises(ReservationInvariantError, match="already consumed"):
        pending.finish()


def test_changed_table_refused_before_completion(monkeypatch):
    case = {"seed": 9, "radiative_model": "bremslib-soft-hard"}
    segments = {"radiative": {"bremslib_tables": (("C", 6, "key", "old"),)}}
    table = SimpleNamespace(atomic_number=6, key="key", digest="new")
    monkeypatch.setattr(case_tables, "_case_bremslib_tables", lambda case: {"C": table})
    monkeypatch.setattr(
        hard_radiative, "complete_hard_radiative_events", lambda *args: pytest.fail("completed")
    )
    pending = _thread_transport.PendingThreadTransport(case, {"segs": segments}, get_ident())
    with pytest.raises(ReservationInvariantError, match="identity changed"):
        pending.finish()
    with pytest.raises(ReservationInvariantError, match="already consumed"):
        pending.finish()


def test_device_array_rejected_without_conversion():
    class DeviceArray:
        @property
        def __cuda_array_interface__(self):
            pytest.fail("device interface was evaluated")

    with pytest.raises(DeviceOwnershipError, match="returned a device array"):
        _thread_transport._assert_host_payload({"segs": {"x": [DeviceArray()]}})


def test_context_only_core_pin_cannot_change_process_baseline(monkeypatch):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "auto")
    with core_pin_override("per-electron"):
        with pytest.raises(ValueError, match="explicit per-electron"):
            _thread_transport.validate_worker_case({})
