"""Fail-closed native runtime checks, without starting a native thread pool."""

from types import SimpleNamespace

import numba
import pytest
import threadpoolctl

from pyrite.montecarlo.runner import _thread_runtime


@pytest.fixture
def native_runtime(monkeypatch):
    monkeypatch.setattr(_thread_runtime.sys, "_is_gil_enabled", lambda: True)
    monkeypatch.setattr(_thread_runtime, "_usable_cpus", lambda: 8)
    for name in _thread_runtime._NATIVE_THREAD_ENV:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("NUMBA_THREADING_LAYER", "threadsafe")
    monkeypatch.setattr(
        numba, "config", SimpleNamespace(THREADING_LAYER="threadsafe", NUMBA_NUM_THREADS=1)
    )
    monkeypatch.setattr(numba, "get_num_threads", lambda: 1)
    monkeypatch.setattr(numba, "threading_layer", lambda: "omp")
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info", lambda: [{"internal_api": "openblas", "num_threads": 1}]
    )


def test_native_preflight_accepts_verified_omp(native_runtime):
    assert _thread_runtime.validate_thread_runtime(4) == "omp"


def test_workqueue_is_refused(native_runtime, monkeypatch):
    monkeypatch.setattr(numba, "threading_layer", lambda: "workqueue")
    with pytest.raises(ValueError, match="workqueue"):
        _thread_runtime.validate_thread_runtime(2)


def test_native_pool_oversubscription_refused(native_runtime, monkeypatch):
    monkeypatch.setattr(
        threadpoolctl, "threadpool_info", lambda: [{"internal_api": "openblas", "num_threads": 4}]
    )
    with pytest.raises(ValueError, match="openblas has 4"):
        _thread_runtime.validate_thread_runtime(2)


def test_preflight_requires_explicit_environment(native_runtime, monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS")
    with pytest.raises(ValueError, match="OMP_NUM_THREADS=1"):
        _thread_runtime.validate_thread_runtime(2)


def test_preflight_leaves_coordinator_cpu(native_runtime):
    with pytest.raises(ValueError, match=r"workers \+ 1 usable CPUs"):
        _thread_runtime.validate_thread_runtime(8)
