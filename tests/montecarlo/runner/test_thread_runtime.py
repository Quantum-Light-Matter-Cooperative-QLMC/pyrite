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


@pytest.mark.parametrize("raw", ["0", "9", "two", ""])
def test_scorer_lanes_rejects_invalid_counts(monkeypatch, raw):
    monkeypatch.setenv("PYRITE_MC_SCORER_LANES", raw)
    with pytest.raises(ValueError, match="PYRITE_MC_SCORER_LANES"):
        _thread_runtime.scorer_lanes()


def test_scorer_lanes_default_to_one(monkeypatch):
    monkeypatch.delenv("PYRITE_MC_SCORER_LANES", raising=False)
    assert _thread_runtime.scorer_lanes() == 1


def test_several_lanes_refuse_the_gil(native_runtime):
    with pytest.raises(ValueError, match="free-threaded"):
        _thread_runtime.validate_thread_runtime(4, 2)


def test_free_threading_is_refused_outside_the_history_route(native_runtime, monkeypatch):
    monkeypatch.setattr(_thread_runtime.sys, "_is_gil_enabled", lambda: False)
    monkeypatch.setenv("PYRITE_EXPERIMENTAL_FREE_THREADING", "1")
    with pytest.raises(ValueError, match="GIL-enabled"):
        _thread_runtime.validate_thread_runtime(4)
    with pytest.raises(ValueError, match="GIL-enabled"):
        _thread_runtime.validate_thread_runtime(4, 2)


@pytest.mark.parametrize("lanes", [1, 2])
def test_free_threaded_history_route_requires_opt_in(native_runtime, monkeypatch, lanes):
    monkeypatch.setattr(_thread_runtime.sys, "_is_gil_enabled", lambda: False)
    monkeypatch.delenv("PYRITE_EXPERIMENTAL_FREE_THREADING", raising=False)
    with pytest.raises(ValueError, match="PYRITE_EXPERIMENTAL_FREE_THREADING=1"):
        _thread_runtime.validate_thread_runtime(4, lanes, free_threading=True)
    monkeypatch.setenv("PYRITE_EXPERIMENTAL_FREE_THREADING", "1")
    assert _thread_runtime.validate_thread_runtime(4, lanes, free_threading=True) == "omp"


def test_each_lane_needs_its_own_cpu(native_runtime, monkeypatch):
    monkeypatch.setattr(_thread_runtime.sys, "_is_gil_enabled", lambda: False)
    monkeypatch.setenv("PYRITE_EXPERIMENTAL_FREE_THREADING", "1")
    with pytest.raises(ValueError, match="usable CPUs"):
        _thread_runtime.validate_thread_runtime(6, 3, free_threading=True)
