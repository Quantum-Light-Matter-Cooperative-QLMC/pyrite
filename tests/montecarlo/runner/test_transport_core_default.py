"""Which transport core a run gets, and where it is allowed to run.

``transport_core="auto"`` is the shipped default, so these pin the policy that
decides for a caller: the electron count, the groove, whether this process has a
CUDA device, and the ``PYRITE_MC_TRANSPORT_CORE`` pin. They also pin the routing
that follows from it -- device transport stays in the driver process, and every
worker pool is nailed to the CPU core, because the one thing the single-context
design cannot survive is a pool of CUDA contexts.

No GPU required: the device probe is patched, since what is under test is the
decision, not the kernel (``test_transport_per_electron.py`` owns the kernel).
"""

import os

import numpy as np
import pytest

from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import scheduling
from pyrite.montecarlo.transport import (
    CUDA_TRANSPORT_MIN_ELECTRONS,
    resolve_transport_core,
)


@pytest.fixture
def cuda(monkeypatch):
    """Answer the device probe without a device."""

    def _set(available=True):
        # resolve_transport_core resolves _cuda_transport_available in its own
        # module (transport.batching), not the package re-export.
        monkeypatch.setattr(
            "pyrite.montecarlo.transport.batching._cuda_transport_available",
            lambda: available,
        )

    return _set


def _case(Ne=4000, Ne_brem=None, **extra):
    return dict(Ne=Ne, Ne_brem=Ne if Ne_brem is None else Ne_brem, **extra)


# ---- the policy ------------------------------------------------------------


def test_auto_takes_the_device_above_the_threshold(cuda):
    cuda(True)
    assert resolve_transport_core("auto", CUDA_TRANSPORT_MIN_ELECTRONS + 1) == "cuda"


@pytest.mark.parametrize("Ne", [1, 450, CUDA_TRANSPORT_MIN_ELECTRONS])
def test_auto_keeps_the_cpu_core_at_or_below_the_threshold(cuda, Ne):
    # Strictly above: at the crossover the launch overhead has not been paid off,
    # so the boundary electron count stays on the core it has always used.
    cuda(True)
    assert resolve_transport_core("auto", Ne) == "lockstep"


def test_auto_keeps_the_cpu_core_without_a_device(cuda):
    cuda(False)
    assert resolve_transport_core("auto", 100_000) == "lockstep"


@pytest.mark.parametrize("available,expected", [(False, "lockstep"), (True, "cuda")])
def test_grooved_auto_uses_the_same_threshold(cuda, available, expected):
    cuda(available)
    assert resolve_transport_core("auto", 100_000, groove=object()) == expected
    assert (
        resolve_transport_core("auto", CUDA_TRANSPORT_MIN_ELECTRONS, groove=object()) == "lockstep"
    )


@pytest.mark.parametrize("core", ["lockstep", "per-electron", "cuda"])
def test_an_explicit_core_is_never_substituted(cuda, core):
    # Including "cuda" with no device: an explicit request must fail loudly
    # downstream, not fall back into a different sampler behind the caller.
    cuda(False)
    assert resolve_transport_core(core, 10) == core


def test_an_unknown_core_is_rejected():
    with pytest.raises(ValueError, match="transport_core"):
        resolve_transport_core("gpu", 10)


# ---- the process-wide pin --------------------------------------------------


def test_env_pin_forces_the_cpu_core_above_the_threshold(cuda, monkeypatch):
    cuda(True)
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
    assert resolve_transport_core("auto", 100_000) == "lockstep"


def test_env_pin_overrides_an_explicit_request(cuda, monkeypatch):
    # The pin exists to reproduce a run without editing call sites, so it has to
    # win over the call site too.
    cuda(True)
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "cuda")
    assert resolve_transport_core("lockstep", 10) == "cuda"


def test_env_pin_is_validated(monkeypatch):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "gpu")
    with pytest.raises(ValueError, match="PYRITE_MC_TRANSPORT_CORE"):
        resolve_transport_core("auto", 10)


def test_empty_env_pin_is_ignored(cuda, monkeypatch):
    cuda(True)
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "")
    assert resolve_transport_core("auto", 100_000) == "cuda"


# ---- the pin a worker process gets -----------------------------------------


@pytest.fixture
def worker_init(monkeypatch):
    """``_worker_init`` in-process, minus the renice it would otherwise apply to
    the pytest process itself (``os.nice`` only goes one way for non-root)."""
    monkeypatch.setattr(os, "nice", lambda _increment: 0, raising=False)

    def run(inherited):
        monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", inherited)
        runner._worker_init()
        return os.environ["PYRITE_MC_TRANSPORT_CORE"]

    return run


@pytest.mark.parametrize("inherited", ["", "auto", "cuda"])
def test_a_worker_is_kept_off_the_device(worker_init, inherited):
    # One CUDA context per process: whatever a worker inherited, it must not be
    # the one that resolves onto the card.
    assert worker_init(inherited) == "lockstep"


@pytest.mark.parametrize("inherited", ["lockstep", "per-electron"])
def test_a_worker_honors_an_inherited_cpu_core(worker_init, inherited):
    # Redirecting these too made the pin a no-op for every pooled run, so a sweep
    # pinned to per-electron transported on lockstep and looked identical to one
    # that had never been pinned at all.
    assert worker_init(inherited) == inherited


# ---- what a case resolves to ----------------------------------------------


def test_a_case_counts_both_electron_populations(cuda):
    # One transport serves lines and brem, so what matters is the wider of the
    # two -- a case can cross the threshold on its brem count alone.
    cuda(True)
    assert runner._case_transport_core(_case(Ne=10, Ne_brem=4000)) == "cuda"
    assert runner._case_transport_core(_case(Ne=4000, Ne_brem=10)) == "cuda"
    assert runner._case_transport_core(_case(Ne=10, Ne_brem=10)) == "lockstep"


def test_a_grooved_case_uses_the_device_core(cuda):
    cuda(True)
    assert runner._case_transport_core(_case(groove_spacing_ang=1.0e4)) == "cuda"


def test_coupled_grooved_case_keeps_the_cpu_route(cuda, monkeypatch):
    cuda(True)
    case = _case(groove_spacing_ang=1.0e4, radiative_model="bremslib-soft-hard")
    assert runner._case_transport_core(case) == "lockstep"
    assert runner._case_transport_core(case, "per-electron") == "per-electron"
    assert not runner._cuda_transport_run([case])
    with pytest.raises(ValueError, match="grooved coupled BremsLib transport requires a CPU core"):
        runner._case_transport_core(case, "cuda")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "cuda")
    with pytest.raises(ValueError, match="grooved coupled BremsLib transport requires a CPU core"):
        runner._case_transport_core(case)


def test_a_case_honors_an_explicit_request(cuda):
    cuda(True)
    assert runner._case_transport_core(_case(), "lockstep") == "lockstep"


def test_an_empty_case_resolves(cuda):
    # runtime_plan reports on cases[0] and is called with partial dicts.
    cuda(True)
    assert runner._case_transport_core({}) == "lockstep"


def test_a_run_moves_to_the_device_only_when_every_case_does(cuda):
    # Mixed runs keep the pipeline: taking it away would strand the CPU-core
    # cases in the driver with nothing overlapping them.
    cuda(True)
    assert runner._cuda_transport_run([_case(), _case()])
    assert not runner._cuda_transport_run([_case(), _case(Ne=10)])
    assert not runner._cuda_transport_run([])


# ---- routing ---------------------------------------------------------------


@pytest.mark.parametrize("groove_spacing_ang", [None, 1.0e4])
def test_runtime_plan_reports_a_serial_device_transport(cuda, monkeypatch, groove_spacing_ang):
    cuda(True)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    plan = runner.runtime_plan(
        [_case(groove_spacing_ang=groove_spacing_ang), _case()], max_workers=8
    )
    assert plan["transport_core"] == "cuda"
    assert plan["engine"] == "serial"
    assert plan["effective_workers"] == 1


def test_runtime_plan_keeps_the_pipeline_for_cpu_transport(cuda, monkeypatch):
    cuda(True)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    # Pin the pool size instead of trusting live host RAM: _gpu_pipeline_workers
    # clamps by real available memory (see pool.py), which on a RAM-constrained
    # CI runner can cap below 2 and silently drop this to "serial" -- what's
    # under test is the engine-selection decision, not the memory admission.
    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", lambda *_args: 2)
    plan = runner.runtime_plan([_case(Ne=10), _case(Ne=10)], max_workers=8)
    assert plan["transport_core"] == "lockstep"
    assert plan["engine"] == "gpu-pipeline"


def test_pipeline_transport_workers_select_the_cpu_backend(cuda, monkeypatch):
    # Auto backend selection queries the device, so a worker that inherits it
    # holds its own context and VRAM on the driver's card (#1644).
    cuda(False)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", lambda *_args: 2)
    captured = {}

    class Started(Exception):
        pass

    def executor(**kwargs):
        captured.update(kwargs)
        raise Started

    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", executor)
    with pytest.raises(Started):
        runner.run_cases([_case(Ne=10), _case(Ne=10)], max_workers=2, progress=False)
    assert captured["initializer"] is runner._worker_init
    assert captured["initargs"] == (True, np.dtype(runner.REAL).name)
    # Spawned with the CPU backend already selected, before the driver script's
    # top-level imports run again in the worker (#1651).
    from pyrite.montecarlo._worker_bootstrap import CpuBackendSpawnContext

    assert isinstance(captured["mp_context"], CpuBackendSpawnContext)


def test_device_transport_runs_in_this_process_with_resident_segments(cuda, monkeypatch):
    # The pipeline would need a second CUDA context per worker and could not
    # return device arrays through a pickle anyway.
    cuda(True)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    monkeypatch.setattr(scheduling, "case_runtime_plan", lambda case: {})
    calls = []

    def fake_run_case(case, record_timing=False, keep_segments_on_device=False, **kwargs):
        calls.append(keep_segments_on_device)
        return {"case": case}

    monkeypatch.setattr(scheduling, "run_case", fake_run_case)

    def no_pool(*args, **kwargs):  # pragma: no cover - a pass means it is unused
        raise AssertionError("device transport must not start a worker pool")

    monkeypatch.setattr(scheduling, "_gpu_pipeline_workers", no_pool)

    out = runner.run_cases([_case(), _case()], max_workers=8, progress=False)
    assert calls == [True, True]
    assert len(out) == 2


def test_transport_only_device_run_does_not_ask_for_residency(cuda, monkeypatch):
    # Nothing consumes the segments, so keeping them on the card is pure cost.
    cuda(True)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", True)
    seen = []

    def fake_transport_case(case, record_timing=False, **kwargs):
        seen.append(kwargs.get("keep_segments_on_device", False))
        return {}

    monkeypatch.setattr(scheduling, "_transport_case", fake_transport_case)
    runner.run_cases([_case()], max_workers=8, progress=False, transport_only=True)
    assert seen == [False]


@pytest.mark.parametrize(("backend", "admitted"), [("cuda", True), ("rocm", True), ("sycl", False)])
def test_device_core_is_admitted_on_cupy_backends_only(monkeypatch, backend, admitted):
    import sys
    from types import SimpleNamespace

    from pyrite import _backend
    from pyrite.montecarlo.transport import batching

    monkeypatch.setattr(_backend, "BACKEND", SimpleNamespace(name=backend))
    kernel = SimpleNamespace(make_cuda_transport_core=None)  # no device needed
    monkeypatch.setitem(sys.modules, "pyrite.montecarlo.transport._jit_launch", kernel)
    assert batching._cuda_transport_available.__wrapped__() is admitted
