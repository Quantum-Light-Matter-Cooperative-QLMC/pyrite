"""Exclusive GPU thread pipeline and its experimental CUDA admission policy."""

import os
import sys
import sysconfig
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import psutil

from ..._backend import BACKEND, REAL, BackendResourceError, CuPyBackend
from ..._device_access import (
    DeviceOwnershipError,
    cpu_transport_worker_active,
    exclusive_runner_scope,
    guard_runner_entry,
    poison_exclusive_runner,
    require_device_access,
)
from ..._energy_grid_encoding import decode_energy_grid
from ..._util.env import env_value
from ..transport._host_reservations import ReservationSnapshot
from ..transport.host_memory import _cgroup_limit_bytes, host_headroom_bytes
from ._lazy_device_imports import _complete_lazy_device_imports
from ._thread_admission import (
    prepare_thread_table_pins,
    validate_thread_pipeline_case,
    validate_thread_table_signature,
)
from ._thread_feed import ThreadFeedStats, run_thread_feed, thread_feed_poisoned
from ._thread_run import thread_run_scope
from ._thread_runtime import validate_thread_runtime
from ._thread_transport import prepare_thread_transport
from .pool import _pipeline_host_ledger


@dataclass(frozen=True, slots=True)
class ThreadPipelineBudget:
    """Explicit experimental logical-byte envelopes, not certified RSS bounds."""

    task_bytes: int
    scorer_bytes: int
    payload_bytes: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        for name in ("task_bytes", "scorer_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"thread pipeline requires positive integer {name}")
        if self.payload_bytes is not None:
            low, high = self.payload_bytes
            if type(low) is not int or type(high) is not int or not 0 < low <= high:
                raise ValueError("thread pipeline requires ordered positive payload byte bounds")


@dataclass(frozen=True, slots=True)
class ThreadPipelineReport:
    workers: int
    depth: int
    resident_bytes: int
    preparation_seconds: float
    feed_seconds: float
    completion_seconds: float
    stats: ThreadFeedStats
    reservations: ReservationSnapshot


_CUDA_BUDGET = ThreadPipelineBudget(1536 << 20, 2048 << 20, (77_489_575, 157_197_275))
_MMAP_STARTUP = b"MALLOC_MMAP_THRESHOLD_=16777216"


def _validate_host_policy() -> int:
    limit = _cgroup_limit_bytes()
    if limit is None or limit < 24 << 30:
        raise ValueError(
            "thread pipeline requires a visible cgroup v2 memory.max of at least 24 GiB"
        )
    try:
        startup = Path("/proc/self/environ").read_bytes().split(b"\0")
        glibc = os.confstr("CS_GNU_LIBC_VERSION")
    except (OSError, ValueError, AttributeError):
        startup, glibc = [], None
    thresholds = [entry for entry in startup if entry.startswith(b"MALLOC_MMAP_THRESHOLD_=")]
    overrides = (b"glibc.malloc.mmap_threshold=", b"glibc.malloc.mmap_max=")
    if (
        not glibc
        or thresholds != [_MMAP_STARTUP]
        or any(entry.startswith((b"MALLOC_MMAP_MAX_=", b"LD_PRELOAD=")) for entry in startup)
        or any(
            any(override in entry for override in overrides)
            for entry in startup
            if entry.startswith(b"GLIBC_TUNABLES=")
        )
    ):
        raise ValueError(
            "thread pipeline requires glibc with MALLOC_MMAP_THRESHOLD_=16777216 "
            "at process startup and no conflicting malloc tunables"
        )
    return limit


def _resolve_thread_workers(max_workers, *, allow_six):
    from .host_cpus import _usable_cpus

    cpus = _usable_cpus()
    workers = 4 if (cpus or 0) >= 5 else 2
    if max_workers is not None:
        workers = max_workers
    if type(workers) is int and workers == 6 and allow_six:
        if (cpus or 0) < 12:
            raise ValueError("six thread producers require at least 12 usable CPUs; request 4")
    elif type(workers) is not int or workers not in (2, 4) or (cpus or 0) <= workers:
        raise ValueError("thread pipeline requires 2 or 4 workers and one extra usable CPU")
    return workers


def admit_cuda_thread_pipeline(
    cases,
    max_workers,
    *,
    engine,
    should_stop=None,
    allow_six=True,
) -> dict[str, Any]:
    """Resolve the CUDA topology and validate cases without warming caches."""
    if engine != "gpu":
        raise ValueError("gpu_transport_executor='thread' requires engine='gpu'")
    if not sys._is_gil_enabled() or sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise ValueError("thread pipeline requires a standard GIL-enabled Python build")
    for case in cases:
        histories = case.get("Ne")
        if type(histories) is not int or histories not in (20_000, 40_000):
            raise ValueError("thread pipeline requires 20,000 or 40,000 fixed histories per case")
        validate_thread_pipeline_case(case)
        _validate_cuda_fixture(case)
    validate_thread_table_signature(cases)
    workers = _resolve_thread_workers(max_workers, allow_six=allow_six)
    with exclusive_runner_scope():
        backend = _validate_device("cuda")
        limit = _validate_host_policy()
        if workers == 6 and (
            backend.device.name != "NVIDIA GeForce RTX 5080" or REAL != np.float32
        ):
            raise ValueError("six thread producers require an RTX 5080 with FP32 arrays; request 4")
        validate_thread_runtime(workers)
    depth = 1 if should_stop is not None else workers + 2
    slots = max(1, min(depth, len(cases))) if workers == 6 else 1
    required = _CUDA_BUDGET.scorer_bytes + slots * _CUDA_BUDGET.task_bytes
    if host_headroom_bytes() < required:
        raise ValueError(f"thread pipeline requires at least {required} bytes of host headroom")
    return {
        "engine": "gpu-pipeline",
        "executor": "thread",
        "effective_workers": workers,
        "transport_prefetch_depth": depth,
        "cgroup_limit_bytes": limit,
        "budget": asdict(_CUDA_BUDGET),
        "refusal_reason": None,
    }


def resolve_auto_thread(cases, max_workers, *, engine, should_stop=None, run_options=None):
    """Single ``"auto"`` selection point: ``(admitted thread plan, None)`` or ``(None, reason)``.

    Auto uses the two- and four-worker admission envelope. Any pre-transport
    refusal selects the process route silently.
    ``run_options`` holds the ``run_cases`` options and callback the explicit
    route validates; ``None`` assumes a streaming run (planning only).
    """
    from . import _RESOURCE_POLICY
    from .scheduling import _validate_thread_run_options

    if not cases:
        return None, "no cases to run"
    if engine != "gpu" and not (engine == "auto" and _RESOURCE_POLICY.gpu):
        return None, f"thread pipeline requires a GPU engine; engine={engine!r}"
    try:
        if run_options is not None:
            options = dict(run_options)
            callback = options.pop("callback")
            _validate_thread_run_options(**options)
            if not callable(callback):
                raise ValueError("thread pipeline requires a non-retaining coordinator callback")
        plan = admit_cuda_thread_pipeline(
            cases, max_workers, engine="gpu", should_stop=should_stop, allow_six=False
        )
        _refuse_infeasible_budgets(cases)
    except (ValueError, DeviceOwnershipError, BackendResourceError) as error:
        return None, str(error)
    return {**plan, "requested_executor": "auto"}, None


def _refuse_infeasible_budgets(cases):
    """Budget refusals the thread run would only raise during its own setup.

    The host check precedes warmup, so it is necessary rather than sufficient.
    """
    from .scheduling import _most_demanding_cases, case_runtime_plan

    for demanding in _most_demanding_cases(cases):
        case_runtime_plan(demanding)
    # The constructor refuses a policy budget below one scorer plus one task.
    _pipeline_host_ledger(
        resident_bytes=int(psutil.Process().memory_info().rss),
        scorer_bytes=_CUDA_BUDGET.scorer_bytes + _CUDA_BUDGET.task_bytes,
    )


def _auto_process_plan(plan, reason):
    """Runtime diagnostics for an ``"auto"`` request resolved to the process route."""
    return {**plan, "executor": "process", "requested_executor": "auto", "fallback_reason": reason}


def resolve_executor(requested, cases, max_workers, **auto_options):
    """``(admitted auto plan, auto fallback reason)``; both None unless ``"auto"``."""
    from .scheduling import _thread_requested

    if _thread_requested(requested) or requested == "process":
        return None, None
    return resolve_auto_thread(cases, max_workers, **auto_options)


def report_auto_fallback(on_runtime, reason, cases, max_workers, engine):
    if reason is not None and on_runtime is not None:
        from .scheduling import _process_runtime_plan

        try:
            plan = _process_runtime_plan(cases, max_workers, engine)
        except BackendResourceError as error:
            # Diagnostics must not pre-empt the run's own device-budget fallback.
            plan = {"runtime_plan_error": str(error)}
        on_runtime(_auto_process_plan(plan, reason))


def _validate_cuda_fixture(case):
    # The shape of the qualified workload is identified by physical
    # capabilities, independently of the catalog alias used for the slab.
    composition = case["composition"]
    if len(composition) != 1 or composition[0][0] != "C":
        raise ValueError("thread pipeline requires a single-element carbon slab")
    qualified = {
        "E0_keV": 30.0,
        "B_ang2": 1.3,
        "thickness_ang": 1.0e4,
        "crystal_width_mm": 5.0,
        "crystal_height_mm": 5.0,
        "surface_hkl": (0, 0, 1),
        "beam_uvw": None,
        "tilt_deg": 30.0,
        "tilt_azim_deg": 0.0,
        "mosaic_fwhm_rad": None,
        "inelastic_cutoff_eV": 50.0,
        "radiative_cutoff_eV": 1000.0,
        "E_cut_lines_keV": 5.0,
        "E_cut_brem_keV": 5.0,
    }
    for name, value in qualified.items():
        if name not in case:
            raise ValueError(f"thread pipeline requires qualified fixture {name}={value!r}")
        actual = case[name]
        if name == "surface_hkl":
            actual = tuple(actual) if actual is not None else None
        if actual != value:
            raise ValueError(f"thread pipeline requires qualified fixture {name}={value!r}")
    if case.get("cxr_source", "mc") != "mc" or case.get("straggling") is not True:
        raise ValueError("thread pipeline requires joined CXR scoring with straggling")
    reflections = {(0, 0, order) for order in (-8, -6, -4, -2, 2, 4, 6, 8)}
    if {tuple(hkl) for hkl in case["hkl_list"]} != reflections or len(case["hkl_list"]) != 8:
        raise ValueError("thread pipeline requires the four fixed basal reflection families")
    line = np.linspace(1000.0, 20000.0, 400)
    brem = np.arange(1000.0, 30000.0, 1000.0)
    for name, grid in (("E_grid", line), ("E_grid_line", line), ("E_grid_brem", brem)):
        if not np.array_equal(decode_energy_grid(case[name]), grid):
            raise ValueError(f"thread pipeline requires the qualified fixed {name}")


def _validate_device(expected_backend: str = "rocm") -> CuPyBackend:
    require_device_access("admit a thread pipeline device")
    if expected_backend not in ("rocm", "cuda"):
        raise ValueError("thread pipeline checks require ROCm or CUDA")
    if not isinstance(BACKEND, CuPyBackend) or BACKEND.name != expected_backend:
        raise ValueError(
            f"thread pipeline requires CuPy backend {expected_backend!r}; found {BACKEND.name!r}"
        )
    if env_value("PYRITE_MC_BACKEND", "auto").strip().lower() != expected_backend:
        raise ValueError(
            f"thread pipeline check requires explicit PYRITE_MC_BACKEND={expected_backend}"
        )
    runtime = BACKEND.cp.cuda.runtime
    if runtime.getDeviceCount() != 1 or runtime.getDevice() != 0:
        raise ValueError("experimental thread pipeline requires exactly one visible GPU")
    return BACKEND


def _synchronize_device(backend: CuPyBackend) -> None:
    """Drain all streams on the admitted device, not just the current stream.

    CuPy keeps the host source of an upload from memory the runtime reports
    as pinned (on the gfx1151 APU: any NumPy array) in a global event watch
    list that it prunes only at its next pinned allocation. After the drain
    every such transfer is complete, so prune it here: a zero-byte request
    prunes and allocates nothing. Retirement then sees only real owners.
    """
    require_device_access("drain the thread pipeline GPU")
    runtime = backend.cp.cuda.runtime
    if runtime.getDevice() != 0:
        raise DeviceOwnershipError("thread pipeline current device changed")
    runtime.deviceSynchronize()
    backend.cp.cuda.alloc_pinned_memory(0)


def _validate_options(cases, workers, depth, callback) -> None:
    if type(workers) is not int or workers < 2 or not cases:
        raise ValueError("thread pipeline requires at least two workers and one case")
    if type(depth) is not int or depth < workers:
        raise ValueError("thread pipeline depth must be at least the worker count")
    if not callable(callback):
        raise ValueError("thread pipeline requires a non-retaining coordinator callback")


@contextmanager
def _freeze_worker_dispatch() -> Generator[None]:
    """Reject dispatcher misses before Numba can load or compile an overload."""
    from numba.core.dispatcher import Dispatcher

    compile_signature = Dispatcher.compile
    add_overload = Dispatcher.add_overload
    # add_overload is inherited: restoring must not leave a shadow behind.
    inherited = "add_overload" not in vars(Dispatcher)

    def check(dispatcher):
        if cpu_transport_worker_active():
            raise DeviceOwnershipError(
                f"thread transport reached a cold Numba dispatcher: {dispatcher.py_func.__qualname__}"
            )

    def guarded_compile(self, sig):
        check(self)
        return compile_signature(self, sig)

    def guarded_add_overload(self, cres):
        check(self)
        add_overload(self, cres)

    # The exclusive lease surrounds this process-wide patch. Other threads,
    # including unrelated direct Numba callers, keep ordinary dispatch.
    Dispatcher.compile = guarded_compile
    Dispatcher.add_overload = guarded_add_overload
    try:
        yield
    finally:
        if inherited:
            del Dispatcher.add_overload
        else:
            Dispatcher.add_overload = add_overload
        Dispatcher.compile = compile_signature


def _warm_worker_dispatch(case, check_environment):
    """Calibrate the actual worker path once, with one 64-history task."""
    histories = min(int(case["Ne"]), 64)
    calibration = dict(case, Ne=histories, Ne_brem=histories)
    task_bytes = 64 << 20
    ledger = _pipeline_host_ledger(
        resident_bytes=int(psutil.Process().memory_info().rss), scorer_bytes=1
    )
    run_thread_feed(
        ledger,
        (task_bytes,),
        workers=1,
        depth=1,
        prepare=lambda _, token: prepare_thread_transport(calibration, token),
        score=lambda *_: None,
        deliver=lambda *_: None,
        synchronize=lambda: None,
        check_environment=check_environment,
    )


class _ScoringHandoff:
    """Keep the completed mapping alive until the feed drains device readers."""

    def __init__(self, pending):
        self.pending = pending
        self.transport: Any = None

    def complete(self):
        self.transport = self.pending.finish()
        return self.transport


class _QualificationDriver:
    """Adapt the existing joined scorer and timing/delivery semantics."""

    def __init__(self, cases, callback, on_timing, on_payload, payload_bytes):
        from .scheduling import _CaseRun

        self.bar: Any = None

        self.run = _CaseRun(
            cases,
            progress_label="thread pipeline qualification",
            show_bars=False,
            callback=callback,
            should_stop=None,
            engine="gpu",
            use_gpu=True,
            keep_results=False,
            on_timing=on_timing,
            on_activity=None,
            transport_only=False,
            trajectory_capture=None,
            observation_directions=None,
            fallback_reason=None,
        )
        self.on_payload = on_payload
        self.payload_bytes = payload_bytes
        self.completion_seconds = 0.0

    def prepare(self, index, reservation):
        task = prepare_thread_transport(
            self.run.cases[index], reservation, record_timing=self.run.record_timing
        )

        def transport():
            return _ScoringHandoff(task())

        return transport

    def score(self, index, handoff):
        from .. import runner

        case = self.run.cases[index]
        self.run.activity("spectrum", index, activity_stage="waiting for transport handoff")
        start = perf_counter()
        if self.payload_bytes is not None:
            handoff.pending.check_payload_bytes(self.payload_bytes)
        transport = handoff.complete()
        self.completion_seconds += perf_counter() - start
        if self.on_payload is not None:
            self.on_payload(index, case, transport)
        # Same joined case driver and successful-path phase cache as the
        # process arm. Do not enter legacy OOM recovery: it can drop frames
        # and release pools before the feed's explicit all-stream drain.
        work = dict(case, _spectrum_phase_cache={})
        with self.run.spectrum_activity(index):
            return runner._spectrum_case(work, transport, self.run.record_timing)

    def deliver(self, index, output):
        # Timing and user hooks execute after the feed's synchronization, not
        # inside its compute error handler. Even a failing callback must not
        # leave the output retained in _CaseRun.results.
        self.run.collect_timing(index, output)
        try:
            self.run.deliver(index, output)
        finally:
            self.run.results[index] = None
        if self.bar is not None:
            self.bar.update(1)


def _run_cases_with_threads(
    cases,
    max_workers,
    *,
    engine,
    callback,
    should_stop,
    on_timing,
    on_activity,
    on_runtime,
    admitted=None,
    progress=False,
    dispatch_record=None,
    **options,
):
    from .scheduling import _validate_thread_run_options

    requested = "thread" if admitted is None else "auto"
    plan: dict[str, Any] = {"executor": None}
    diagnostics = {"dispatch_record": dispatch_record} if dispatch_record is not None else {}
    try:
        if admitted is not None:
            plan = admitted
        else:
            if engine != "gpu":
                raise ValueError("gpu_transport_executor='thread' requires engine='gpu'")
            _validate_thread_run_options(**options)
            if not callable(callback):
                raise ValueError("thread pipeline requires a non-retaining coordinator callback")
            plan = admit_cuda_thread_pipeline(
                cases, max_workers, engine=engine, should_stop=should_stop
            )
        plan = {**plan, "requested_executor": requested}
        if cases:
            report = _run_thread_pipeline(
                cases,
                workers=plan["effective_workers"],
                depth=max(plan["transport_prefetch_depth"], plan["effective_workers"]),
                budget=_CUDA_BUDGET,
                callback=callback,
                should_stop=should_stop,
                on_timing=on_timing,
                on_activity=on_activity,
                expected_backend="cuda",
                require_host_policy=True,
                # A default ("auto") run keeps the process route's case bar.
                **diagnostics,
                show_bar=progress
                and admitted is not None
                and env_value("PYRITE_LOCAL_DASHBOARD") != "1",
            )
            plan.update(asdict(report))
        else:
            plan.update(executor=None, effective_workers=0, transport_prefetch_depth=0)
    except Exception as error:
        if admitted is not None and isinstance(error, ValueError):
            # Payload-byte gate under "auto" (#1705): a completed payload
            # outside the qualified interval aborts like an explicit request.
            error.add_note(
                "gpu_transport_executor='auto' admitted the thread route, which never "
                "downgrades mid-run; rerun with gpu_transport_executor='process'"
            )
        if on_runtime is not None:
            try:
                on_runtime({**plan, "requested_executor": requested, "refusal_reason": str(error)})
            except Exception as reporting_error:
                error.add_note(f"runtime reporting failed: {reporting_error}")
        raise
    if on_runtime is not None:
        on_runtime(plan)
    return [None] * len(cases)


def _run_thread_pipeline(
    cases: Sequence[Mapping[str, Any]],
    *,
    workers: int,
    depth: int,
    budget: ThreadPipelineBudget,
    callback: Callable[[int, Any, Any], None],
    should_stop: Callable[[], bool] | None = None,
    on_timing: Callable[[dict[str, Any]], None] | None = None,
    on_payload: Callable[[int, Any, Any], None] | None = None,
    expected_backend: str = "rocm",
    on_activity: Callable[[dict[str, Any]], None] | None = None,
    require_host_policy: bool = False,
    show_bar: bool = False,
    dispatch_record=None,
) -> ThreadPipelineReport:
    """Run the real transport/scoring route for controlled qualification only.

    Inputs must remain immutable. Callbacks may record scalar diagnostics or
    digests, but cannot retain arrays, mutate cases or launch other device
    work. Any exception aborts; no process, CPU, serial or OOM retry fallback.
    CUDA contrast runs must request their backend explicitly.
    Stop predicates use a depth-one feed. The report is runtime diagnostics,
    not scientific identity. The default runner is deliberately unchanged.
    """
    _validate_options(cases, workers, depth, callback)
    if thread_feed_poisoned():
        raise DeviceOwnershipError("thread pipeline has an unresolved drain; restart process")
    from .scheduling import (
        _case_progress_label,
        _device_budget_fallback,
        _ensure_pool_limit,
        _progress_bar,
    )

    start = perf_counter()
    with thread_run_scope(workers) as check_environment:
        backend = _validate_device(expected_backend)
        if require_host_policy:
            _validate_host_policy()
        _device_budget_fallback(cases, "gpu")
        _complete_lazy_device_imports()
        pins = prepare_thread_table_pins(cases)
        _ensure_pool_limit()
        _synchronize_device(backend)
        check_environment()
        driver = _QualificationDriver(cases, callback, on_timing, on_payload, budget.payload_bytes)
        driver.run.on_activity = on_activity
        task_bytes = (budget.task_bytes,) * len(cases)
        try:
            with pins.activate():
                _warm_worker_dispatch(cases[0], check_environment)
            # Include the installed dispatcher and shared runtime in the baseline.
            resident = int(psutil.Process().memory_info().rss)
            with pins.activate(), _freeze_worker_dispatch():
                ledger = _pipeline_host_ledger(
                    resident_bytes=resident, scorer_bytes=budget.scorer_bytes
                )
                ready = perf_counter()
                if show_bar:
                    driver.bar = _progress_bar(total=len(cases), desc=_case_progress_label(cases))
                if dispatch_record is not None:
                    dispatch_record.select(
                        "gpu-pipeline",
                        workers,
                        feeder="thread",
                        depth=1 if should_stop is not None else depth,
                    )
                stats = run_thread_feed(
                    ledger,
                    task_bytes,
                    workers=workers,
                    depth=depth,
                    prepare=driver.prepare,
                    score=driver.score,
                    deliver=driver.deliver,
                    synchronize=lambda: _synchronize_device(backend),
                    should_stop=should_stop,
                    check_environment=check_environment,
                    dispatch_record=dispatch_record,
                )
        finally:
            if driver.bar is not None:
                driver.bar.close()
            # The feed retains its quarantine storage. Poison guarded
            # legacy entries too, before the exclusive lease unwinds.
            if thread_feed_poisoned():
                poison_exclusive_runner()
        report = ThreadPipelineReport(
            workers,
            1 if should_stop is not None else depth,
            resident,
            ready - start,
            perf_counter() - ready,
            driver.completion_seconds,
            stats,
            ledger.snapshot(),
        )
        driver.run.report_timing("experimental-thread-GPU-pipeline", nw=workers)
        return report


run_thread_pipeline_qualification = guard_runner_entry(_run_thread_pipeline)
