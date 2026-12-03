"""Internal GPU thread-pipeline qualification entry point (#1602).

No public executor or configuration selects this route. The caller supplies
experimental byte envelopes; the ledger checks known logical commitments,
not every native allocation. Keep this entry point out of checkpointed runs
until the full scientific, native-memory and failure gates have passed.
"""

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import psutil

from ..._backend import BACKEND, CuPyBackend
from ..._device_access import (
    DeviceOwnershipError,
    cpu_transport_worker_active,
    guard_runner_entry,
    poison_exclusive_runner,
    require_device_access,
)
from ..._util.env import env_value
from ..transport._host_reservations import ReservationSnapshot
from ._lazy_device_imports import _complete_lazy_device_imports
from ._thread_admission import prepare_thread_table_pins
from ._thread_feed import ThreadFeedStats, run_thread_feed, thread_feed_poisoned
from ._thread_run import thread_run_scope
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


def _validate_device(expected_backend: str = "rocm") -> CuPyBackend:
    require_device_access("admit a thread pipeline device")
    if expected_backend not in ("rocm", "cuda"):
        raise ValueError("thread pipeline checks require ROCm or CUDA")
    if not isinstance(BACKEND, CuPyBackend) or BACKEND.name != expected_backend:
        raise ValueError(f"thread pipeline check requires CuPy backend {expected_backend!r}")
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
    if type(workers) is not int or workers < 2 or workers > len(cases):
        raise ValueError("thread pipeline requires 2 <= workers <= number of cases")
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
            self.run.cases[index], reservation, record_timing=self.run.on_timing is not None
        )

        def transport():
            return _ScoringHandoff(task())

        return transport

    def score(self, index, handoff):
        from .. import runner

        case = self.run.cases[index]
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
        return runner._spectrum_case(work, transport, self.run.on_timing is not None)

    def deliver(self, index, output):
        # Timing and user hooks execute after the feed's synchronization, not
        # inside its compute error handler. Even a failing callback must not
        # leave the output retained in _CaseRun.results.
        self.run.collect_timing(index, output)
        try:
            self.run.deliver(index, output)
        finally:
            self.run.results[index] = None


@guard_runner_entry
def run_thread_pipeline_qualification(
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
    from .scheduling import _device_budget_fallback, _ensure_pool_limit

    start = perf_counter()
    with thread_run_scope(workers) as check_environment:
        backend = _validate_device(expected_backend)
        _complete_lazy_device_imports()
        pins = prepare_thread_table_pins(cases)
        _device_budget_fallback(cases, "gpu")
        _ensure_pool_limit()
        _synchronize_device(backend)
        check_environment()
        driver = _QualificationDriver(cases, callback, on_timing, on_payload, budget.payload_bytes)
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
                )
        finally:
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
