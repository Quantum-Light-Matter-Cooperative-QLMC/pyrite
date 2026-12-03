"""Internal GPU thread-pipeline qualification entry point (#1602).

No public executor or configuration selects this route. The caller supplies
experimental byte envelopes; the ledger checks known logical commitments,
not every native allocation. Keep this entry point out of checkpointed runs
until the full scientific, native-memory and failure gates have passed.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import psutil

from ..._backend import BACKEND, CuPyBackend
from ..._device_access import (
    DeviceOwnershipError,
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

    def __post_init__(self) -> None:
        for name in ("task_bytes", "scorer_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"thread pipeline requires positive integer {name}")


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

    def __init__(self, cases, callback, on_timing, on_payload):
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
        driver = _QualificationDriver(cases, callback, on_timing, on_payload)
        # Shared tables and native preflight are resident before this sample.
        resident = int(psutil.Process().memory_info().rss)
        task_bytes = (budget.task_bytes,) * len(cases)
        with pins.activate():
            ledger = _pipeline_host_ledger(
                resident_bytes=resident, scorer_bytes=budget.scorer_bytes
            )
            ready = perf_counter()
            try:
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
