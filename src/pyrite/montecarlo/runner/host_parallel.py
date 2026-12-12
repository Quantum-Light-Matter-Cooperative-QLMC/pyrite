"""One case's histories transported on local CPU worker processes or threads (#1956).

Lockstep threads share the prepared pass and dispatch whole canonical
blocks. The calling thread assembles their results in block order, then
scores once. Worker count and host headroom never enter stream selection.

Per-electron transport splits the case into contiguous history shards
(:mod:`.history_shards`). The coordinator joins them in electron order
before scoring, preserving the serial result bit for bit. Shards finish out
of order and transport progress counts finished electrons.

Shard size follows the worker budget (#1973). A first probe shard runs alone;
its worker reports its resident set and the shard's retained row bytes, and
each later shard is cut, contiguously, to fit ``worker_bytes`` at the largest
bytes-per-electron rate seen so far. Shard boundaries never change the join.

HostResources prefers threads of this process (#1961, #2005), reusing the thread-fed GPU
pipeline's worker isolation: a fresh copy of the submitting context per task,
one native thread, no progress sink or fallback collector of its own (as a
spawned worker has none), a CPU transport worker role that refuses device
access, sealed table pins prepared on the coordinator, and the case's core
bound without the process-wide spectrum backend switch (a shard never
scores). Each running shard reserves its estimated working set, capped by
``worker_bytes``. Returned rows stay in this process, which ``memory_limit``
bounds as a whole. Cases outside the shard pins' envelope fall back to
processes at preflight only.
"""

import gc
import math
import os
import sys
import warnings
from collections.abc import Generator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import replace
from typing import Any

from .._host_limits import process_limit
from .._lockstep import LOCKSTEP_BLOCK_SIZE
from .._worker_bootstrap import CpuBackendSpawnContext
from ..transport.host_memory import HostMemoryResourceError
from .history_shards import refuse_unshardable, run_case_from_shards
from .stream_sizing import retained_nbytes
from .transport_options import captured_transport_tuning, restored_transport_tuning

#: Shards per worker: enough for load balance and progress, few enough that
#: each shard's fixed per-process setup stays small next to its transport.
SHARDS_PER_WORKER = 4
#: Electrons in the probe shard, transported alone before the fan-out to
#: measure a worker's resident set and retained bytes per electron.
PROBE_ELECTRONS = 64
#: Peak worker bytes per retained row byte. Growing row buffers hold the old
#: and the 1.5x-grown copy while copying (2.5x the rows), and the returned
#: shard is pickled while its rows are live (2x); 3x covers both with margin.
SHARD_PEAK_FACTOR = 3.0
#: #1961 measured 90–125 MiB claimed per running shard. Allow 50% over
#: the high end for scratch/replay, then add the observed row cost.
_THREAD_SCRATCH_BYTES = 192 << 20
#: Shards queued per worker beyond the running one, so sizes follow new rates.
_QUEUED_PER_WORKER = 1
_NATIVE_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def worker_budget_bytes(worker_memory: int | None) -> int:
    """Per-worker host budget: the request, else the transport-worker policy budget."""
    from .chunking import _RESOURCE_POLICY

    if worker_memory is not None:
        return int(worker_memory)
    return int(_RESOURCE_POLICY.pipeline_worker_mem_mb) * 1_000_000


def admitted_workers(requested: int, worker_bytes: int, memory_limit: int | None) -> int:
    """Workers host memory admits, at most ``requested``; warn when it clamps.

    Bounded by available host memory (``pool._mem_worker_cap``) and, with a
    ``memory_limit``, by leaving this process at least one worker budget.
    """
    from .pool import _mem_worker_cap

    cap = _mem_worker_cap(max(1, worker_bytes // 1_000_000))
    reason = "available host memory"
    if memory_limit is not None and memory_limit // worker_bytes - 1 < cap:
        cap = memory_limit // worker_bytes - 1
        reason = f"memory_limit={memory_limit} B"
    workers = max(1, min(requested, cap))
    if workers < requested:
        warnings.warn(
            f"HostResources(cpu_workers={requested}) reduced to {workers}: {reason} admits "
            f"{max(cap, 0)} transport workers of {worker_bytes} B (worker_memory) each",
            RuntimeWarning,
            stacklevel=3,
        )
    return workers


def _shard_worker_init(limit_bytes: int) -> None:
    """One native thread and a process-RSS ceiling for a transport worker."""
    for name in _NATIVE_THREAD_ENV:
        os.environ[name] = "1"
    os.environ["PYRITE_MC_HOST_LIMIT_BYTES"] = str(int(limit_bytes))
    numba = sys.modules.get("numba")
    if numba is None:
        os.environ["NUMBA_NUM_THREADS"] = "1"
    else:
        numba.set_num_threads(1)
    # The BLAS/OpenMP pools of the already-imported stack read the variables at
    # load, so cap them in place as well.
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)


def _transport_shard(
    case, start: int, stop: int, core: str, tuning=(None, None)
) -> tuple[dict[str, Any], int]:
    """A shard's raw rows and the worker's resident set after transporting it.

    ``tuning`` is the submitting call's :func:`.captured_transport_tuning`, so a
    spawned worker batches transport as the in-process run would (#1961).
    """
    from .history_shards import transport_history_shard

    with restored_transport_tuning(tuning):
        segments = transport_history_shard(case, start, stop, transport_core=core)
    return segments, _resident_bytes()


def _thread_shard(
    case, start: int, stop: int, core: str, tuning, reservation
) -> tuple[dict[str, Any], int]:
    """:func:`_transport_shard` on a pool thread, isolated as a spawned worker is.

    Runs inside its own copied context, against the coordinator's
    ``reservation``. Reports the shard's retained row bytes as its "resident
    set": the shared process baseline is not the thread's.
    """
    import numba

    from ..._device_access import cpu_transport_worker_scope
    from ..._physics_fallback import _AUDIT
    from ..realization import shard_thread_realization
    from ..transport._host_array_claims import transport_reservation_scope
    from . import _SPECTRUM_PROGRESS, _TRANSPORT_PROGRESS
    from .history_shards import transport_history_shard

    for var in (_TRANSPORT_PROGRESS, _SPECTRUM_PROGRESS, _AUDIT):
        var.set(None)  # the copied context is discarded with the task
    previous = numba.get_num_threads()  # thread-local in Numba
    numba.set_num_threads(1)
    try:
        with (
            cpu_transport_worker_scope(),
            shard_thread_realization(case),
            restored_transport_tuning(tuning),
            transport_reservation_scope(reservation),
        ):
            segments = transport_history_shard(case, start, stop, transport_core=core)
    finally:
        numba.set_num_threads(previous)
    return segments, retained_nbytes(segments)


def _resident_bytes() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


def fitted_shard_electrons(
    default: int, worker_bytes: int, baseline_bytes: int, bytes_per_electron: float
) -> int:
    """Largest shard, at most ``default``, whose expected peak fits one worker; 0 if none.

    ``baseline_bytes`` is the worker's resident set without shard rows. The
    free budget keeps ``host_headroom_bytes``'s reserve (a tenth, at most
    2 GiB), and each electron is charged ``SHARD_PEAK_FACTOR`` times its
    retained row bytes.
    """
    if bytes_per_electron <= 0:
        return default
    free = int(worker_bytes) - int(baseline_bytes)
    if free <= 0:
        return 0
    free -= min(2 << 30, free // 10)
    return min(default, int(free / (SHARD_PEAK_FACTOR * bytes_per_electron)))


class ShardSizer:
    """Cut one case's population into contiguous shards that fit a worker (#1973).

    The first cut is the probe; every observed shard updates the largest
    retained bytes per electron and worker baseline, and later cuts follow
    :func:`fitted_shard_electrons`. Sizes only shrink, so the default
    ``workers * SHARDS_PER_WORKER`` shard count is a floor.
    """

    def __init__(self, total: int, default: int, worker_bytes: int):
        self.total = int(total)
        self.default = int(default)
        self.worker_bytes = int(worker_bytes)
        self.size = min(self.default, PROBE_ELECTRONS)
        self.fitted = self.default
        self.bytes_per_electron = 0.0
        self.baseline_bytes = 0
        self.ranges: list[tuple[int, int]] = []

    @property
    def exhausted(self) -> bool:
        return bool(self.ranges) and self.ranges[-1][1] >= self.total

    def next_range(self) -> tuple[int, int]:
        """Preview the next range for admission, including a short final shard."""
        start = self.ranges[-1][1] if self.ranges else 0
        return start, min(self.total, start + self.size)

    def cut(self) -> tuple[int, int]:
        """Commit the next contiguous electron range."""
        bounds = self.next_range()
        self.ranges.append(bounds)
        return bounds

    def observe(self, start: int, stop: int, segments: dict[str, Any], resident: int) -> None:
        """Fold one finished shard into the rates; refuse when no shard can fit."""
        rows = retained_nbytes(segments)
        self.bytes_per_electron = max(self.bytes_per_electron, rows / max(stop - start, 1))
        self.baseline_bytes = max(self.baseline_bytes, int(resident) - rows)
        fitted = fitted_shard_electrons(
            self.default, self.worker_bytes, self.baseline_bytes, self.bytes_per_electron
        )
        if fitted < 1:
            raise ValueError(
                f"HostResources worker_memory={self.worker_bytes} B cannot hold a history "
                f"shard: a transport worker holds {self.baseline_bytes} B before shard rows "
                f"and needs about {SHARD_PEAK_FACTOR * self.bytes_per_electron:.0f} B per "
                "electron. Raise worker_memory"
            )
        self.fitted = min(self.fitted, fitted)
        self.size = self.fitted


def _refuse_probe(error: HostMemoryResourceError, worker_bytes: int, electrons: int):
    return ValueError(
        f"HostResources worker_memory={worker_bytes} B cannot transport a "
        f"{electrons}-electron probe shard ({error.phase}: required {error.required_bytes} B, "
        f"available {error.available_bytes} B). Raise worker_memory"
    )


def _shard_pool(workers: int, worker_bytes: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=CpuBackendSpawnContext(),
        initializer=_shard_worker_init,
        initargs=(worker_bytes,),
    )


def _thread_pool(workers: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pyrite-shard")


def _shard_table_pins(case):
    """Sealed tables shard threads read (#1961); refuse cases the pins cannot serve.

    Shard threads run as CPU transport workers, which never build or evict a
    shared table: the coordinator prepares the case's tables once, as the
    thread-fed GPU pipeline does, before any shard starts.
    """
    from ..transport._thread_table_pins import ThreadTablePins
    from ._thread_admission import _prepare_case_tables, validate_shard_thread_case

    validate_shard_thread_case(case)
    pins = ThreadTablePins()
    with pins.activate():
        _prepare_case_tables(case)
        pins.seal()
    return pins


class _ProcessRoute:
    """Shards on spawned CPU worker processes, each with its own memory budget."""

    queued_per_worker = _QUEUED_PER_WORKER

    def __init__(self, case, core, workers, worker_bytes, memory_limit):
        self.args = (case, core, captured_transport_tuning())
        self.workers, self.worker_bytes = workers, worker_bytes
        self.limit = None if memory_limit is None else memory_limit - workers * worker_bytes
        self.pool: Any = None

    @contextmanager
    def scope(self) -> Generator[None]:
        with process_limit(self.limit):
            self.pool = _shard_pool(self.workers, self.worker_bytes)
            try:
                yield
            except BaseException:
                # Running shards finish their range and exit; queued ones never start.
                self.pool.shutdown(wait=False, cancel_futures=True)
                raise
            self.pool.shutdown(wait=True)

    def submit(self, sizer: ShardSizer):
        case, core, tuning = self.args
        if core == "lockstep":
            # Explicit process benchmark only. Probe with a complete block
            # and refuse a cut through a stream if the measured fit shrinks.
            if not sizer.ranges:
                sizer.default = sizer.fitted = sizer.size = LOCKSTEP_BLOCK_SIZE
            start, stop = sizer.next_range()
            if stop < sizer.total and stop - start < LOCKSTEP_BLOCK_SIZE:
                raise ValueError("worker_memory cannot hold a full lockstep block")
        start, stop = sizer.cut()
        return self.pool.submit(_transport_shard, case, start, stop, core, tuning)

    def finished(self, future) -> tuple[dict[str, Any], int]:
        return future.result()

    def record(self) -> dict[str, Any]:
        return {"route": "process"}


class _ThreadRoute(_ProcessRoute):
    """Shards on threads of this process (#1961), one ledger envelope each in flight.

    Threads start as soon as they are submitted, so none queue: a reservation
    is held only while its shard runs. Returned rows are released from the
    ledger with their task and stay in this process, which ``memory_limit``
    bounds as a whole and the ledger's live headroom sample sees.
    """

    queued_per_worker = 0

    def __init__(self, case, core, workers, worker_bytes, memory_limit):
        from ..case import case_layers
        from .pool import _pipeline_host_ledger

        super().__init__(case, core, workers, worker_bytes, memory_limit)
        self.limit = memory_limit
        with process_limit(self.limit):
            self.pins = _shard_table_pins(case)
            # Count pinned tables in the shared baseline exactly once.
            self.ledger = _pipeline_host_ledger(resident_bytes=_resident_bytes(), scorer_bytes=0)
        self.probe_peak: int | None = None
        # Only the isolated probe gets a provisional allowance per layer.
        # Subsequent shards share the pins and use measured claims instead.
        budget = self.ledger.snapshot().budget_bytes
        self.worker_bytes = min(worker_bytes, budget - budget // 10)
        self.scratch = min(self.worker_bytes, len(case_layers(case)) * _THREAD_SCRATCH_BYTES)
        self.tokens: dict[Any, Any] = {}

    def admit_workers(self) -> None:
        """Clamp to the scoped, post-warmup ledger before opening the pool."""
        size = max(1, min(_THREAD_SCRATCH_BYTES, self.worker_bytes))
        budget = self.ledger.snapshot().budget_bytes
        cap = budget // size
        if cap < self.workers:
            warnings.warn(
                f"HostResources(cpu_workers={self.workers}) reduced to {max(1, cap)}: "
                f"available host memory after applying memory_limit={self.limit} "
                f"admits {cap} thread reservations of {size} B",
                RuntimeWarning,
                stacklevel=4,
            )
            self.workers = max(1, cap)
        if self.workers < 2:
            self.ledger.close()

    @contextmanager
    def scope(self) -> Generator[None]:
        with process_limit(self.limit), self.pins.activate():
            self.pool = _thread_pool(self.workers)
            try:
                yield
            finally:
                # A thread cannot be abandoned: no shard outlives the call.
                self.pool.shutdown(wait=True, cancel_futures=True)
                self._release_pending()
                self.ledger.close()

    def _release_pending(self) -> None:
        """Discard traceback-held arrays of failed shards only after the pool joins."""
        from ._thread_feed import _clear_error_frames

        for future, token in self.tokens.items():
            if future is not None and not future.cancelled():
                _clear_error_frames(future.exception())
            self._release(token)
        self.tokens.clear()

    @staticmethod
    def _release(token) -> None:
        # Cold Numba compilation can leave unreachable cycles holding inputs.
        # As in _thread_feed, only the finalizers can return allocation credit.
        if token.claimed_bytes:
            gc.collect()
        token.release()

    def submit(self, sizer: ShardSizer):
        case, core, tuning = self.args
        start, stop = sizer.next_range()
        rows = math.ceil(SHARD_PEAK_FACTOR * sizer.bytes_per_electron * (stop - start))
        size = min(self.worker_bytes, self.scratch + rows)
        try:
            token = self.ledger.reserve(size, "history shard")
        except HostMemoryResourceError:
            # A larger fitted range or retained rows may constrain concurrency.
            # Drain a running shard before trying again. Never wait on an empty pool.
            if self.tokens:
                return None
            raise
        # Even a failed submit can have queued the task. Retain its token
        # until shutdown confirms that no worker still uses it.
        self.tokens[None] = token
        sizer.cut()
        future = self.pool.submit(
            copy_context().run, _thread_shard, case, start, stop, core, tuning, token
        )
        self.tokens[future] = self.tokens.pop(None)
        return future

    def _fit_scratch(self, peak: int) -> None:
        """Keep room for rows and the simultaneous old and new replay grids."""
        from ..transport import DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG

        self.probe_peak = peak
        # With a small explicit ceiling, leave a quarter for growing rows
        # unless the measured probe already needs more.
        self.scratch = min(
            max(peak, self.worker_bytes * 3 // 4), max(_THREAD_SCRATCH_BYTES, 2 * peak)
        )
        case, core, (config, precision) = self.args
        config = config or DEFAULT_PER_ELECTRON_TRANSPORT_CONFIG
        grid = max(1, (self.scratch - peak) // 2)
        if grid < config.scratch_budget_bytes:
            self.args = case, core, (replace(config, scratch_budget_bytes=grid), precision)

    def finished(self, future) -> tuple[dict[str, Any], int]:
        segments, rows = future.result()
        if self.probe_peak is None:
            # Only the probe has run. Later ledger peaks include concurrent shards.
            self._fit_scratch(self.ledger.snapshot().peak_claimed_bytes)
        self._release(self.tokens[future])
        del self.tokens[future]
        return segments, rows + self.scratch

    def record(self) -> dict[str, Any]:
        snapshot = self.ledger.snapshot()
        return {
            "route": "thread",
            "probe_claimed_bytes": self.probe_peak,
            "peak_reserved_bytes": snapshot.peak_reserved_bytes,
            "peak_claimed_bytes": snapshot.peak_claimed_bytes,
        }


def _collect_shards(shard_route, sizer, workers: int, worker_bytes: int) -> dict[int, Any]:
    """Every shard's rows by index; futures and loop references die on return."""
    from . import _TRANSPORT_PROGRESS

    report = _TRANSPORT_PROGRESS.get()
    depth = workers * (1 + shard_route.queued_per_worker)
    shards: dict[int, dict[str, Any]] = {}
    # The probe runs alone; the fan-out waits for its measured rates.
    pending = {}
    if sizer.total > 0:
        pending[shard_route.submit(sizer)] = 0
    done = 0
    while pending:
        finished, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in finished:
            index = pending.pop(future)
            start, stop = sizer.ranges[index]
            try:
                segments, resident = shard_route.finished(future)
            except HostMemoryResourceError as error:
                if index:
                    raise
                raise _refuse_probe(error, worker_bytes, stop - start) from error
            sizer.observe(start, stop, segments, resident)
            shards[index] = segments
            done += stop - start
            if report is not None:
                report(done, sizer.total)
        while not sizer.exhausted and len(pending) < depth:
            future = shard_route.submit(sizer)
            if future is None:
                break
            pending[future] = len(sizer.ranges) - 1
    return shards


def _ordered_shards(case, shard_route, worker_bytes):
    """Collect the full population for a single joined scoring pass."""
    workers = shard_route.workers
    total = max(int(case["Ne"]), int(case["Ne_brem"]))
    default = max(1, math.ceil(total / (workers * SHARDS_PER_WORKER)))
    sizer = ShardSizer(total, default, shard_route.worker_bytes)
    with shard_route.scope():
        shards = _collect_shards(shard_route, sizer, workers, worker_bytes)
    return [shards.pop(index) for index in range(len(sizer.ranges))], sizer


def _admitted_route(case, core, workers, worker_bytes, memory_limit):
    """Choose before submission. Only a named thread refusal selects processes."""
    from ._thread_admission import ShardThreadRefusal

    try:
        threads = _ThreadRoute(case, core, workers, worker_bytes, memory_limit)
    except ShardThreadRefusal as error:
        workers = admitted_workers(workers, worker_bytes, memory_limit)
        process = _ProcessRoute(case, core, workers, worker_bytes, memory_limit)
        return process, {"thread_refusal": str(error)}
    threads.admit_workers()
    return threads, {}


def _parallel_lockstep(case, workers, worker_bytes, memory_limit):
    """Prepare the beam and tables once. Only the numerical core enters the pool."""
    from .. import run_case
    from ..transport._lockstep_pool import lockstep_workers
    from .history_shards import _unmarked_cpu_scope

    total = max(int(case["Ne"]), int(case["Ne_brem"]))
    with (
        process_limit(memory_limit),
        _unmarked_cpu_scope(),
        lockstep_workers(workers, worker_bytes) as request,
    ):
        output = run_case(case, transport_core="lockstep")
    return output, request.record(total)


def run_case_parallel(
    case,
    *,
    transport_core: str,
    workers: int,
    worker_bytes: int,
    memory_limit: int | None = None,
    route: str = "process",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``run_case``'s output from local shard workers, and its record.

    ``route="auto"`` selects threads for lockstep. Per-electron uses threads
    with pinned tables and processes otherwise. Explicit routes force the
    requested benchmark arm. Refuses an unshardable case before any worker
    starts. Returns ``(output, record)``; ``record`` names the worker
    and shard layout for provenance: worker and shard counts, the probe size
    and the smallest fitted ``shard_electrons``. Raises ``ValueError`` naming
    ``worker_memory`` when the probe shard does not fit one worker (before any
    other shard is submitted), or when a finished shard's measured baseline and
    row rate leave no room for one electron.
    """
    routes = {"process": _ProcessRoute, "thread": _ThreadRoute}
    if route not in routes and route != "auto":
        raise ValueError(f"route must be 'auto', 'process' or 'thread', not {route!r}")
    core = refuse_unshardable(case, transport_core)
    if core == "lockstep" and route != "process":
        return _parallel_lockstep(case, workers, worker_bytes, memory_limit)
    details = {}
    if route == "auto":
        shard_route, details = _admitted_route(case, core, workers, worker_bytes, memory_limit)
        workers = shard_route.workers
        if workers < 2:
            from .. import run_case

            with process_limit(memory_limit):
                output = run_case(case, transport_core=core)
            return output, {"route": "serial", "cpu_workers": 1, "shards": 1, **details}
    else:
        shard_route = routes[route](case, core, workers, worker_bytes, memory_limit)
    joined, sizer = _ordered_shards(case, shard_route, worker_bytes)
    with process_limit(memory_limit):
        # Consumes ``joined``: no shard row outlives the join into scoring.
        output = run_case_from_shards(case, joined, transport_core=core)
    record = {
        **details,
        **shard_route.record(),
        "cpu_workers": workers,
        "shards": len(sizer.ranges),
        "shard_electrons": sizer.fitted,
        "probe_electrons": sizer.ranges[0][1] - sizer.ranges[0][0] if sizer.ranges else 0,
    }
    return output, record
