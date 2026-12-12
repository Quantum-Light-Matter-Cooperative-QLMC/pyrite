"""Bounded CPU execution of the lockstep core, after common pass preparation.

Each task owns only its mutable entrance state, generator and fixed scratch.
The coordinator owns the tables, binds the run limits and collects compact
results in block order. No worker enters the case runner or scores a spectrum.
"""

import gc
import warnings
from collections import deque
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from threading import local

from ..._device_access import cpu_transport_worker_scope
from .._lockstep import LOCKSTEP_BLOCK_SIZE
from ._host_array_claims import transport_reservation_scope
from ._host_reservations import HostReservationLedger, _clear_error_frames
from .host_memory import HostMemoryResourceError, host_headroom_bytes


@dataclass
class _Request:
    workers: int
    worker_bytes: int
    active: int = 1
    peak_reserved: int = 0
    peak_claimed: int = 0
    prior_replay: tuple[tuple, int] | None = None
    completed_replay: tuple[tuple, int] | None = None
    stopping_identity: tuple[tuple[str, str], ...] | None = None
    elastic_identity: tuple[tuple[tuple[str, str], ...], ...] | None = None

    def record(self, total: int) -> dict[str, int | str]:
        return {
            "route": "thread" if self.active > 1 else "serial",
            "transport_core": "lockstep",
            "cpu_workers": self.active,
            "shards": (total + LOCKSTEP_BLOCK_SIZE - 1) // LOCKSTEP_BLOCK_SIZE,
            "shard_electrons": min(total, LOCKSTEP_BLOCK_SIZE),
            "peak_reserved_bytes": self.peak_reserved,
            "peak_claimed_bytes": self.peak_claimed,
        }


_REQUEST: ContextVar[_Request | None] = ContextVar("lockstep_pool", default=None)
_POOLED: ContextVar[bool] = ContextVar("lockstep_pooled", default=False)
_COMPLETED_REPLAY = local()


def in_pool_worker() -> bool:
    """True inside a pool task, whose scratch is released before the coordinator reads it."""
    return _POOLED.get()


def lockstep_request() -> _Request | None:
    """The coordinator's request for the current call."""
    return _REQUEST.get()


@contextmanager
def lockstep_workers(workers: int, worker_bytes: int) -> Generator[_Request]:
    """Scope one call, including a one-block case and any step-budget retries."""
    request = _Request(workers, worker_bytes, prior_replay=getattr(_COMPLETED_REPLAY, "last", None))
    token = _REQUEST.set(request)
    try:
        yield request
        # Keep one completed case per caller thread. Worker attempts and failed
        # calls never publish evidence for the next request.
        if request.completed_replay is not None:
            _COMPLETED_REPLAY.last = request.completed_replay
    finally:
        _REQUEST.reset(token)


def check_lockstep_scratch(size: int) -> None:
    """Enforce the thread ceiling even when one block runs on the caller."""
    request = _REQUEST.get()
    if request is not None and size > request.worker_bytes:
        raise HostMemoryResourceError("lockstep worker_memory", size, request.worker_bytes)


def _worker(run_block, lo, hi, token):
    _POOLED.set(True)  # Each task runs in its own copied context.
    with cpu_transport_worker_scope(), transport_reservation_scope(token):
        try:
            return run_block(lo, hi)
        except BaseException as error:
            # A Future retains the full traceback. Drop finished frames holding
            # scratch arrays before returning ownership to the coordinator.
            _clear_error_frames(error)
            raise


def _ordered(pool, ledger, run_block, total, workers, worker_bytes):
    """Keep at most one reservation per worker, including ready results."""
    pending = deque()
    start = 0
    try:
        while start < total or pending:
            while start < total and len(pending) < workers:
                try:
                    token = ledger.reserve(worker_bytes, "lockstep block")
                except HostMemoryResourceError as error:
                    if pending:
                        break  # Drain before trying again with fresh headroom.
                    # Retained rows can reduce headroom during the run. Try
                    # one block with the remaining budget and its usual checks.
                    token = ledger.reserve(error.available_bytes, "lockstep block")
                stop = min(total, start + LOCKSTEP_BLOCK_SIZE)
                # Even failed submission can queue work before starting a thread.
                pending.append((token, start, stop, None))
                future = pool.submit(copy_context().run, _worker, run_block, start, stop, token)
                pending[-1] = (token, start, stop, future)
                start = stop
            token, lo, hi, future = pending[0]
            value = future.result()
            if token.claimed_bytes:
                gc.collect()
            token.release()
            pending.popleft()
            yield lo, hi, value
            del value
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for token, *_ in pending:
            if token.claimed_bytes:
                gc.collect()
            token.release()
        ledger.close()


@contextmanager
def map_lockstep_blocks(run_block, total, required_bytes):
    """Yield ordered results without changing the block width on memory pressure."""
    request = _REQUEST.get()
    workers = 1
    if request is not None:
        check_lockstep_scratch(required_bytes)
        available = host_headroom_bytes()
        if available < required_bytes:
            raise HostMemoryResourceError("lockstep block", required_bytes, available)
        count = (total + LOCKSTEP_BLOCK_SIZE - 1) // LOCKSTEP_BLOCK_SIZE
        wanted = min(count, request.workers)
        workers = min(wanted, max(1, available // request.worker_bytes))
        if workers < wanted:
            warnings.warn(
                f"HostResources(cpu_workers={request.workers}) reduced to {workers}: "
                f"lockstep worker_memory={request.worker_bytes} B, available={available} B",
                RuntimeWarning,
                stacklevel=3,
            )
        request.active = workers

    if request is None or workers <= 1:
        yield (
            (
                lo,
                min(total, lo + LOCKSTEP_BLOCK_SIZE),
                run_block(lo, min(total, lo + LOCKSTEP_BLOCK_SIZE)),
            )
            for lo in range(0, total, LOCKSTEP_BLOCK_SIZE)
        )
        return

    ledger = HostReservationLedger(available, 0)
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pyrite-lockstep")
    results = _ordered(pool, ledger, run_block, total, workers, request.worker_bytes)
    try:
        yield results
    finally:
        results.close()
        snapshot = ledger.snapshot()
        request.peak_reserved = snapshot.peak_reserved_bytes
        request.peak_claimed = snapshot.peak_claimed_bytes
