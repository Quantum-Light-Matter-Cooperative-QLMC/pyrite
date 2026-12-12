"""Bounded thread feed with coordinator-owned payload slots (#1602, #1962).

The caller establishes the exclusive run lease, immutable cases/table pins
and a memory envelope. Only independently owned results can outlive their
slot. Synchronization must drain *all* device readers.

Experimental scoring lanes (#2013) score ready slots concurrently, each on
its own thread, stream and scorer reservation. The coordinator still owns
admission, delivery and release; a slot retires only after its lane fence.
"""

from __future__ import annotations

import gc
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager
from contextvars import copy_context
from dataclasses import dataclass, field
from threading import Lock, get_ident
from time import perf_counter
from traceback import clear_frames
from typing import Any

from ..._device_access import DeviceOwnershipError, require_device_access, scoring_lane_scope
from ..transport._host_reservations import (
    HostReservation,
    HostReservationLedger,
    ReservationInvariantError,
)
from ..transport._scorer_host_claims import ScorerHostClaims
from ..transport.host_memory import HostMemoryResourceError


def _fatal(error: BaseException) -> bool:
    # A resource-bound violation is terminal, even with a case-error hook.
    if isinstance(error, BaseExceptionGroup):
        return any(_fatal(child) for child in error.exceptions)
    return not isinstance(error, Exception) or isinstance(
        error,
        (
            BrokenExecutor,
            DeviceOwnershipError,
            ReservationInvariantError,
            HostMemoryResourceError,
            MemoryError,
        ),
    )


def _clear_error_frames(error: BaseException | None) -> None:
    """Preserve diagnostic chains and line numbers, not array-bearing frame locals."""
    seen: set[int] = set()
    pending = [error] if error is not None else []
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if current.__traceback__ is not None:
            clear_frames(current.__traceback__)
        pending.extend(e for e in (current.__cause__, current.__context__) if e is not None)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


class _StartGate:
    """Linearize task starts and publication authorization against stop/abort."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._stopped = False
        self._failure: BaseException | None = None

    def start(self, slot: _Slot) -> bool:
        with self._lock:
            if self._stopped:
                return False
            slot.started = True
            return True

    def stop(self) -> None:
        with self._lock:
            self._stopped = True

    def abort(self, error: BaseException) -> None:
        with self._lock:
            self._stopped = True
            if self._failure is None:
                self._failure = error

    def raise_if_failed(self) -> None:
        with self._lock:
            error = self._failure
        if error is not None:
            raise error

    def accepting(self) -> bool:
        with self._lock:
            return not self._stopped


#: Runs on a new lane thread: returns its per-task scope (stream and any
#: lane-owned state), its stream fence, and a close run on the lane thread
#: after its last task.
LaneOpener = Callable[
    [],
    tuple[Callable[[], AbstractContextManager[Any]], Callable[[], None], Callable[[], None]],
]


def _open_lane(open_lane: LaneOpener):
    with scoring_lane_scope():
        stream, fence, close = open_lane()
    return get_ident(), stream, fence, close


class _Lane:
    """One persistent scoring thread with its own stream and scorer token."""

    def __init__(self, ledger: HostReservationLedger, token: HostReservation, open_lane):
        self.token = token
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="pyrite-scorer")
        try:
            opened = self.pool.submit(copy_context().run, _open_lane, open_lane).result()
            thread, self.stream, self.synchronize, self._close = opened
            ledger.assign_scorer(token, thread)
        except BaseException:
            self.pool.shutdown(wait=True)
            raise

    def submit(self, function: Callable[..., Any], *args: Any) -> Future[Any]:
        # The copied context carries the coordinator's lease marker.
        return self.pool.submit(copy_context().run, self._run, function, *args)

    def _run(self, function: Callable[..., Any], *args: Any) -> Any:
        with scoring_lane_scope(), self.stream():
            return function(*args)

    def call(self, function: Callable[..., Any], *args: Any) -> Any:
        return self.submit(function, *args).result()

    def close(self) -> None:
        """Release lane-owned state on the lane thread, then join it."""
        try:
            self.pool.submit(copy_context().run, self._close).result()
        finally:
            self.pool.shutdown(wait=True)


@dataclass
class _Slot:
    index: int
    reservation: HostReservation
    future: Future[None] | None = None
    started: bool = False
    payload: Any = None
    error: BaseException | None = None
    output: Any = None
    scorer: ScorerHostClaims | None = None
    synchronized: bool = False
    collected_cycles: bool = False
    lane: _Lane | None = None
    lane_future: Future[None] | None = None

    def run(self, gate: _StartGate, task: Callable[[], Any]) -> None:
        # A Future stores only None, never the payload or worker exception.
        # The coordinator reads the slot after Future.result() or pool join.
        if not gate.start(self):
            return
        try:
            self.payload = task()
        except BaseException as error:
            self.error = error
            if _fatal(error):
                gate.abort(error)


@dataclass(frozen=True, slots=True)
class ThreadFeedStats:
    submitted: int
    started: int
    delivered: int
    skipped: int
    peak_slots: int
    stopped: bool
    gc_collections: int = 0
    gc_reclaimed_bytes: int = 0
    gc_seconds: float = 0.0
    gc_reclaimed_by_phase: dict[str, int] = field(default_factory=dict)


class _ThreadFeed:
    def __init__(
        self,
        ledger: HostReservationLedger,
        task_bytes: Iterable[int],
        depth: int,
        prepare: Callable[[int, HostReservation], Callable[[], Any]],
        score: Callable[[int, Any], Any],
        deliver: Callable[[int, Any], None],
        synchronize: Callable[[], None],
        should_stop: Callable[[], bool] | None,
        on_case_error: Callable[[int, Exception], bool] | None,
        check_environment: Callable[[], None] | None,
        window: int | None = None,
    ) -> None:
        self.lanes: Sequence[_Lane] = ()
        self.ledger = ledger
        self.task_bytes = iter(task_bytes)
        self.next_size: int | None = None
        self.depth = depth
        self.window = depth if window is None else max(depth, window)
        self.prepare = prepare
        self.score = score
        self.deliver = deliver
        self.synchronize = synchronize
        self.should_stop = should_stop
        self.on_case_error = on_case_error
        self.check_environment = check_environment
        self.gate = _StartGate()
        self.slots: dict[int, _Slot] = {}
        self.submitted = self.started = self.delivered = self.skipped = self.peak_slots = 0
        self.stopped = False
        self.gc_collections = self.gc_reclaimed_bytes = 0
        self.gc_seconds = 0.0
        self.gc_reclaimed_by_phase: Counter[str] = Counter()

    def check(self) -> None:
        self.gate.raise_if_failed()
        if self.check_environment is not None:
            self.check_environment()
        # Authorize publication after the environment check, not before it.
        self.gate.raise_if_failed()

    def observe_stop(self, *, environment: bool = True) -> None:
        # The environment is checked after each prepare (before submission)
        # and around scoring and publication; between them a stop poll only
        # needs the failure latch (#2012: each snapshot reads every variable).
        if environment:
            self.check()
        else:
            self.gate.raise_if_failed()
        if not self.stopped and self.should_stop is not None and self.should_stop():
            self.stopped = True
            self.gate.stop()
            self.cancel_queued()

    def cancel_queued(self) -> None:
        for slot in self.slots.values():
            if slot.future is not None:
                slot.future.cancel()

    def fill(self, pool: ThreadPoolExecutor) -> None:
        # Bound live slots, and the index window too. A slow first range must
        # not let the coordinator accumulate an entire case of out-of-order
        # partials. A window wider than depth keeps producers busy past it.
        while self.next_size is not None:
            if len(self.slots) >= self.depth or (
                self.slots and self.submitted - next(iter(self.slots)) >= self.window
            ):
                return
            self.observe_stop(environment=False)
            if not self.gate.accepting():
                return
            index = self.submitted
            try:
                token = self.ledger.reserve(self.next_size, f"thread transport case {index}")
            except HostMemoryResourceError:
                # Drain in order before retrying admission; never spin when empty.
                if not self.slots:
                    raise
                return
            slot = _Slot(index, token)
            # Insert before prepare/submit: even a partially failed submit is
            # accounted until shutdown has joined any work it may have started.
            self.slots[index] = slot
            self.peak_slots = max(self.peak_slots, len(self.slots))
            task = self.prepare(index, token)
            self.check()
            slot.future = pool.submit(slot.run, self.gate, task)
            self.submitted += 1
            self.next_size = next(self.task_bytes, None)

    def case_failure(self, slot: _Slot) -> None:
        error = slot.error
        assert error is not None
        self.check()
        if not isinstance(error, Exception) or _fatal(error):
            raise error
        if self.on_case_error is None or not self.on_case_error(slot.index, error):
            raise error
        self.skipped += 1

    def sync_score(self, slot: _Slot) -> None:
        if slot.scorer is None or slot.synchronized:
            return
        self.synchronize()
        slot.synchronized = True

    def score_slot(self, slot: _Slot) -> None:
        slot.scorer = ScorerHostClaims(self.ledger.scorer)
        with slot.scorer.activate():
            try:
                slot.output = self.score(slot.index, slot.payload)
            except BaseException as error:
                slot.error = error
                if _fatal(error):
                    self.gate.abort(error)
        # Even failed scoring may have asynchronous host readers. A failed
        # synchronization is fatal, never sent to the case-error hook.
        try:
            self.sync_score(slot)
        except BaseException as error:
            if slot.error is None:
                raise
            slot.error.add_note(f"scorer synchronization failed: {error!r}")
        if not slot.synchronized:
            assert slot.error is not None
            raise slot.error

    def consume(self, slot: _Slot) -> None:
        future = slot.future
        assert future is not None
        if not future.cancelled():
            future.result()
        self.check()
        if not slot.started:
            return
        self.started += 1
        if slot.error is None:
            self.score_slot(slot)
        if slot.error is not None:
            self.case_failure(slot)
            return
        # This check linearizes publication before a concurrent fatal latch.
        # An already-authorized callback may finish; no subsequent one starts.
        self.check()
        self.deliver(slot.index, slot.output)
        self.delivered += 1

    def release(self, slot: _Slot) -> None:
        """Drop array references only after a successful device drain."""

        def drop() -> None:
            self.sync_score(slot)
            _clear_error_frames(slot.error)
            slot.error = None
            slot.payload = slot.output = None
            slot.future = None

        if slot.scorer is None:
            drop()
        elif slot.lane is not None:
            # Claims belong to the lane thread that charged them.
            slot.lane.call(slot.scorer.finish, drop)
            slot.scorer = None
        else:
            slot.scorer.finish(drop)
            slot.scorer = None
        self.collect_retired_cycles(slot)
        # Live tracked aliases are a fatal invariant, not released by fiat.
        slot.reservation.release()
        del self.slots[slot.index]

    def collect_retired_cycles(self, slot: _Slot) -> None:
        """Try once to collect unreachable cyclic storage after the device drain.

        This is a qualification diagnostic, not a relaxation of the bound:
        only the normal array finalizers can return allocation credit. A
        reachable alias still fails release and poisons the run. Record cost
        so qualification cannot hide a GC pause in the measured wall time.
        """
        if slot.collected_cycles or not slot.reservation.claimed_bytes:
            return
        before = slot.reservation.claim_bytes_by_phase()
        slot.collected_cycles = True
        start = perf_counter()
        gc.collect()
        self.gc_seconds += perf_counter() - start
        self.gc_collections += 1
        reclaimed = before - slot.reservation.claim_bytes_by_phase()
        self.gc_reclaimed_bytes += reclaimed.total()
        self.gc_reclaimed_by_phase.update(reclaimed)

    def lane_score(self, lane: _Lane, slot: _Slot) -> None:
        """On the lane: score, fence its stream, then drop staging and rows.

        The output stays for coordinator delivery. A failed fence is fatal and
        leaves the claims for the coordinator's device-wide drain and release.
        """
        slot.scorer = ScorerHostClaims(lane.token)
        with slot.scorer.activate():
            try:
                slot.output = self.score(slot.index, slot.payload)
            except BaseException as error:
                slot.error = error
                if _fatal(error):
                    self.gate.abort(error)
        try:
            lane.synchronize()
        except BaseException as error:
            if slot.error is not None:
                error.add_note(f"scoring failed first: {slot.error!r}")
            slot.error = error
            self.gate.abort(error)
            return
        slot.synchronized = True

        def drop() -> None:
            _clear_error_frames(slot.error)
            slot.payload = None

        slot.scorer.finish(drop)
        slot.scorer = None

    def dispatch_ready(self, idle: list[_Lane]) -> None:
        """Hand finished transport to idle lanes, oldest index first."""
        for slot in list(self.slots.values()):
            if not idle:
                return
            future = slot.future
            if slot.lane is not None or future is None or not future.done():
                continue
            if not future.cancelled():
                future.result()
            self.check()
            if not slot.started:
                self.release(slot)
                continue
            self.started += 1
            if slot.error is not None:
                self.case_failure(slot)
                self.release(slot)
                continue
            slot.lane = idle.pop(0)
            slot.lane_future = slot.lane.submit(self.lane_score, slot.lane, slot)

    def retire_scored(self, done: set[Future[Any]], idle: list[_Lane]) -> None:
        for slot in [s for s in self.slots.values() if s.lane_future in done]:
            assert slot.lane is not None and slot.lane_future is not None
            slot.lane_future.result()
            slot.lane_future = None
            idle.append(slot.lane)
            self.check()
            if slot.error is not None:
                self.case_failure(slot)
            else:
                self.check()
                self.deliver(slot.index, slot.output)
                self.delivered += 1
            self.release(slot)

    def drain_lanes(self, pool: ThreadPoolExecutor) -> None:
        """Score in readiness order; the caller folds partials by index."""
        idle = list(self.lanes)
        self.fill(pool)
        while self.slots:
            self.check()
            self.dispatch_ready(idle)
            waiting = {s.lane_future for s in self.slots.values() if s.lane_future is not None}
            if idle:
                waiting.update(
                    s.future for s in self.slots.values() if s.lane is None and s.future is not None
                )
            done = wait(waiting, return_when=FIRST_COMPLETED)[0] if waiting else set()
            self.retire_scored(done, idle)
            self.observe_stop()
            self.fill(pool)
        self.check()

    def drain(self, pool: ThreadPoolExecutor, *, ready_first: bool = False) -> None:
        if self.lanes:
            self.drain_lanes(pool)
            return
        self.fill(pool)
        while self.slots:
            slot = next(iter(self.slots.values()))
            if ready_first:
                futures = {s.future: s for s in self.slots.values() if s.future is not None}
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                slot = min((futures[f] for f in done), key=lambda s: s.index)
            self.consume(slot)
            self.release(slot)
            self.observe_stop(environment=False)
            self.fill(pool)
        self.check()

    def cleanup(self, pool: ThreadPoolExecutor | None, primary: BaseException | None) -> None:
        """Cancel, join, then discard; attach secondary failures to the primary."""
        errors: list[BaseException] = []
        self.gate.stop()
        try:
            self.cancel_queued()
        except BaseException as error:
            errors.append(error)
        if pool is not None:
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except BaseException as error:
                errors.append(error)
                # Retry the drain once (e.g. an interrupted shutdown). Never
                # release outstanding reservations if the join still fails.
                try:
                    pool.shutdown(wait=True, cancel_futures=True)
                except BaseException as retry_error:
                    errors.append(retry_error)
                    _quarantine(self, pool, primary, errors)
                    _raise_cleanup(primary, errors)
                    return
        # Lane tasks record their own failures; wait for every one in flight.
        in_flight = [s.lane_future for s in self.slots.values() if s.lane_future is not None]
        if in_flight:
            wait(in_flight)
        # A failed score may keep active DMA inputs solely in the primary
        # traceback. Retry synchronization BEFORE clearing any such frames.
        for slot in self.slots.values():
            try:
                self.sync_score(slot)
            except BaseException as error:
                errors.append(error)
                _quarantine(self, pool, primary, errors)
                _raise_cleanup(primary, errors)
                return
        _clear_error_frames(primary)
        for slot in list(self.slots.values()):
            try:
                self.release(slot)
            except BaseException as error:
                errors.append(error)
        try:
            self.ledger.close()
        except BaseException as error:
            errors.append(error)
            _quarantine(self, pool, primary, errors)
        _raise_cleanup(primary, errors)


# An unrecoverable drain must retain input storage even if the raised exception
# is discarded. There is intentionally no in-process reset. Integration must
# also leave the exclusive runner lease poisoned; this module alone cannot
# guard unrelated legacy or external device consumers.
_QUARANTINED: list[
    tuple[_ThreadFeed, ThreadPoolExecutor | None, BaseException | None, tuple[BaseException, ...]]
] = []
_QUARANTINE_LOCK = Lock()


def _quarantine(feed, pool, primary, errors) -> None:
    with _QUARANTINE_LOCK:
        _QUARANTINED.append((feed, pool, primary, tuple(errors)))


def thread_feed_poisoned() -> bool:
    """Whether an unresolved drain requires process restart before reuse."""
    with _QUARANTINE_LOCK:
        return bool(_QUARANTINED)


def _raise_cleanup(primary: BaseException | None, errors: list[BaseException]) -> None:
    if not errors:
        return
    if primary is None:
        primary, *errors = errors
        for error in errors:
            primary.add_note(f"thread feed cleanup failed: {error!r}")
        raise primary
    for error in errors:
        primary.add_note(f"thread feed cleanup failed: {error!r}")


def _close_lanes(lanes: Sequence[_Lane], primary: BaseException | None) -> None:
    """Close every lane; a close failure never hides the run's own error."""
    failure = None
    for lane in lanes:
        try:
            lane.close()
        except BaseException as error:
            failure = failure or error
    if failure is not None:
        if primary is not None:
            primary.add_note(f"scoring lane close also failed: {failure!r}")
        else:
            raise failure


def run_thread_feed(
    ledger: HostReservationLedger,
    task_bytes: Iterable[int],
    *,
    workers: int,
    depth: int,
    prepare: Callable[[int, HostReservation], Callable[[], Any]],
    score: Callable[[int, Any], Any],
    deliver: Callable[[int, Any], None],
    synchronize: Callable[[], None],
    should_stop: Callable[[], bool] | None = None,
    on_case_error: Callable[[int, Exception], bool] | None = None,
    check_environment: Callable[[], None] | None = None,
    dispatch_record=None,
    ready_first: bool = False,
    shared_pool: ThreadPoolExecutor | None = None,
    window: int | None = None,
    open_lane: LaneOpener | None = None,
) -> ThreadFeedStats:
    """Consume a feed with at most depth live task tokens.

    Cases are always ordered. For independent ranges of a single case,
    ``ready_first`` lets score and deliver run in readiness order. The caller
    must fold their partials in index order before publishing any result.
    A shared pool belongs to the enclosing exclusive run. Only a fully
    drained feed can return it to that run. Failure shuts it down here,
    before exception frames or reservations can be released.

    ``window`` (default ``depth``) bounds the index span from the oldest
    live slot to the next submission; ``depth`` still bounds live slots.

    ``open_lane`` enables one experimental scoring lane per ledger scorer
    token (#2013): ready slots score concurrently and deliver in readiness
    order, so ``deliver`` must fold by index as with ``ready_first``.

    A stop predicate forces depth one, as in the bounded process path. The
    coordinator calls every hook except the prepared worker callable. Once
    arguments are accepted, this function owns closing the ledger. A failed
    drain or retained alias leaves accounting open and must poison the run
    at integration: a caller must not reuse the device after such a failure.
    """
    require_device_access("coordinate a thread feed")
    if thread_feed_poisoned():
        raise ReservationInvariantError("thread feed has an unresolved drain; restart process")
    if workers < 1 or depth < 1:
        raise ValueError("thread feed workers and depth must be positive")
    if open_lane is not None and should_stop is not None:
        raise ValueError("scoring lanes do not support a stop predicate")
    feed = _ThreadFeed(
        ledger,
        task_bytes,
        1 if should_stop is not None else depth,
        prepare,
        score,
        deliver,
        synchronize,
        should_stop,
        on_case_error,
        check_environment,
        None if should_stop is not None else window,
    )
    pool = None
    primary = None
    try:
        if open_lane is not None:
            lanes: list[_Lane] = []
            feed.lanes = lanes
            for token in ledger.scorers:
                lanes.append(_Lane(ledger, token, open_lane))
        feed.observe_stop()
        if not feed.stopped:
            feed.next_size = next(feed.task_bytes, None)
        if feed.next_size is not None:
            pool = shared_pool or ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="pyrite-transport"
            )
            feed.drain(pool, ready_first=ready_first)
    except BaseException as error:
        primary = error
        feed.gate.abort(error)
        raise
    finally:
        if dispatch_record is not None:
            dispatch_record.dispatched_case_count = feed.submitted
            dispatch_record.started = feed.started > 0 or any(
                slot.started for slot in feed.slots.values()
            )
        try:
            feed.cleanup(None if primary is None and shared_pool is not None else pool, primary)
        finally:
            _close_lanes(feed.lanes, primary)
    return ThreadFeedStats(
        feed.submitted,
        feed.started,
        feed.delivered,
        feed.skipped,
        feed.peak_slots,
        feed.stopped,
        feed.gc_collections,
        feed.gc_reclaimed_bytes,
        feed.gc_seconds,
        dict(feed.gc_reclaimed_by_phase),
    )
