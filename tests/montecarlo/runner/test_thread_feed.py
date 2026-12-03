"""Real-thread lifecycle tests for the internal bounded feed, without a GPU."""

import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, get_ident
from typing import Any
from weakref import ref

import numpy as np
import pytest

from pyrite._device_access import DeviceOwnershipError
from pyrite.montecarlo.runner import _thread_feed as feed
from pyrite.montecarlo.transport._host_array_claims import (
    host_array_claims,
    transport_reservation_scope,
)
from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)
from pyrite.montecarlo.transport._scorer_host_claims import charge_scorer_host_staging
from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError


def _ledger(budget=4096, scorer=256, headroom=None):
    return HostReservationLedger(
        budget, scorer, headroom=(lambda: 1 << 30) if headroom is None else headroom
    )


def _run(ledger, sizes, **overrides):
    def prepare(index, token):
        def task():
            with transport_reservation_scope(token), host_array_claims(32, "test rows") as track:
                return track(np.full(4, index, dtype=np.int64))

        return task

    options: dict[str, Any] = {
        "workers": 2,
        "depth": 3,
        "prepare": prepare,
        "score": lambda index, rows: int(rows[0]),
        "deliver": lambda index, output: None,
        "synchronize": lambda: None,
        **overrides,
    }
    return feed.run_thread_feed(ledger, sizes, **options)


def _assert_closed(ledger):
    snapshot = ledger.snapshot()
    assert snapshot.closed
    assert snapshot.active_tasks == snapshot.reserved_bytes == snapshot.claimed_bytes == 0


def test_ordered_delivery_and_bounded_live_payloads():
    ledger = _ledger()
    barrier = Barrier(2, timeout=5)
    later_ready = Event()
    owner = get_ident()
    delivered = []
    refs = []
    synced = []

    def prepare(index, token):
        assert get_ident() == owner

        def task():
            assert get_ident() != owner
            if index < 2:
                barrier.wait()
            with transport_reservation_scope(token), host_array_claims(32, "rows") as track:
                rows = track(np.full(4, index, dtype=np.int64))
                if index == 1:
                    later_ready.set()
                if index == 0:
                    assert later_ready.wait(5)
                return rows

        return task

    def score(index, rows):
        assert get_ident() == owner
        assert rows[0] == index
        assert ledger.snapshot().active_tasks <= 3
        refs.append(ref(rows))
        charge_scorer_host_staging(16, "test staging")
        return rows[1:]

    def synchronize():
        assert get_ident() == owner
        assert refs[-1]() is not None
        synced.append(len(refs))

    def deliver(index, output):
        assert get_ident() == owner
        assert synced[-1] == index + 1
        delivered.append((index, int(output[0])))

    stats = _run(
        ledger, [64] * 8, prepare=prepare, score=score, deliver=deliver, synchronize=synchronize
    )
    assert delivered == [(i, i) for i in range(8)]
    assert stats.submitted == stats.started == stats.delivered == 8
    assert stats.peak_slots == 3
    assert stats.skipped == 0
    assert stats.gc_collections == 0
    assert all(watcher() is None for watcher in refs)
    assert ledger.snapshot().peak_reserved_bytes == 256 + 3 * 64
    _assert_closed(ledger)


def test_admission_denial_drains_instead_of_spinning():
    ledger = _ledger(budget=384)
    stats = _run(ledger, [64] * 9, depth=6)
    assert stats.peak_slots == 2
    assert stats.delivered == 9
    _assert_closed(ledger)


def test_empty_window_resource_refusal_closes_ledger():
    ledger = _ledger(budget=300)
    with pytest.raises(HostMemoryResourceError):
        _run(ledger, [64])
    _assert_closed(ledger)


def test_headroom_shrink_aborts_after_delivered_prefix():
    headroom = [4096]
    ledger = _ledger(headroom=lambda: headroom[0])
    delivered = []

    def deliver(index, output):
        delivered.append(index)
        headroom[0] = 256

    with pytest.raises(HostMemoryResourceError):
        _run(ledger, [64] * 4, depth=1, deliver=deliver)
    assert delivered == [0]
    _assert_closed(ledger)


@pytest.mark.parametrize("stop_after", [0, 1, 3])
def test_bounded_stop_is_latched_without_speculation(stop_after):
    ledger = _ledger()
    started = []
    delivered = []
    owner = get_ident()

    def prepare(index, token):
        def task():
            started.append(index)
            return index

        return task

    def should_stop():
        assert get_ident() == owner
        return len(delivered) >= stop_after

    stats = _run(
        ledger,
        [64] * 10,
        prepare=prepare,
        score=lambda index, value: value,
        deliver=lambda index, value: delivered.append(index),
        should_stop=should_stop,
    )
    assert started == delivered == list(range(stop_after))
    assert stats.stopped
    assert stats.peak_slots <= 1
    _assert_closed(ledger)


def test_empty_input():
    ledger = _ledger()
    stats = _run(ledger, [])
    assert stats.submitted == stats.peak_slots == 0
    _assert_closed(ledger)


@pytest.mark.parametrize("phase", ["transport", "score"])
def test_skipped_failure_clears_traceback_arrays(phase):
    ledger = _ledger()
    owner = get_ident()
    skipped = []
    delivered = []
    watchers = []

    def prepare(index, token):
        def task():
            with transport_reservation_scope(token), host_array_claims(32, "rows") as track:
                rows = track(np.full(4, index, dtype=np.int64))
                watchers.append(ref(rows))
                if phase == "transport" and index == 1:
                    raise ValueError("bad transport")
                return rows

        return task

    def score(index, rows):
        if phase == "score" and index == 1:
            raise ValueError("bad score")
        return int(rows[0])

    def skip(index, error):
        assert get_ident() == owner
        assert isinstance(error, ValueError)
        skipped.append(index)
        return True

    stats = _run(
        ledger, [64] * 4, prepare=prepare, score=score, on_case_error=skip,
        deliver=lambda index, output: delivered.append(index),
    )  # fmt: skip
    assert skipped == [1]
    assert delivered == [0, 2, 3]
    assert stats.skipped == 1
    assert all(watcher() is None for watcher in watchers)
    _assert_closed(ledger)


def test_fatal_worker_latches_before_queued_start(monkeypatch):
    ledger = _ledger()
    allow_failure = Event()
    both_running = Barrier(2, timeout=5)
    abort_latched = Event()
    started = []
    delivered = []
    hooks = []
    original_abort = feed._StartGate.abort

    def abort(gate, error):
        original_abort(gate, error)
        abort_latched.set()

    monkeypatch.setattr(feed._StartGate, "abort", abort)

    class SignallingPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            if ledger.snapshot().active_tasks == 3:
                allow_failure.set()
            return future

    monkeypatch.setattr(feed, "ThreadPoolExecutor", SignallingPool)

    def prepare(index, token):
        def task():
            started.append(index)
            if index < 2:
                both_running.wait()
            if index == 0:
                assert abort_latched.wait(5)
            elif index == 1:
                assert allow_failure.wait(5)
                raise DeviceOwnershipError("worker touched device")
            return index

        return task

    with pytest.raises(DeviceOwnershipError, match="worker touched device"):
        _run(
            ledger, [64] * 8, prepare=prepare, score=lambda index, value: value,
            deliver=lambda index, value: delivered.append(index),
            on_case_error=lambda index, error: hooks.append(index) or True,
        )  # fmt: skip
    assert sorted(started) == [0, 1]
    assert delivered == hooks == []
    _assert_closed(ledger)


@pytest.mark.parametrize("phase", ["prepare", "callback", "predicate", "error hook", "environment"])
def test_coordinator_failure_aborts_and_drains(phase):
    ledger = _ledger()
    hooks = []
    delivered = []

    def fail():
        raise RuntimeError(f"failed {phase}")

    def prepare(index, token):
        if phase == "prepare" and index == 1:
            fail()

        def task():
            with transport_reservation_scope(token), host_array_claims(32, "rows") as track:
                rows = track(np.full(4, index, dtype=np.int64))
                if phase == "error hook":
                    raise ValueError("transport error")
                return rows

        return task

    def deliver(index, output):
        delivered.append(index)
        if phase == "callback":
            fail()

    def hook(index, error):
        hooks.append(index)
        fail()
        return False

    with pytest.raises(RuntimeError, match=f"failed {phase}"):
        _run(
            ledger, [64] * 6, prepare=prepare, deliver=deliver, on_case_error=hook,
            should_stop=fail if phase == "predicate" else None,
            check_environment=fail if phase == "environment" else None,
        )  # fmt: skip
    assert hooks == ([0] if phase == "error hook" else [])
    assert delivered == ([0] if phase == "callback" else [])
    _assert_closed(ledger)


def test_submit_failure_releases_all_reservations(monkeypatch):
    ledger = _ledger()

    class FailingPool(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            if args[0].accepting() and ledger.snapshot().active_tasks > 1:
                raise RuntimeError("submit failed")
            return super().submit(fn, *args, **kwargs)

    monkeypatch.setattr(feed, "ThreadPoolExecutor", FailingPool)
    with pytest.raises(RuntimeError, match="submit failed"):
        _run(ledger, [64] * 4)
    _assert_closed(ledger)


def test_shutdown_failure_retries_without_masking_primary(monkeypatch):
    ledger = _ledger()
    shutdowns = []

    class FailingPool(ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            shutdowns.append(wait)
            if len(shutdowns) == 1:
                raise RuntimeError("shutdown interrupted")
            super().shutdown(wait=wait, cancel_futures=cancel_futures)

    def deliver(index, output):
        raise ValueError("callback failed")

    monkeypatch.setattr(feed, "ThreadPoolExecutor", FailingPool)
    with pytest.raises(ValueError, match="callback failed") as info:
        _run(ledger, [64] * 4, deliver=deliver)
    assert shutdowns == [True, True]
    assert any("shutdown interrupted" in note for note in info.value.__notes__)
    _assert_closed(ledger)


def test_failed_sync_retries_before_clearing_score_traceback():
    ledger = _ledger()
    watchers = []
    attempts = []

    def score(index, rows):
        temp = rows.copy()
        watchers.append(ref(temp))
        charge_scorer_host_staging(32, "score temporary")
        raise ValueError("score failed")

    def synchronize():
        assert watchers[0]() is not None
        attempts.append(ledger.snapshot().claimed_bytes)
        if len(attempts) == 1:
            raise RuntimeError("first sync failed")

    with pytest.raises(ValueError, match="score failed") as info:
        _run(ledger, [64], score=score, synchronize=synchronize)
    assert len(attempts) == 2
    assert attempts == [64, 64]
    assert any("first sync failed" in note for note in info.value.__notes__)
    assert watchers[0]() is None
    _assert_closed(ledger)


def test_persistent_sync_failure_retains_claims(monkeypatch):
    monkeypatch.setattr(feed, "_QUARANTINED", [])
    ledger = _ledger()

    watchers = []

    def score(index, rows):
        charge_scorer_host_staging(32, "upload")
        watchers.append(ref(rows))
        return rows

    def synchronize():
        raise RuntimeError("device drain failed")

    with pytest.raises(RuntimeError, match="device drain failed"):
        _run(ledger, [64], score=score, synchronize=synchronize)
    assert not ledger.snapshot().closed
    assert ledger.snapshot().active_tasks == 1
    assert ledger.snapshot().claimed_bytes >= 32
    assert watchers[0]() is not None
    assert feed.thread_feed_poisoned()
    # Another feed cannot enter after an unresolved drain. The new ledger
    # was not transferred to the feed, so its coordinator closes it.
    another = _ledger()
    with pytest.raises(ReservationInvariantError, match="restart process"):
        _run(another, [64])
    another.close()


def test_unreachable_cycle_is_collected_only_after_synchronization():
    ledger = _ledger()
    owners = []
    synchronized = []

    def score(index, rows):
        # A recursive container (or a recursive closure) can keep an owning
        # array alive after all normal handoff references have been dropped.
        cycle = [rows]
        cycle.append(cycle)
        owners.append(ref(rows))
        return int(rows[0])

    def synchronize():
        assert owners[-1]() is not None
        synchronized.append(True)

    enabled = gc.isenabled()
    gc.disable()
    try:
        stats = _run(ledger, [64], score=score, synchronize=synchronize)
    finally:
        if enabled:
            gc.enable()
    assert synchronized == [True]
    assert stats.gc_collections == 1
    assert stats.gc_reclaimed_bytes == 32
    assert stats.gc_reclaimed_by_phase == {"test rows": 32}
    assert stats.gc_seconds >= 0
    assert owners[0]() is None
    _assert_closed(ledger)


def test_retained_tracked_alias_prevents_token_release(monkeypatch):
    monkeypatch.setattr(feed, "_QUARANTINED", [])
    ledger = _ledger()
    retained = []

    def score(index, rows):
        return rows[1:]

    def deliver(index, output):
        retained.append(output)

    with pytest.raises(ReservationInvariantError, match=r"live allocation claims.*test rows=32 B"):
        _run(ledger, [64], score=score, deliver=deliver)
    assert ledger.snapshot().active_tasks == 1
    assert not ledger.snapshot().closed
    assert feed.thread_feed_poisoned()
    retained.clear()
    assert ledger.snapshot().claimed_bytes == 0


@pytest.mark.parametrize("error", [KeyboardInterrupt("interrupt"), MemoryError("allocation")])
def test_fatal_errors_cannot_be_skipped(error):
    ledger = _ledger()
    hooks = []

    def prepare(index, token):
        def task():
            raise error

        return task

    with pytest.raises(type(error), match=str(error)):
        _run(
            ledger, [64], prepare=prepare,
            on_case_error=lambda index, exc: hooks.append(index) or True,
        )  # fmt: skip
    assert hooks == []
    _assert_closed(ledger)


def test_fatal_worker_during_scoring_prevents_publication(monkeypatch):
    ledger = _ledger()
    entered_score = Event()
    latched = Event()
    delivered = []
    original_abort = feed._StartGate.abort

    def abort(gate, error):
        original_abort(gate, error)
        latched.set()

    monkeypatch.setattr(feed._StartGate, "abort", abort)

    def prepare(index, token):
        def task():
            if index == 1:
                assert entered_score.wait(5)
                raise DeviceOwnershipError("fatal during scoring")
            return index

        return task

    def score(index, value):
        entered_score.set()
        assert latched.wait(5)
        return value

    with pytest.raises(DeviceOwnershipError, match="fatal during scoring"):
        _run(
            ledger, [64] * 2, prepare=prepare, score=score,
            deliver=lambda index, value: delivered.append(index),
        )  # fmt: skip
    assert delivered == []
    _assert_closed(ledger)


def test_pool_creation_failure_closes_ledger(monkeypatch):
    ledger = _ledger()

    def fail(**kwargs):
        raise RuntimeError("pool initialization failed")

    monkeypatch.setattr(feed, "ThreadPoolExecutor", fail)
    with pytest.raises(RuntimeError, match="pool initialization failed"):
        _run(ledger, [64])
    _assert_closed(ledger)
