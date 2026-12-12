"""Experimental scoring lanes in the bounded feed (#2013): real threads, no GPU."""

from contextlib import nullcontext
from threading import Barrier, Lock, get_ident

import numpy as np
import pytest

from pyrite import _device_access as access
from pyrite.montecarlo.runner import _thread_feed as feed
from pyrite.montecarlo.transport._host_array_claims import (
    host_array_claims,
    transport_reservation_scope,
)
from pyrite.montecarlo.transport._host_reservations import HostReservationLedger
from pyrite.montecarlo.transport._scorer_host_claims import charge_scorer_host_staging


class _Lanes:
    """Fake lane streams: record which threads opened lanes and fenced."""

    def __init__(self, fail_fence=None):
        self.lock = Lock()
        self.opened: list[int] = []
        self.fenced: list[int] = []
        self.closed: list[int] = []
        self.fail_fence = fail_fence

    def __call__(self):
        access.require_device_access("open a test lane")
        with self.lock:
            self.opened.append(get_ident())

        def fence():
            access.require_device_access("fence a test lane")
            if self.fail_fence is not None:
                raise self.fail_fence
            with self.lock:
                self.fenced.append(get_ident())

        def close():
            with self.lock:
                self.closed.append(get_ident())

        return nullcontext, fence, close


def _prepare(index, token):
    def task():
        with transport_reservation_scope(token), host_array_claims(32, "test rows") as track:
            return track(np.full(4, index, dtype=np.int64))

    return task


def _run(lanes, count, score, **overrides):
    ledger = HostReservationLedger(1 << 20, 256, headroom=lambda: 1 << 30, scorers=2)
    delivered: dict[int, int] = {}
    options = {
        "workers": 2,
        "depth": 5,
        "prepare": _prepare,
        "score": score,
        "deliver": lambda index, output: delivered.setdefault(index, output),
        "synchronize": lambda: None,
        "open_lane": lanes,
        **overrides,
    }
    with access.exclusive_runner_scope():
        stats = feed.run_thread_feed(ledger, [64] * count, **options)
    return ledger, stats, delivered


def _assert_closed(ledger):
    snapshot = ledger.snapshot()
    assert snapshot.closed
    assert snapshot.active_tasks == snapshot.reserved_bytes == snapshot.claimed_bytes == 0


def test_lanes_score_concurrently_on_their_own_threads():
    lanes = _Lanes()
    both = Barrier(2, timeout=5)
    scorers: set[int] = set()
    coordinator = get_ident()

    def score(index, rows):
        access.require_device_access("score in a lane")
        assert get_ident() != coordinator
        charge_scorer_host_staging(16, "lane staging")
        if index < 2:
            both.wait()  # deadlocks unless two lanes score at once
        scorers.add(get_ident())
        return int(rows[0]) * 10

    ledger, stats, delivered = _run(lanes, 6, score)
    assert delivered == {i: 10 * i for i in range(6)}
    assert stats.delivered == stats.started == stats.submitted == 6
    assert len(set(lanes.opened)) == 2 and coordinator not in lanes.opened
    assert scorers == set(lanes.opened) and set(lanes.fenced) == scorers
    assert sorted(lanes.closed) == sorted(lanes.opened)  # once each, on its own thread
    assert ledger.snapshot().peak_claimed_bytes_by_phase["lane staging"] >= 32
    _assert_closed(ledger)
    assert not access._lanes


def test_case_error_hook_skips_a_failed_lane_score():
    def score(index, rows):
        charge_scorer_host_staging(16, "lane staging")
        if index == 1:
            raise RuntimeError("bad range")
        return int(rows[0])

    ledger, stats, delivered = _run(
        _Lanes(), 4, score, on_case_error=lambda index, error: index == 1
    )
    assert delivered == {0: 0, 2: 2, 3: 3} and stats.skipped == 1
    _assert_closed(ledger)


@pytest.mark.parametrize("failure", [MemoryError, KeyboardInterrupt])
def test_fatal_lane_failure_drains_and_closes(failure):
    def score(index, rows):
        charge_scorer_host_staging(16, "lane staging")
        if index == 2:
            raise failure("lane failure")
        return int(rows[0])

    ledger = HostReservationLedger(1 << 20, 256, headroom=lambda: 1 << 30, scorers=2)
    with access.exclusive_runner_scope(), pytest.raises(failure, match="lane failure"):
        feed.run_thread_feed(
            ledger,
            [64] * 5,
            workers=2,
            depth=5,
            prepare=_prepare,
            score=score,
            deliver=lambda index, output: None,
            synchronize=lambda: None,
            open_lane=_Lanes(),
        )
    _assert_closed(ledger)
    assert not feed.thread_feed_poisoned()


def test_lane_close_failure_keeps_the_run_error():
    class Failing(_Lanes):
        def __call__(self):
            task, fence, _close = super().__call__()

            def close():
                raise OSError("close failed")

            return task, fence, close

    def score(index, rows):
        raise MemoryError("lane failure")

    ledger = HostReservationLedger(1 << 20, 256, headroom=lambda: 1 << 30, scorers=2)
    with access.exclusive_runner_scope(), pytest.raises(MemoryError) as raised:
        feed.run_thread_feed(
            ledger,
            [64] * 2,
            workers=2,
            depth=5,
            prepare=_prepare,
            score=score,
            deliver=lambda index, output: None,
            synchronize=lambda: None,
            open_lane=Failing(),
        )
    assert any("close failed" in note for note in raised.value.__notes__)
    _assert_closed(ledger)
    assert not access._lanes


def test_failed_lane_fence_retries_a_device_drain_before_release():
    synced = []

    def score(index, rows):
        charge_scorer_host_staging(16, "lane staging")
        return int(rows[0])

    ledger = HostReservationLedger(1 << 20, 256, headroom=lambda: 1 << 30, scorers=2)
    with access.exclusive_runner_scope(), pytest.raises(RuntimeError, match="fence failed"):
        feed.run_thread_feed(
            ledger,
            [64] * 3,
            workers=2,
            depth=5,
            prepare=_prepare,
            score=score,
            deliver=lambda index, output: None,
            synchronize=lambda: synced.append(get_ident()),
            open_lane=_Lanes(fail_fence=RuntimeError("fence failed")),
        )
    assert synced, "the coordinator must drain the device before releasing lane claims"
    _assert_closed(ledger)
    assert not feed.thread_feed_poisoned()


def test_lanes_refuse_a_stop_predicate():
    ledger = HostReservationLedger(1 << 20, 256, headroom=lambda: 1 << 30, scorers=2)
    with pytest.raises(ValueError, match="stop predicate"):
        feed.run_thread_feed(
            ledger,
            [64],
            workers=2,
            depth=5,
            prepare=_prepare,
            score=lambda index, rows: 0,
            deliver=lambda index, output: None,
            synchronize=lambda: None,
            should_stop=lambda: False,
            open_lane=_Lanes(),
        )


def test_lanes_need_the_exclusive_lease():
    ledger = HostReservationLedger(1 << 20, 256, headroom=lambda: 1 << 30, scorers=2)
    with pytest.raises(access.DeviceOwnershipError, match="exclusive lease"):
        feed.run_thread_feed(
            ledger,
            [64],
            workers=2,
            depth=5,
            prepare=_prepare,
            score=lambda index, rows: 0,
            deliver=lambda index, output: None,
            synchronize=lambda: None,
            open_lane=_Lanes(),
        )
    _assert_closed(ledger)


def test_one_lane_path_is_unchanged_without_an_opener():
    ledger = HostReservationLedger(1 << 20, 256, headroom=lambda: 1 << 30)
    coordinator = get_ident()
    threads = []

    def score(index, rows):
        threads.append(get_ident())
        return int(rows[0])

    stats = feed.run_thread_feed(
        ledger,
        [64] * 3,
        workers=2,
        depth=3,
        prepare=_prepare,
        score=score,
        deliver=lambda index, output: None,
        synchronize=lambda: None,
    )
    assert stats.delivered == 3 and set(threads) == {coordinator}
    _assert_closed(ledger)
