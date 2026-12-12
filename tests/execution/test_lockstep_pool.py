"""Bounded lockstep task ownership, ordering, drain and retry failures."""

from threading import Barrier, Event, get_ident

import pytest

from pyrite._device_access import cpu_transport_worker_active
from pyrite.montecarlo._lockstep import LOCKSTEP_BLOCK_SIZE as B
from pyrite.montecarlo.transport import _lockstep_pool as pool
from pyrite.montecarlo.transport._host_array_claims import (
    active_transport_reservation,
    claimed_zeros,
)
from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError


def test_two_tasks_really_overlap_but_publish_in_order():
    gate = Barrier(2, timeout=10)
    ready = Event()
    caller = get_ident()

    def run(lo, hi):
        assert get_ident() != caller and cpu_transport_worker_active()
        assert active_transport_reservation() is not None
        if lo < 2 * B:
            gate.wait()
            if lo == B:
                ready.set()
            else:
                assert ready.wait(10)
        return hi - lo

    with (
        pool.lockstep_workers(2, 1024) as req,
        pool.map_lockstep_blocks(run, 2 * B + 1, 64) as blocks,
    ):
        assert list(blocks) == [(0, B, B), (B, 2 * B, B), (2 * B, 2 * B + 1, 1)]
    assert req.active == 2 and req.peak_reserved == 2048
    assert not cpu_transport_worker_active() and active_transport_reservation() is None


def test_memory_clamps_concurrency_without_moving_boundaries(monkeypatch):
    monkeypatch.setattr(pool, "host_headroom_bytes", lambda: 1500)
    with (
        pytest.warns(RuntimeWarning, match="reduced to 1"),
        pool.lockstep_workers(3, 1024) as req,
        pool.map_lockstep_blocks(lambda lo, hi: hi, 2 * B + 3, 64) as blocks,
    ):
        assert [end for _, end, _ in blocks] == [B, 2 * B, 2 * B + 3]
    assert req.active == 1


def test_worker_limit_refuses_before_dispatch_and_restores():
    with (
        pool.lockstep_workers(2, 1024),
        pytest.raises(HostMemoryResourceError, match=r"worker_memory.*MiB"),
        pool.map_lockstep_blocks(lambda *_: pytest.fail("started"), B + 1, 2048),
    ):
        pytest.fail("entered")
    pool.check_lockstep_scratch(2048)


def test_worker_error_joins_siblings_and_drops_scratch(monkeypatch):
    ledger = pool.HostReservationLedger(2048, 0)
    monkeypatch.setattr(pool, "HostReservationLedger", lambda *_: ledger)
    gate = Barrier(2, timeout=10)
    done = Event()

    def inner():
        scratch = claimed_zeros(32, "scratch")
        assert scratch.size
        raise ArithmeticError("original failure")

    def fail(lo, hi):
        gate.wait()
        if not lo:
            try:
                inner()
            except ArithmeticError as error:
                raise ValueError("block failed") from error
        done.set()
        return hi - lo

    with (
        pool.lockstep_workers(2, 1024),
        pytest.raises(ValueError, match="block failed"),
        pool.map_lockstep_blocks(fail, 2 * B, 64) as blocks,
    ):
        list(blocks)
    assert done.is_set()
    snapshot = ledger.snapshot()
    assert snapshot.peak_claimed_bytes > 0 and snapshot.closed
    assert snapshot.claimed_bytes == snapshot.reserved_bytes == 0


def test_pool_drains_and_continues_when_remaining_headroom_drops(monkeypatch):
    """A retained prefix can leave room for one task below the usual ceiling."""
    budget = 2048
    ledger = pool.HostReservationLedger(budget, 0, headroom=lambda: budget)
    monkeypatch.setattr(pool, "HostReservationLedger", lambda *_: ledger)
    monkeypatch.setattr(pool, "host_headroom_bytes", lambda: budget)

    def run(lo, hi):
        return active_transport_reservation().capacity_bytes

    with (
        pool.lockstep_workers(2, 1024),
        pool.map_lockstep_blocks(run, 2 * B + 9, 64) as blocks,
    ):
        assert next(blocks) == (0, B, 1024)
        budget = 900
        assert list(blocks) == [(B, 2 * B, 1024), (2 * B, 2 * B + 9, 900)]
    assert ledger.snapshot().closed
