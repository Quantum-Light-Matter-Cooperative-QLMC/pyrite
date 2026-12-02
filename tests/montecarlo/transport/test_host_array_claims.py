"""Opt-in array accounting through resize, native scratch and worker handoff."""

import gc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from pyrite.montecarlo.transport import batching, host_memory
from pyrite.montecarlo.transport._host_array_claims import (
    host_array_claims,
    transport_reservation_active,
    transport_reservation_scope,
)
from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)


@pytest.fixture
def ledger(monkeypatch):
    monkeypatch.setattr(host_memory, "host_headroom_bytes", lambda: 100_000)
    return HostReservationLedger(100_000, 0, headroom=lambda: 100_000)


def test_growth_retains_full_capacity_while_old_view_lives(ledger):
    token = ledger.reserve(200, "rows")
    with transport_reservation_scope(token):
        rows = host_memory.GrowingHostRows({"id": ((), np.int64), "r": ((3,), np.float64)})
        rows.reserve(2)  # 64 bytes
        rows.column("id")[:2] = [10, 20]
        old = rows.column("id")[:1]
        rows.reserve(4)  # 128 bytes; old view still owns its backing storage
        assert ledger.snapshot().claimed_bytes == 192
        assert ledger.snapshot().peak_claimed_bytes == 192
        assert np.array_equal(rows.column("id")[:2], [10, 20])
        assert old[0] == 10
        del old
        assert ledger.snapshot().claimed_bytes == 128
        view = rows.column("r")[:1]
        del rows
    assert ledger.snapshot().claimed_bytes == 128
    with pytest.raises(ReservationInvariantError, match="live allocation"):
        token.release()
    del view
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()


def test_growth_refuses_before_allocating_and_preserves_old_rows(ledger, monkeypatch):
    token = ledger.reserve(191, "rows")
    with transport_reservation_scope(token):
        rows = host_memory.GrowingHostRows({"id": ((), np.int64), "r": ((3,), np.float64)})
        rows.reserve(2)
        rows.column("id")[:2] = [3, 4]

        def unexpected(*args, **kwargs):
            pytest.fail("allocation happened before admission")

        with monkeypatch.context() as patch:
            patch.setattr(np, "empty", unexpected)
            with pytest.raises(host_memory.HostMemoryResourceError, match="grow/assembly"):
                rows.reserve(4)
        assert rows.capacity == 2
        assert np.array_equal(rows.column("id")[:2], [3, 4])
        assert ledger.snapshot().claimed_bytes == 64
        del rows
    token.release()
    ledger.close()


def test_partial_growth_failure_keeps_claim_until_traceback_dies(ledger, monkeypatch):
    token = ledger.reserve(200, "rows")
    with transport_reservation_scope(token):
        rows = host_memory.GrowingHostRows({"id": ((), np.int64), "r": ((3,), np.float64)})
        rows.reserve(2)
        original = np.empty
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise MemoryError("injected")
            return original(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(np, "empty", fail_second)
            with pytest.raises(host_memory.HostMemoryResourceError, match="grow/assembly") as error:
                rows.reserve(4)
        assert rows.capacity == 2
        assert ledger.snapshot().claimed_bytes == 192
        del error
        gc.collect()
        assert ledger.snapshot().claimed_bytes == 64
        del rows
    token.release()
    ledger.close()


@pytest.mark.parametrize(
    "midpoint,inelastic,radiative,secondaries",
    [(False, False, False, False), (True, True, True, False), (True, True, True, True)],
)
def test_batch_scratch_exact_schema_and_overlapping_replay(
    ledger, midpoint, inelastic, radiative, secondaries
):
    token = ledger.reserve(20_000, "batch")
    with transport_reservation_scope(token):
        args = (midpoint, inelastic, radiative, secondaries)
        original = batching._alloc_batch_scratch(np, 2, 3, *args)
        first = sum(a.nbytes for a in original)
        replay = batching._alloc_batch_scratch(np, 2, 5, *args)
        second = sum(a.nbytes for a in replay)
        assert ledger.snapshot().claimed_bytes == first + second
        assert ledger.snapshot().peak_claimed_bytes == first + second
        retained_slot = original[0].reshape(2, 3, 3)
        del original
        assert ledger.snapshot().claimed_bytes == first + second
        del retained_slot
        assert ledger.snapshot().claimed_bytes == second
        del replay
    token.release()
    ledger.close()


def test_compacted_copy_is_charged_during_destination_write(ledger):
    token = ledger.reserve(128, "compact")
    rows = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    mask = np.array([[True, False], [False, True]])
    expected = rows[mask]

    class Destination:
        def __setitem__(self, index, value):
            assert index == slice(0, 2)
            assert ledger.snapshot().claimed_bytes == value.nbytes == 48
            assert np.array_equal(value, expected)

    with transport_reservation_scope(token):
        batching._copy_compacted_host_rows(Destination(), slice(0, 2), rows, mask, 2)
        assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()


def test_task_scope_does_not_leak_and_claim_survives_worker_handoff(ledger):
    token = ledger.reserve(64, "handoff")

    def worker():
        assert not transport_reservation_active()
        with transport_reservation_scope(token), host_array_claims(64, "payload") as track:
            return track(np.empty(8, dtype=np.float64))[:1]

    with ThreadPoolExecutor(max_workers=1) as pool:
        payload = pool.submit(worker).result(timeout=5)
        assert not pool.submit(transport_reservation_active).result(timeout=5)
    assert ledger.snapshot().claimed_bytes == 64
    del payload
    token.release()
    ledger.close()


def test_no_scope_preserves_untracked_allocations(ledger):
    with host_array_claims(64, "legacy") as track:
        value = track(np.empty(8, dtype=np.float64))
    assert value.nbytes == 64
    assert ledger.snapshot().claimed_bytes == 0
    ledger.close()


def test_scorer_and_nested_task_scopes_refused(ledger):
    token = ledger.reserve(64, "task")

    def enter_scope(task):
        with transport_reservation_scope(task):
            pytest.fail("invalid task scope entered")

    with pytest.raises(ReservationInvariantError, match="transport task"):
        enter_scope(ledger.scorer)
    with transport_reservation_scope(token):
        with pytest.raises(ReservationInvariantError, match="transport task"):
            enter_scope(token)
    assert not transport_reservation_active()
    token.release()
    ledger.close()


def test_growing_rows_cannot_switch_reservation(ledger):
    first = ledger.reserve(64, "first")
    second = ledger.reserve(64, "second")
    legacy = host_memory.GrowingHostRows({"id": ((), np.int64)})
    with transport_reservation_scope(first):
        rows = host_memory.GrowingHostRows({"id": ((), np.int64)})
        rows.reserve(2)
        with pytest.raises(ReservationInvariantError, match="outside its transport reservation"):
            legacy.reserve(1)
    with pytest.raises(ReservationInvariantError, match="outside its transport reservation"):
        rows.reserve(3)
    with transport_reservation_scope(second):
        with pytest.raises(ReservationInvariantError, match="outside its transport reservation"):
            rows.reserve(1)
    assert ledger.snapshot().claimed_bytes == 16
    del rows
    first.release()
    second.release()
    ledger.close()


def test_scratch_refuses_before_allocating(ledger, monkeypatch):
    token = ledger.reserve(491, "scratch")  # 6 frozen slots need 492 bytes

    def unexpected(*args, **kwargs):
        pytest.fail("scratch allocated before admission")

    with transport_reservation_scope(token):
        with monkeypatch.context() as patch:
            patch.setattr(np, "empty", unexpected)
            with pytest.raises(host_memory.HostMemoryResourceError, match="batch scratch"):
                batching._alloc_batch_scratch(np, 2, 3, False, False, False)
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()
