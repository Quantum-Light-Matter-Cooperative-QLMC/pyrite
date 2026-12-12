"""Deterministic shared-interpreter admission tests (no GPU or native kernels)."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Thread, get_ident

import pytest

from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)
from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError


def test_fixed_budget_and_scorer_allowance():
    ledger = HostReservationLedger(100, 20, headroom=lambda: 90)
    first = ledger.reserve(70, "first")
    with pytest.raises(HostMemoryResourceError, match="second"):
        ledger.reserve(1, "second")
    assert ledger.snapshot().budget_bytes == 90
    assert ledger.snapshot().reserved_bytes == 90
    first.release()
    first.release()
    ledger.close()
    ledger.close()
    snapshot = ledger.snapshot()
    assert snapshot.closed
    assert snapshot.reserved_bytes == snapshot.claimed_bytes == snapshot.active_tasks == 0
    assert snapshot.peak_reserved_bytes == 90


def test_concurrent_claims_cannot_overcommit_one_token():
    ledger = HostReservationLedger(100, 10, headroom=lambda: 100)
    token = ledger.reserve(90, "task")
    start = Barrier(2, timeout=5)
    finish = Barrier(2, timeout=5)

    def worker():
        start.wait()
        claim = None
        try:
            try:
                claim = token.claim(60, "scratch")
            except HostMemoryResourceError:
                return False
            return True
        finally:
            # Ensure the winner's claim remains live through the loser's attempt.
            finish.wait()
            if claim is not None:
                claim.release()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker) for _ in range(2)]
        assert sorted(f.result(timeout=10) for f in futures) == [False, True]
    assert ledger.snapshot().peak_claimed_bytes == 60
    token.release()
    ledger.close()


def test_concurrent_tokens_account_for_other_outstanding_commitments():
    available = 100
    ledger = HostReservationLedger(100, 10, headroom=lambda: available)
    tokens = [ledger.reserve(40, "task") for _ in range(2)]
    available = 75
    start = Barrier(2, timeout=5)

    def worker(token):
        start.wait()
        with pytest.raises(HostMemoryResourceError, match="shrunken headroom"):
            token.claim(30, "shrunken headroom")
        with token.temporary(25, "fits"):
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, token) for token in tokens]
        for future in futures:
            future.result(timeout=10)
    for token in tokens:
        token.release()
    ledger.close()
    assert ledger.snapshot().claimed_bytes == 0


def test_resize_charges_both_allocations_and_handoff_to_coordinator():
    ledger = HostReservationLedger(200, 20, headroom=lambda: 200)
    token = ledger.reserve(100, "transport")

    def worker():
        old = token.claim(40, "old")
        with pytest.raises(HostMemoryResourceError, match="new too large"):
            token.claim(61, "new too large")
        new = token.claim(60, "new")
        old.release()
        return new

    with ThreadPoolExecutor(max_workers=1) as pool:
        claim = pool.submit(worker).result(timeout=5)
    assert ledger.snapshot().claimed_bytes == 60
    assert ledger.snapshot().peak_claimed_bytes == 100
    with pytest.raises(ReservationInvariantError, match="live allocation"):
        token.release()
    # Scoring gets the very same token, not a second reservation for the payload.
    with ledger.scorer.temporary(20, "score staging"):
        assert ledger.snapshot().reserved_bytes == 120
        assert ledger.snapshot().claimed_bytes == 80
    claim.release()
    claim.release()
    token.release()
    ledger.close()


def test_shrink_refuses_refill_and_budget_does_not_expand():
    available = 80
    ledger = HostReservationLedger(100, 10, headroom=lambda: available)
    token = ledger.reserve(40, "first")
    available = 50
    with pytest.raises(HostMemoryResourceError, match="refill"):
        ledger.reserve(1, "refill")
    token.release()
    available = 200
    with pytest.raises(HostMemoryResourceError, match="fixed budget"):
        ledger.reserve(71, "fixed budget")
    ledger.close()


def test_temporary_failure_cleans_up_and_preserves_typed_error():
    ledger = HostReservationLedger(100, 10, headroom=lambda: 100)
    token = ledger.reserve(80, "task")

    def fail():
        with token.temporary(30, "allocation"):
            raise MemoryError("injected")

    with pytest.raises(HostMemoryResourceError, match="allocation") as info:
        fail()
    assert isinstance(info.value.__cause__, MemoryError)
    assert ledger.snapshot().claimed_bytes == 0
    token.release()
    ledger.close()


def test_cancelled_submission_and_stale_claim():
    ledger = HostReservationLedger(100, 10, headroom=lambda: 100)
    token = ledger.reserve(80, "not submitted")
    token.release()
    with pytest.raises(ReservationInvariantError, match="released reservation"):
        token.claim(1, "stale")
    next_token = ledger.reserve(80, "next")
    assert token.id != next_token.id
    token.release()
    assert ledger.snapshot().active_tasks == 1
    with pytest.raises(ReservationInvariantError, match="live task"):
        ledger.close()
    next_token.release()
    ledger.close()
    with pytest.raises(ReservationInvariantError, match="closed"):
        ledger.reserve(1, "closed")


def test_worker_cannot_release_token_or_claim_scorer():
    ledger = HostReservationLedger(100, 10, headroom=lambda: 100)
    token = ledger.reserve(80, "task")

    def worker():
        with pytest.raises(ReservationInvariantError, match="coordinator"):
            token.release()
        with pytest.raises(ReservationInvariantError, match="coordinator"):
            ledger.reserve(1, "worker")
        with pytest.raises(ReservationInvariantError, match="coordinator"):
            ledger.scorer.claim(1, "device staging")

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(worker).result(timeout=5)
    token.release()
    ledger.close()


def test_scorer_claim_must_be_released_before_close():
    ledger = HostReservationLedger(100, 10, headroom=lambda: 100)
    claim = ledger.scorer.claim(10, "staging")
    with pytest.raises(ReservationInvariantError, match="live allocation"):
        ledger.close()
    claim.release()
    ledger.close()


@pytest.mark.parametrize("size", [-1, True, 1.5])
def test_invalid_sizes(size):
    ledger = HostReservationLedger(100, 10, headroom=lambda: 100)
    with pytest.raises((ValueError, TypeError)):
        ledger.reserve(size, "invalid")
    ledger.close()


def test_scorer_refused_at_construction():
    with pytest.raises(HostMemoryResourceError, match="scorer reservation"):
        HostReservationLedger(100, 20, headroom=lambda: 19)


def test_claim_release_reentered_under_ledger_lock_is_deferred():
    """A GC finalizer can release a claim on the thread holding the ledger lock."""
    pending = []

    def headroom():
        # Runs under the ledger lock, like a finalizer triggered by an allocation there.
        while pending:
            pending.pop().release()
        return 100

    ledger = HostReservationLedger(100, 10, headroom=headroom)
    token = ledger.reserve(80, "task")
    earlier = token.claim(30, "earlier")
    pending.append(earlier)
    claims = []
    # A daemon thread, so a reentrancy deadlock fails the test instead of hanging it.
    worker = Thread(target=lambda: claims.append(token.claim(40, "later")), daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "claim release deadlocked under the ledger lock"
    (later,) = claims
    assert token.claimed_bytes == 40
    assert ledger.snapshot().claimed_bytes == 40
    later.release()
    earlier.release()
    token.release()
    ledger.close()
    assert ledger.snapshot().claimed_bytes == 0


def test_each_scorer_token_is_claimable_only_by_its_assigned_lane():
    ledger = HostReservationLedger(100, 20, headroom=lambda: 100, scorers=2)
    first, second = ledger.scorers
    assert first is ledger.scorer and first.is_scorer and second.is_scorer
    assert ledger.snapshot().reserved_bytes == 40 and ledger.snapshot().active_tasks == 0
    task = ledger.reserve(60, "task")
    assert task.id == 2 and not task.is_scorer
    with pytest.raises(HostMemoryResourceError):
        ledger.reserve(1, "over budget")

    def lane():
        claim = second.claim(5, "lane staging")
        with pytest.raises(ReservationInvariantError, match="assigned lane"):
            first.claim(1, "coordinator staging")
        claim.release()
        return get_ident()

    with ThreadPoolExecutor(max_workers=1) as pool:
        thread = pool.submit(get_ident).result(timeout=5)
        ledger.assign_scorer(second, thread)
        assert pool.submit(lane).result(timeout=5) == thread
    with pytest.raises(ReservationInvariantError, match="assigned lane"):
        second.claim(1, "coordinator staging on a lane token")
    with pytest.raises(ReservationInvariantError, match="lane owner"):
        ledger.assign_scorer(task, thread)
    with pytest.raises(ReservationInvariantError, match="until ledger close"):
        second.release()
    task.release()
    ledger.close()
    snapshot = ledger.snapshot()
    assert snapshot.closed and snapshot.reserved_bytes == 0 and snapshot.active_tasks == 0


def test_scorer_tokens_must_fit_the_budget_together():
    with pytest.raises(HostMemoryResourceError):
        HostReservationLedger(100, 60, headroom=lambda: 100, scorers=2)
    with pytest.raises(ValueError, match="at least one scorer"):
        HostReservationLedger(100, 10, headroom=lambda: 100, scorers=0)


def test_scorer_with_live_claims_cannot_be_reassigned():
    ledger = HostReservationLedger(100, 20, headroom=lambda: 100, scorers=2)
    claim = ledger.scorers[1].claim(5, "staging")
    with pytest.raises(ReservationInvariantError, match="live claims"):
        ledger.assign_scorer(ledger.scorers[1], get_ident() + 1)
    claim.release()
    ledger.close()
