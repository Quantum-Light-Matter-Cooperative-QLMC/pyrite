"""Byte reservations for a future shared-interpreter transport pipeline.

Not wired into the current scheduler. The coordinator owns one ledger per
exclusive run; workers borrow allocation claims against pre-admitted tokens.
Claims describe storage lifetimes, not measured RSS. The caller must keep a
claim until all aliases and asynchronous readers have finished with storage.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from operator import index
from threading import Lock, get_ident

from .host_memory import HostMemoryResourceError, host_headroom_bytes


class ReservationInvariantError(RuntimeError):
    """A caller violated allocation or coordinator ownership; never skip a case."""


def _bytes(value: int) -> int:
    """Reject negative or fractional sizes instead of silently truncating."""
    if isinstance(value, bool):
        raise ValueError("reservation sizes must be nonnegative integer bytes")
    result = index(value)
    if result < 0:
        raise ValueError("reservation sizes must be nonnegative integer bytes")
    return result


@dataclass(frozen=True, slots=True)
class ReservationSnapshot:
    """Consistent accounting view, with the scorer included in byte totals."""

    budget_bytes: int
    reserved_bytes: int
    claimed_bytes: int
    peak_reserved_bytes: int
    peak_claimed_bytes: int
    active_tasks: int
    closed: bool


class HostReservationLedger:
    """Fixed incremental budget with nonblocking token and allocation admission.

    ``budget_bytes`` is the policy ceiling after baseline/reserve accounting;
    clamp it once against fresh system/cgroup/RSS headroom. The scorer's
    separate token is charged immediately. We deliberately subtract *all*
    other reservations and this token's existing claims from fresh headroom:
    claims may include uncommitted pages and RSS cannot identify them. This
    can double-count resident bytes, but cannot credit them prematurely.

    This is an application bound, not an enforced OS allocation limit. It
    assumes a single run lease and a complete allocation inventory, both
    required at integration. No wait for another task occurs under the lock.
    """

    def __init__(
        self,
        budget_bytes: int,
        scorer_bytes: int,
        *,
        headroom: Callable[[], int] | None = None,
    ) -> None:
        self._headroom = host_headroom_bytes if headroom is None else headroom
        self._lock = Lock()
        self._coordinator = get_ident()
        self._budget = min(_bytes(budget_bytes), _bytes(self._headroom()))
        self._tokens: dict[int, HostReservation] = {}
        self._next_id = 1
        self._reserved = 0
        self._claimed = 0
        self._peak_reserved = 0
        self._peak_claimed = 0
        self._closed = False
        scorer_bytes = _bytes(scorer_bytes)
        if scorer_bytes > self._budget:
            raise HostMemoryResourceError("scorer reservation", scorer_bytes, self._budget)
        self._scorer = self._new_token(scorer_bytes, "scorer", 0)

    @property
    def scorer(self) -> HostReservation:
        return self._scorer

    def _require_coordinator(self) -> None:
        if get_ident() != self._coordinator:
            raise ReservationInvariantError("only the coordinator owns reservations")

    def _require_open(self) -> None:
        if self._closed:
            raise ReservationInvariantError("reservation ledger is closed")

    def _new_token(self, size: int, label: str, token_id: int) -> HostReservation:
        token = HostReservation(self, token_id, size, label)
        self._tokens[token_id] = token
        self._reserved += size
        self._peak_reserved = max(self._peak_reserved, self._reserved)
        return token

    def reserve(self, size: int, phase: str) -> HostReservation:
        """Admit one whole task envelope before submit, or raise without waiting."""
        self._require_coordinator()
        size = _bytes(size)
        with self._lock:
            self._require_open()
            available = max(0, min(self._budget, _bytes(self._headroom())) - self._reserved)
            if size > available:
                raise HostMemoryResourceError(phase, size, available)
            token = self._new_token(size, phase, self._next_id)
            self._next_id += 1
            return token

    def _claim(self, token: HostReservation, size: int, phase: str) -> HostAllocationClaim:
        size = _bytes(size)
        with self._lock:
            self._require_open()
            if self._tokens.get(token.id) is not token:
                raise ReservationInvariantError("cannot claim against a released reservation")
            if token is self._scorer:
                self._require_coordinator()
            other = self._reserved - token.capacity_bytes
            available = max(
                0,
                min(token.capacity_bytes, _bytes(self._headroom()) - other) - token._claimed,
            )
            if size > available:
                raise HostMemoryResourceError(phase, size, available)
            claim = HostAllocationClaim(token, size)
            token._claims.add(claim)
            token._claimed += size
            self._claimed += size
            self._peak_claimed = max(self._peak_claimed, self._claimed)
            return claim

    def _release_claim(self, claim: HostAllocationClaim) -> None:
        token = claim._token
        with self._lock:
            if claim not in token._claims:
                return
            if token is self._scorer:
                self._require_coordinator()
            token._claims.remove(claim)
            token._claimed -= claim.size_bytes
            self._claimed -= claim.size_bytes

    def _release(self, token: HostReservation) -> None:
        self._require_coordinator()
        with self._lock:
            if token is self._scorer:
                raise ReservationInvariantError("scorer reservation lasts until ledger close")
            if self._tokens.get(token.id) is not token:
                return
            self._release_locked(token)

    def _release_locked(self, token: HostReservation) -> None:
        if token._claims:
            raise ReservationInvariantError(f"reservation {token.id} has live allocation claims")
        del self._tokens[token.id]
        self._reserved -= token.capacity_bytes

    def close(self) -> None:
        """Assert tasks have drained; release the scorer allowance exactly once."""
        self._require_coordinator()
        with self._lock:
            if self._closed:
                return
            if len(self._tokens) != 1:
                raise ReservationInvariantError("cannot close ledger with live task reservations")
            self._release_locked(self._scorer)
            self._closed = True

    def snapshot(self) -> ReservationSnapshot:
        with self._lock:
            return ReservationSnapshot(
                budget_bytes=self._budget,
                reserved_bytes=self._reserved,
                claimed_bytes=self._claimed,
                peak_reserved_bytes=self._peak_reserved,
                peak_claimed_bytes=self._peak_claimed,
                active_tasks=len(self._tokens) - int(not self._closed),
                closed=self._closed,
            )


class HostReservation:
    """A coordinator-owned envelope that survives worker-to-scorer handoff."""

    def __init__(
        self, ledger: HostReservationLedger, token_id: int, capacity: int, label: str
    ) -> None:
        self._ledger = ledger
        self._id = token_id
        self._capacity = capacity
        self._label = label
        self._claimed = 0
        self._claims: set[HostAllocationClaim] = set()

    @property
    def id(self) -> int:
        return self._id

    @property
    def capacity_bytes(self) -> int:
        return self._capacity

    @property
    def label(self) -> str:
        return self._label

    def claim(self, size: int, phase: str) -> HostAllocationClaim:
        """Claim before allocating; overlapping claims charge old + new storage."""
        return self._ledger._claim(self, size, phase)

    @contextmanager
    def temporary(self, size: int, phase: str) -> Generator[None]:
        """Scope scratch whose last reference dies before leaving the scope.

        Do not use for arrays returned or kept by the caller. Retained storage
        needs an explicit claim handed off alongside it. On *every* exit,
        including an exception, the caller must discard scratch references
        (including traceback-held arrays) before leaving this scope. An
        allocation failure is not retried and releases the temporary claim.
        """
        claim = self.claim(size, phase)
        try:
            yield
        except MemoryError as error:
            raise HostMemoryResourceError(phase, size, 0) from error
        finally:
            claim.release()

    def release(self) -> None:
        """Coordinator terminal release, after join/synchronization and claim cleanup."""
        self._ledger._release(self)


class HostAllocationClaim:
    """One storage lifetime, transferable with the payload, released once."""

    def __init__(self, token: HostReservation, size: int) -> None:
        self._token = token
        self._size = size

    @property
    def size_bytes(self) -> int:
        return self._size

    def release(self) -> None:
        """Drop accounting only after the allocation and its aliases are dead."""
        self._token._ledger._release_claim(self)
