"""Byte reservations for shared-interpreter transport workers.

The coordinator owns one ledger per
exclusive run; workers borrow allocation claims against pre-admitted tokens.
Claims describe storage lifetimes, not measured RSS. The caller must keep a
claim until all aliases and asynchronous readers have finished with storage.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from operator import index
from threading import Lock, get_ident
from traceback import clear_frames

from . import host_memory as _host_memory
from .host_memory import HostMemoryResourceError, _sample_headroom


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
    peak_claimed_bytes_by_phase: dict[str, int]
    claims_by_phase: dict[str, int]


class HostReservationLedger:
    """Fixed incremental budget with nonblocking token and allocation admission.

    ``budget_bytes`` is the policy ceiling after baseline/reserve accounting;
    clamp it once against fresh system/cgroup/RSS headroom. The scorer's
    separate token is charged immediately. We deliberately subtract *all*
    other reservations and this token's existing claims from fresh headroom:
    claims may include uncommitted pages and RSS cannot identify them. This
    can double-count resident bytes, but cannot credit them prematurely.
    The fresh sample stays under the lock. Sampling outside it was safe but
    let workers read cgroup files concurrently; on the RTX 5080 (#1602 job
    17064) the summed read time tripled and batch wall rose 6-45%.

    This is an application bound, not an enforced OS allocation limit. It
    assumes a single run lease and a complete allocation inventory, both
    required at integration. No wait for another task occurs under the lock.

    ``scorers`` > 1 admits one equal scorer token per scoring lane (#2013).
    Each token is claimable only by the thread the coordinator assigns it to
    (initially the coordinator); task tokens stay coordinator-owned.

    The built-in reader snapshots cgroup ``memory.max`` limits for the
    ledger's lifetime and re-reads them only before a refusal (#2013). Usage,
    page cache, ``MemAvailable`` and RSS limits stay fresh on every sample.
    A limit lowered mid-run therefore binds at the next refusal, not the
    next claim. Re-reading seven limit files per claim held the lock long
    enough to cost 5% of 1M-history live latency with ten producers (job
    22681), and a refusal still decides on exact, current limits.

    Array-claim finalizers can run during garbage collection triggered by an
    allocation made under the lock, on the thread that holds it. Such a
    release is queued and applied before that thread leaves the lock, so a
    finalizer never waits on a lock its own thread holds.
    """

    def __init__(
        self,
        budget_bytes: int,
        scorer_bytes: int,
        *,
        headroom: Callable[[], int] | None = None,
        scorers: int = 1,
    ) -> None:
        self._headroom = headroom
        self._lock = Lock()
        self._lock_owner: int | None = None
        self._deferred: deque[HostAllocationClaim] = deque()
        self._coordinator = get_ident()
        self._limits = None if headroom is not None else _host_memory._cgroup_limits()
        self._budget = min(_bytes(budget_bytes), self._available())
        self._tokens: dict[int, HostReservation] = {}
        self._reserved = 0
        self._claimed = 0
        self._peak_reserved = 0
        self._peak_claimed = 0
        self._claimed_by_phase: Counter[str] = Counter()
        self._peak_by_phase: Counter[str] = Counter()
        self._claims_by_phase: Counter[str] = Counter()
        self._closed = False
        scorer_bytes = _bytes(scorer_bytes)
        if isinstance(scorers, bool) or index(scorers) < 1:
            raise ValueError("a ledger needs at least one scorer reservation")
        scorers = index(scorers)
        if scorers * scorer_bytes > self._budget:
            raise HostMemoryResourceError(
                "scorer reservation", scorers * scorer_bytes, self._budget
            )
        self._scorers = tuple(
            self._new_token(scorer_bytes, "scorer", token_id) for token_id in range(scorers)
        )
        self._scorer_owners = dict.fromkeys(range(scorers), self._coordinator)
        self._scorer = self._scorers[0]
        self._next_id = scorers

    @contextmanager
    def _locked(self) -> Generator[None]:
        self._lock.acquire()
        self._lock_owner = get_ident()
        try:
            self._drain_deferred_locked()
            yield
        finally:
            try:
                self._drain_deferred_locked()
            finally:
                self._lock_owner = None
                self._lock.release()

    def _drain_deferred_locked(self) -> None:
        while self._deferred:
            self._release_claim_locked(self._deferred.popleft())

    @property
    def scorer(self) -> HostReservation:
        return self._scorer

    @property
    def scorers(self) -> tuple[HostReservation, ...]:
        return self._scorers

    def is_scorer(self, token: HostReservation) -> bool:
        return token._ledger is self and token.id < len(self._scorers)

    def assign_scorer(self, token: HostReservation, thread: int) -> None:
        """Hand an unclaimed scorer token to the thread that will stage under it."""
        self._require_coordinator()
        with self._locked():
            if not self.is_scorer(token) or self._scorers[token.id] is not token:
                raise ReservationInvariantError("only scorer reservations have a lane owner")
            if token._claims:
                raise ReservationInvariantError("cannot reassign a scorer with live claims")
            self._scorer_owners[token.id] = thread

    def _require_scorer_owner(self, token: HostReservation) -> None:
        if get_ident() != self._scorer_owners[token.id]:
            raise ReservationInvariantError(
                "scorer staging belongs to the coordinator or its assigned lane"
            )

    def _require_coordinator(self) -> None:
        if get_ident() != self._coordinator:
            raise ReservationInvariantError("only the coordinator owns reservations")

    def _require_open(self) -> None:
        if self._closed:
            raise ReservationInvariantError("reservation ledger is closed")

    def _available(self, required: int | None = None) -> int:
        """Only the built-in reader can skip unnecessary page-cache accounting."""
        if self._headroom is not None:
            return _bytes(self._headroom())
        return _sample_headroom(required, self._limits)

    def _room(self, room: Callable[[], int], size: int) -> int:
        """Room under the limit snapshot; re-check a shortfall against fresh limits."""
        available = room()
        if size > available and self._headroom is None:
            limits = _host_memory._cgroup_limits()
            if limits != self._limits:
                self._limits = limits
                available = room()
        return available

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
        with self._locked():
            self._require_open()
            available = self._room(
                lambda: max(
                    0, min(self._budget, self._available(self._reserved + size)) - self._reserved
                ),
                size,
            )
            if size > available:
                raise HostMemoryResourceError(phase, size, available)
            token = self._new_token(size, phase, self._next_id)
            self._next_id += 1
            return token

    def _claim_room(self, token: HostReservation, size: int, *, fresh: bool = False) -> int:
        self._require_open()
        if self._tokens.get(token.id) is not token:
            raise ReservationInvariantError("cannot claim against a released reservation")
        if self.is_scorer(token):
            self._require_scorer_owner(token)
        other = self._reserved - token.capacity_bytes
        required = other + token._claimed + size

        def room() -> int:
            available = (
                _sample_headroom(required)
                if fresh and self._headroom is None
                else self._available(required)
            )
            return max(0, min(token.capacity_bytes, available - other) - token._claimed)

        return room() if fresh else self._room(room, size)

    def _claim(self, token: HostReservation, size: int, phase: str) -> HostAllocationClaim:
        size = _bytes(size)
        with self._locked():
            available = self._claim_room(token, size)
            if size > available:
                raise HostMemoryResourceError(phase, size, available)
            claim = HostAllocationClaim(token, size, phase)
            token._claims.add(claim)
            token._claimed += size
            self._claimed += size
            self._claimed_by_phase[phase] += size
            self._peak_by_phase[phase] = max(
                self._peak_by_phase[phase], self._claimed_by_phase[phase]
            )
            self._claims_by_phase[phase] += 1
            self._peak_claimed = max(self._peak_claimed, self._claimed)
            return claim

    def _release_claim(self, claim: HostAllocationClaim) -> None:
        if self._lock_owner == get_ident():
            # Re-entered from a GC finalizer under this thread's own lock.
            self._deferred.append(claim)
            return
        with self._locked():
            self._release_claim_locked(claim)

    def _release_claim_locked(self, claim: HostAllocationClaim) -> None:
        token = claim._token
        if claim not in token._claims:
            return
        if self.is_scorer(token):
            self._require_scorer_owner(token)
        token._claims.remove(claim)
        token._claimed -= claim.size_bytes
        self._claimed -= claim.size_bytes
        self._claimed_by_phase[claim.phase] -= claim.size_bytes

    def _release(self, token: HostReservation) -> None:
        self._require_coordinator()
        with self._locked():
            if self.is_scorer(token):
                raise ReservationInvariantError("scorer reservation lasts until ledger close")
            if self._tokens.get(token.id) is not token:
                return
            self._release_locked(token)

    def _release_locked(self, token: HostReservation) -> None:
        if token._claims:
            by_phase = token._claim_bytes_by_phase_locked()
            details = ", ".join(f"{phase}={size} B" for phase, size in sorted(by_phase.items()))
            raise ReservationInvariantError(
                f"reservation {token.id} has live allocation claims "
                f"({len(token._claims)} claims, {token._claimed} B): {details}"
            )
        del self._tokens[token.id]
        self._reserved -= token.capacity_bytes

    def close(self) -> None:
        """Assert tasks have drained; release the scorer allowance exactly once."""
        self._require_coordinator()
        with self._locked():
            if self._closed:
                return
            if len(self._tokens) != len(self._scorers):
                raise ReservationInvariantError("cannot close ledger with live task reservations")
            for scorer in self._scorers:
                self._release_locked(scorer)
            self._closed = True

    def snapshot(self) -> ReservationSnapshot:
        with self._locked():
            return ReservationSnapshot(
                budget_bytes=self._budget,
                reserved_bytes=self._reserved,
                claimed_bytes=self._claimed,
                peak_reserved_bytes=self._peak_reserved,
                peak_claimed_bytes=self._peak_claimed,
                active_tasks=len(self._tokens) - (0 if self._closed else len(self._scorers)),
                closed=self._closed,
                peak_claimed_bytes_by_phase=dict(self._peak_by_phase),
                claims_by_phase=dict(self._claims_by_phase),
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

    @property
    def is_scorer(self) -> bool:
        return self._ledger.is_scorer(self)

    @property
    def claimed_bytes(self) -> int:
        """Live logical bytes; inspect under the ledger lock without releasing them."""
        with self._ledger._locked():
            return self._claimed

    def _claim_bytes_by_phase_locked(self) -> Counter[str]:
        totals: Counter[str] = Counter()
        for claim in self._claims:
            totals[claim.phase] += claim.size_bytes
        return totals

    def claim_bytes_by_phase(self) -> Counter[str]:
        """Snapshot allocation categories without retaining any tracked array."""
        with self._ledger._locked():
            return self._claim_bytes_by_phase_locked()

    def claim(self, size: int, phase: str) -> HostAllocationClaim:
        """Claim before allocating; overlapping claims charge old + new storage."""
        return self._ledger._claim(self, size, phase)

    def can_claim(self, size: int) -> bool:
        """Sample live claim room without reserving it or changing accounting."""
        size = _bytes(size)
        with self._ledger._locked():
            return size <= self._ledger._claim_room(self, size, fresh=True)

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

    def __init__(self, token: HostReservation, size: int, phase: str) -> None:
        self._token = token
        self._size = size
        self._phase = phase

    @property
    def size_bytes(self) -> int:
        return self._size

    @property
    def phase(self) -> str:
        return self._phase

    def release(self) -> None:
        """Drop accounting only after the allocation and its aliases are dead."""
        self._token._ledger._release_claim(self)
