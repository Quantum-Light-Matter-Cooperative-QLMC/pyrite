"""Coordinator-owned host upload commitments for the future GPU pipeline.

An upload is not complete when its Python call returns. Keep the logical
commitments through the scoring phase, including asynchronous copies and error
tracebacks. This is deliberately conservative: repeated staging charges add
up until the coordinator explicitly finishes. It is not a complete inventory
of the native allocator, pinned-memory pool, or spectrum result storage.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident

from ._host_reservations import HostAllocationClaim, HostReservation, ReservationInvariantError

_ACTIVE: ContextVar[ScorerHostClaims | None] = ContextVar("scorer_host_claims", default=None)


class ScorerHostClaims:
    """One scoring phase's explicit upload commitments; coordinator only."""

    def __init__(self, reservation: HostReservation) -> None:
        if reservation.id != 0:
            raise ReservationInvariantError("scorer staging requires the scorer reservation")
        self._token = reservation
        self._owner = get_ident()
        self._claims: list[HostAllocationClaim] = []
        self._finished = False

    def _check_owner(self) -> None:
        if get_ident() != self._owner:
            raise ReservationInvariantError("scorer staging belongs to its coordinator")

    def charge(self, size: int, phase: str) -> None:
        self._check_owner()
        if self._finished or _ACTIVE.get() is not self:
            raise ReservationInvariantError("scorer staging is outside its active scope")
        self._claims.append(self._token.claim(size, phase))

    @contextmanager
    def activate(self) -> Generator[None]:
        """Bind the scorer context without releasing claims on scope exit."""
        self._check_owner()
        if self._finished or _ACTIVE.get() is not None:
            raise ReservationInvariantError(
                "scorer staging scopes cannot nest or reopen after finish"
            )
        reset = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(reset)

    def finish(self, synchronize_and_drop: Callable[[], None]) -> None:
        """Drain GPU work and drop upload references before releasing credit.

        The supplied coordinator cleanup must synchronize all streams and drop
        staging references, including those held by tracebacks. If cleanup
        fails, retain every claim, allowing explicit retry after cleanup.
        Never use this as a generic allocation scope or release on a failed
        device synchronization. Retained outputs need independent accounting.
        """
        self._check_owner()
        if _ACTIVE.get() is self:
            raise ReservationInvariantError("leave the scorer scope before finishing")
        if self._finished:
            return
        synchronize_and_drop()
        for claim in self._claims:
            claim.release()
        self._claims.clear()
        self._finished = True


def charge_scorer_host_staging(size: int, phase: str) -> None:
    """Pre-admit a known host upload commitment, or no-op on legacy paths."""
    active = _ACTIVE.get()
    if active is not None:
        active.charge(size, phase)
