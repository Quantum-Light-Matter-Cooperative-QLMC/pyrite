"""Opt-in lifetime accounting for owning NumPy transport buffers.

A task scope binds only its own reservation. No scheduler uses it yet. Claims
follow owning arrays (including any NumPy views retaining their bases), not
lexical scopes or the worker that created them. Native pointers or asynchronous
users must keep an owning Python reference until they finish. This adapter is
not for scorer/device allocations: those need explicit synchronization and
coordinator-owned release.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from math import prod
from operator import index
from threading import Lock
from weakref import finalize

import numpy as np

from ._host_reservations import (
    HostAllocationClaim,
    HostReservation,
    ReservationInvariantError,
)
from .host_memory import HostMemoryResourceError

_TASK: ContextVar[HostReservation | None] = ContextVar("transport_host_reservation", default=None)


@contextmanager
def transport_reservation_scope(token: HostReservation) -> Generator[None]:
    """Bind one task token; never install the coordinator's scorer token."""
    if token.id == 0 or _TASK.get() is not None:
        raise ReservationInvariantError("expected a non-nested transport task reservation")
    reset = _TASK.set(token)
    try:
        yield
    finally:
        _TASK.reset(reset)


def active_transport_reservation() -> HostReservation | None:
    """The current task's allocation envelope, or None on legacy paths."""
    return _TASK.get()


def transport_reservation_active() -> bool:
    return active_transport_reservation() is not None


def require_transport_reservation(expected: HostReservation | None) -> None:
    if active_transport_reservation() is not expected:
        raise ReservationInvariantError("host buffer used outside its transport reservation")


def _identity(array: np.ndarray) -> np.ndarray:
    return array


class _ArrayClaimGroup:
    """Keep one pre-allocation claim until every tracked owning array dies.

    A sentinel reference holds the claim while allocations are being registered.
    On partial failure, keep the full conservative claim until the successfully
    allocated arrays (even those retained by an exception traceback) are dead.
    """

    def __init__(self, claim: HostAllocationClaim) -> None:
        self._claim = claim
        self._lock = Lock()
        self._live = 1
        self._tracked = 0

    def track(self, array: np.ndarray) -> np.ndarray:
        if not isinstance(array, np.ndarray) or not array.flags.owndata:
            raise ReservationInvariantError("host array claim requires an owning NumPy array")
        size = int(array.nbytes)
        if not size:
            return array
        with self._lock:
            self._tracked += size
            exceeded = self._tracked > self._claim.size_bytes
            self._live += 1
        # Do not capture array (even indirectly) in its finalizer. The callback
        # may run on the worker or on the coordinator after payload handoff.
        # If registration itself fails, retain the claim and fail closed.
        watcher = finalize(array, self.drop)
        watcher.atexit = False
        if exceeded:
            raise ReservationInvariantError("host array allocation exceeds its claim")
        return array

    def verify(self) -> None:
        if self._tracked != self._claim.size_bytes:
            raise ReservationInvariantError("host array claim does not match allocated bytes")

    def drop(self) -> None:
        with self._lock:
            self._live -= 1
            last = self._live == 0
        if last:
            self._claim.release()


@contextmanager
def host_array_claims(size: int, phase: str) -> Generator[Callable[[np.ndarray], np.ndarray]]:
    """Preclaim a group of fresh owning arrays; register each before further work.

    Without a task scope this is an identity adapter and makes no admission
    changes. Under a task scope the exact byte sum must match on success. Each
    allocation must be registered immediately, before any potentially failing
    copy or other allocation. Never pass input arrays, aliases, or device arrays.
    """
    token = _TASK.get()
    if token is None:
        yield _identity
        return
    group = _ArrayClaimGroup(token.claim(size, phase))
    try:
        yield group.track
        group.verify()
    except MemoryError as error:
        raise HostMemoryResourceError(phase, size, 0) from error
    finally:
        group.drop()


def copy_host_array(array: np.ndarray, phase: str) -> np.ndarray:
    """Preclaim an owning copy, including copies of sliced/noncontiguous inputs."""
    if not transport_reservation_active():
        return array.copy()
    with host_array_claims(int(array.nbytes), phase) as track:
        return track(array.copy())


def copy_host_arrays(arrays: tuple[np.ndarray, ...], phase: str) -> tuple[np.ndarray, ...]:
    """Preclaim copies that form one retained payload group before copying any."""
    if not transport_reservation_active():
        return tuple(array.copy() for array in arrays)
    size = sum(int(array.nbytes) for array in arrays)
    with host_array_claims(size, phase) as track:
        return tuple(track(array.copy()) for array in arrays)


def zero_host_vector(length: int, phase: str, *, dtype=np.float64) -> np.ndarray:
    """Allocate a known-size host vector without charging input/shared arrays."""
    if not transport_reservation_active():
        return np.zeros(length, dtype=dtype)
    with host_array_claims(length * np.dtype(dtype).itemsize, phase) as track:
        return track(np.zeros(length, dtype=dtype))


def gather_host_vector(values: np.ndarray, indices: np.ndarray, phase: str) -> np.ndarray:
    """Gather a float64 per-electron vector into an owning per-row array."""
    if not transport_reservation_active():
        return values[indices] if indices.size else np.empty(0, dtype=float)
    if values.ndim != 1 or indices.ndim != 1 or values.dtype != np.dtype(np.float64):
        raise ReservationInvariantError("expected a float64 vector and one-dimensional indices")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ReservationInvariantError("host vector gather requires integer indices")
    with host_array_claims(int(indices.size) * values.dtype.itemsize, phase) as track:
        return track(values[indices] if indices.size else np.empty(0, dtype=float))


def midpoint_host_energy(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Charge the sum and output independently, preserving the two FP operations."""
    if not transport_reservation_active():
        return 0.5 * (start + end)
    if start.shape != end.shape or start.dtype != end.dtype or end.dtype != np.dtype(np.float64):
        raise ReservationInvariantError("expected matching float64 midpoint energy arrays")
    size = int(end.nbytes)
    with host_array_claims(size, "representative-energy sum") as track:
        summed = track(start + end)
    with host_array_claims(size, "representative-energy output") as track:
        return track(0.5 * summed)


def claimed_host_array(shape, dtype, phase: str, allocate: Callable[[], np.ndarray]) -> np.ndarray:
    """Claim a known-size, freshly allocated owning host array before its creation.

    The factory must not allocate unaccounted population-sized intermediates.
    The ordinary path calls it directly; no claim or shape inspection occurs.
    """
    if not transport_reservation_active():
        return allocate()
    dimensions = shape if isinstance(shape, tuple) else (shape,)
    size = prod(index(dimension) for dimension in dimensions) * np.dtype(dtype).itemsize
    with host_array_claims(size, phase) as track:
        return track(allocate())


def claimed_zeros(shape, phase: str, *, dtype=float) -> np.ndarray:
    """Zero-filled owning storage with known shape and dtype."""
    return claimed_host_array(shape, dtype, phase, lambda: np.zeros(shape, dtype=dtype))


def require_supported_host_allocation(unsupported: bool, phase: str) -> None:
    """Refuse unaudited allocations while a task reservation is active."""
    if unsupported and transport_reservation_active():
        raise ReservationInvariantError(f"unqualified reservation allocation: {phase}")
