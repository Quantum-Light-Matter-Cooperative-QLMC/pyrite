"""Role guard for CPU transport in a shared accelerator interpreter.

This is a targeted guard at PyRITE-owned device seams, not a sandbox for
arbitrary CuPy calls. Only the internal qualification route installs this role.
"""

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import Lock, get_ident
from typing import Literal


class DeviceOwnershipError(RuntimeError):
    """Fatal topology violation: a CPU transport worker attempted device work."""


_CPU_TRANSPORT: ContextVar[bool] = ContextVar("cpu_transport_worker", default=False)


# Ordinary runner entries may overlap as before. Only an explicitly acquired
# exclusive lease prohibits competing entries. Context identity authorizes the
# workers submitted by that lease, not arbitrary threads with a worker role.
_EntryKind = Literal["public", "transport", "scoring"]
_LEASE_CONTEXT: ContextVar[object | None] = ContextVar("thread_pipeline_lease", default=None)
_lock = Lock()
_entries: dict[int, int] = {}
# Threads currently scoring for the lease owner, each on its own stream (#2013).
_lanes: set[int] = set()
_owner: int | None = None
_lease: object | None = None
_poisoned = False


def _after_fork() -> None:
    # Legacy process-fed execution must not inherit parent thread ownership.
    global _lock, _owner, _lease
    _lock = Lock()
    _entries.clear()
    _lanes.clear()
    _owner = _lease = None
    _LEASE_CONTEXT.set(None)
    _CPU_TRANSPORT.set(False)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def cpu_transport_worker_active() -> bool:
    return _CPU_TRANSPORT.get()


def require_device_access(operation: str) -> None:
    """Reject worker-side device operations before any backend side effect."""
    if _CPU_TRANSPORT.get():
        raise DeviceOwnershipError(f"CPU transport worker cannot {operation}")
    with _lock:
        if _poisoned:
            raise DeviceOwnershipError("unresolved thread pipeline drain; restart process")
        if _owner is not None and not _leased_device_thread(get_ident()):
            raise DeviceOwnershipError(f"exclusive GPU coordinator owns {operation}")


def _leased_device_thread(thread: int) -> bool:
    """The lease owner or one of its registered scoring lanes; call under the lock."""
    return _LEASE_CONTEXT.get() is _lease and (thread == _owner or thread in _lanes)


@contextmanager
def scoring_lane_scope() -> Generator[None]:
    """Let this thread score on the device for the active exclusive lease.

    Only work submitted by the coordinator carries the lease context, so an
    unrelated thread cannot register. The coordinator itself, a CPU transport
    worker and a nested lane are refused. Lease release refuses live lanes.
    """
    if _CPU_TRANSPORT.get():
        raise DeviceOwnershipError("CPU transport worker cannot become a scoring lane")
    thread = get_ident()
    with _lock:
        if _poisoned:
            raise DeviceOwnershipError("unresolved thread pipeline drain; restart process")
        if _lease is None or _LEASE_CONTEXT.get() is not _lease:
            raise DeviceOwnershipError("a scoring lane requires the active exclusive lease")
        if thread == _owner or thread in _lanes:
            raise DeviceOwnershipError("scoring lanes cannot nest or run on the coordinator")
        _lanes.add(thread)
    try:
        yield
    finally:
        with _lock:
            _lanes.discard(thread)


@contextmanager
def cpu_transport_worker_scope() -> Generator[None]:
    """Bind the role to one task context and unwind even on BaseException."""
    if _CPU_TRANSPORT.get():
        raise DeviceOwnershipError("CPU transport worker scopes cannot nest")
    token = _CPU_TRANSPORT.set(True)
    try:
        yield
    finally:
        _CPU_TRANSPORT.reset(token)


@contextmanager
def exclusive_runner_scope() -> Generator[None]:
    """Acquire one thread-pipeline lease in an otherwise idle interpreter.

    At most one guarded runner entry may be active, and only on this thread:
    the qualification entry itself. Acquiring the lease inside another
    ``run_cases`` (for example from its callback) is refused.

    Never wait on another run. Leave the lease held on a broken drain contract
    rather than allow a competing run to modify the backend under live work.
    The coordinator must join every worker before leaving this scope, including
    workers not currently inside a guarded runner entry.
    """
    global _owner, _lease
    owner = get_ident()
    marker = object()
    require_device_access("acquire an exclusive runner lease")
    with _lock:
        depth = _entries.get(owner, 0)
        if _lease is not None or depth > 1 or sum(_entries.values()) != depth:
            raise DeviceOwnershipError("exclusive runner lease requires an idle interpreter")
        _owner, _lease = owner, marker
    reset = _LEASE_CONTEXT.set(marker)
    try:
        yield
    except BaseException as error:
        try:
            _release_exclusive(owner, depth)
        except DeviceOwnershipError as cleanup:
            error.add_note(str(cleanup))
        raise
    else:
        _release_exclusive(owner, depth)
    finally:
        _LEASE_CONTEXT.reset(reset)


def poison_exclusive_runner() -> None:
    """Fail closed after a feed could not prove its workers/device drained.

    Only the active coordinator can poison its lease. There is no reset; even
    a fork child inherits the refusal (an accelerator context is not fork-safe).
    """
    global _poisoned
    with _lock:
        if _lease is None or get_ident() != _owner or _LEASE_CONTEXT.get() is not _lease:
            raise DeviceOwnershipError("only the exclusive coordinator can poison its lease")
        _poisoned = True


def _release_exclusive(owner: int, depth: int) -> None:
    global _owner, _lease
    with _lock:
        if _poisoned:
            raise DeviceOwnershipError("unresolved thread pipeline drain; restart process")
        if _entries != ({owner: depth} if depth else {}):
            raise DeviceOwnershipError("exclusive runner lease exited with live runner entries")
        if _lanes:
            raise DeviceOwnershipError("exclusive runner lease exited with live scoring lanes")
        _owner = _lease = None


def _check_entry(kind: _EntryKind, thread: int) -> None:
    """Called under the ownership lock before an entry is registered."""
    if _poisoned:
        raise DeviceOwnershipError("unresolved thread pipeline drain; restart process")
    worker = cpu_transport_worker_active()
    if worker and kind != "transport":
        raise DeviceOwnershipError("CPU transport worker cannot enter a non-transport runner")
    if _lease is None:
        return
    if _LEASE_CONTEXT.get() is not _lease:
        raise DeviceOwnershipError("runner entry conflicts with exclusive thread pipeline")
    if kind == "transport" and worker and thread != _owner:
        return
    if kind == "scoring" and not worker and (thread == _owner or thread in _lanes):
        return
    raise DeviceOwnershipError("runner entry conflicts with exclusive thread pipeline")


@contextmanager
def runner_entry_scope(kind: _EntryKind = "public") -> Generator[None]:
    """Register a runner entry before it can mutate state or launch work."""
    thread = get_ident()
    with _lock:
        _check_entry(kind, thread)
        _entries[thread] = _entries.get(thread, 0) + 1
    try:
        yield
    finally:
        with _lock:
            depth = _entries[thread] - 1
            if depth:
                _entries[thread] = depth
            else:
                del _entries[thread]


def _guard_entry[**P, R](function: Callable[P, R], kind: _EntryKind) -> Callable[P, R]:
    @wraps(function)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
        with runner_entry_scope(kind):
            return function(*args, **kwargs)

    return guarded


def guard_runner_entry[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Reject public runner reentry while an exclusive pipeline is active."""
    return _guard_entry(function, "public")


def guard_transport_entry[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    return _guard_entry(function, "transport")


def guard_scoring_entry[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    return _guard_entry(function, "scoring")
