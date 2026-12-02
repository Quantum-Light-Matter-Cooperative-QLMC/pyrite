"""Run-local table pins for CPU transport workers.

Populate on the coordinator before measuring the run's resident baseline.
Workers only read the sealed snapshot: an unknown key must not start a cold
build, touch the persistent shell cache, or evict another worker's table.
The ordinary process path does not install this scope.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass, replace
from threading import get_ident
from types import MappingProxyType
from typing import Any

import numpy as np

from ..._device_access import cpu_transport_worker_active, require_device_access
from ._host_reservations import ReservationInvariantError

_ACTIVE: ContextVar[ThreadTablePins | None] = ContextVar("thread_table_pins", default=None)


class ThreadTablePins:
    """Single coordinator prepares; immutable mapping survives cache eviction."""

    def __init__(self) -> None:
        require_device_access("create transport table pins")
        self._owner = get_ident()
        self._entries: dict[tuple[str, Any], Any] = {}
        self._sealed = False
        self._view = MappingProxyType(self._entries)

    def _check_owner(self) -> None:
        if get_ident() != self._owner or cpu_transport_worker_active():
            raise ReservationInvariantError("table pins belong to their coordinator")

    @contextmanager
    def activate(self) -> Generator[None]:
        """Bind to the coordinator; copy the sealed context into each worker."""
        self._check_owner()
        if _ACTIVE.get() is not None:
            raise ReservationInvariantError("transport table pin scopes cannot nest")
        reset = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(reset)

    def seal(self) -> None:
        self._check_owner()
        self._sealed = True

    def lookup(self, family: str, key: Any) -> Any:
        if cpu_transport_worker_active() and not self._sealed:
            raise ReservationInvariantError("worker entered unsealed transport table pins")
        value = self._view.get((family, key))
        if value is None and self._sealed:
            raise ReservationInvariantError(f"unprepared thread transport table: {family}")
        return value

    def remember(self, family: str, key: Any, value: Any, freeze: Callable[[Any], Any]) -> Any:
        self._check_owner()
        if self._sealed:
            raise ReservationInvariantError("cannot change sealed transport table pins")
        pinned = freeze(value)
        self._entries[family, key] = pinned
        return pinned

    @property
    def count(self) -> int:
        return len(self._view)


def lookup_thread_table(family: str, key: Any) -> Any:
    """Workers never consult the ordinary LRU or build an unprepared table."""
    pins = _ACTIVE.get()
    if pins is None:
        if cpu_transport_worker_active():
            raise ReservationInvariantError(f"missing thread transport table pins: {family}")
        return None
    return pins.lookup(family, key)


def remember_thread_table(family: str, key: Any, value: Any, freeze: Callable[[Any], Any]) -> Any:
    pins = _ACTIVE.get()
    return value if pins is None else pins.remember(family, key, value, freeze)


def thread_tables_active() -> bool:
    """Include worker entry without a scope so missing pins fail closed."""
    return _ACTIVE.get() is not None or cpu_transport_worker_active()


def freeze_thread_table(value: Any) -> Any:
    """Copy scientific input data without changing ordinary cache objects."""
    if isinstance(value, np.ndarray):
        snapshot = value.copy()
        snapshot.flags.writeable = False
        return snapshot
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze_thread_table(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_thread_table(item) for item in value)
    if is_dataclass(value):
        return replace(
            value,
            **{
                field.name: freeze_thread_table(getattr(value, field.name))
                for field in fields(value)
            },
        )
    return value
