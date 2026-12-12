"""Per-case reuse of immutable scoring inputs across blocks and shards (#2012).

A case scored block by block (shard-summed scoring, the streamed route) used
to rebuild and re-upload the same immutable inputs for every block: BremsLib
interpolation tables, reflection coupling tables and prepared line data. A
:func:`case_constants_scope` opened by the code that owns the case's blocks
keeps them for the case and drops every reference when the scope closes, so
no cached device array outlives its case.

Only the thread that opened a scope reads or fills it. A context copied into
another thread (thread transport workers copy the coordinator's context) sees
the scope but bypasses it, so producers never share or mutate scorer state.
An experimental scoring lane (#2013) is a persistent thread that scores many
of the case's blocks: it creates its own :class:`CaseConstants` and adopts it
for each block with :func:`adopt_case_constants`, so lanes never share one.
Cached values are read-only: callers must not write into a returned array.
Device bytes held here are ordinary live pool bytes, so the scorer's device
headroom (:func:`pyrite.montecarlo.runner.electron_blocks.device_headroom_bytes`)
already charges them.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_SCOPE: ContextVar[CaseConstants | None] = ContextVar("pyrite_case_constants", default=None)


class CaseConstants:
    """One case's immutable scoring inputs, keyed by owner identity and key.

    ``anchors`` are the host objects a value was derived from. The scope keeps
    them alive, so their ``id`` cannot be reused by another object while an
    entry keyed on it exists.
    """

    def __init__(self) -> None:
        self._thread = threading.get_ident()
        self._entries: dict[tuple, tuple[tuple, Any]] = {}
        self._tables: dict[Hashable, dict] = {}
        self.closed = False
        self.hits = 0
        self.misses = 0
        self.nbytes = 0

    def usable(self) -> bool:
        return not self.closed and threading.get_ident() == self._thread

    def constant[T](self, kind: str, anchors: tuple, key: Hashable, build: Callable[[], T]) -> T:
        entry_key = (kind, tuple(id(anchor) for anchor in anchors), key)
        entry = self._entries.get(entry_key)
        if entry is not None:
            self.hits += 1
            return entry[1]
        value = build()
        self.misses += 1
        self._entries[entry_key] = (anchors, value)
        self.nbytes += _nbytes(value)
        return value

    def table_cache(self, key: Hashable, initial: Callable[[], dict]) -> dict:
        """The case's shared scorer table cache for ``key`` (a frozen plan)."""
        cache = self._tables.get(key)
        if cache is None:
            cache = self._tables[key] = initial()
        return cache

    def close(self) -> None:
        self.closed = True
        self._entries.clear()
        self._tables.clear()


@contextmanager
def case_constants_scope() -> Generator[CaseConstants]:
    """Keep one case's immutable scoring inputs until the block loop ends.

    Nested scopes on the same thread reuse the outer one: the case owner is the
    outermost loop. Entries are released on exit, normal or not.
    """
    current = _SCOPE.get()
    if current is not None and current.usable():
        yield current
        return
    scope = CaseConstants()
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)
        scope.close()


@contextmanager
def adopt_case_constants(scope: CaseConstants) -> Generator[CaseConstants]:
    """Make ``scope``, created on this thread, the active one for this block.

    The creator closes it when its case ends; adopting neither opens nor
    closes it.
    """
    if not scope.usable():
        raise RuntimeError("a case constants scope is used only by its creating thread")
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


def active_case_constants() -> CaseConstants | None:
    """The scope this thread may use, or ``None``."""
    scope = _SCOPE.get()
    return scope if scope is not None and scope.usable() else None


def case_constant[T](kind: str, anchors: tuple, key: Hashable, build: Callable[[], T]) -> T:
    """``build()``, reused for the rest of the case when a scope is open."""
    scope = active_case_constants()
    if scope is None:
        return build()
    return scope.constant(kind, anchors, key, build)


def drop_case_constants() -> None:
    """Release the open scope's staged constants (device OOM recovery); keep the scope.

    Shared scorer table caches stay, as a streamed scorer keeps its own.
    """
    scope = active_case_constants()
    if scope is not None:
        scope._entries.clear()
        scope.nbytes = 0


def _nbytes(value: Any) -> int:
    size = getattr(value, "nbytes", None)
    if isinstance(size, int):
        return size
    fields = getattr(value, "__slots__", None)
    if fields:
        return sum(_nbytes(getattr(value, name, None)) for name in fields)
    if isinstance(value, tuple | list):
        return sum(_nbytes(item) for item in value)
    return 0


def case_array(xp, array, dtype):
    """Stage a small immutable host input once per scorer and working dtype.

    Vectors and interpolation axes can be rebuilt for each shard. Key by
    exact host contents so equal copies hit, and never anchor a block's
    parent array. Device inputs must not be read back to form the key.
    """
    import numpy as np

    scope = active_case_constants()
    if scope is None or xp is np or not isinstance(array, np.ndarray):
        return xp.asarray(array, dtype=dtype)
    key = (np.dtype(dtype), array.dtype, array.shape, array.tobytes())
    return scope.constant("host-array", (xp,), key, lambda: xp.asarray(array, dtype=dtype))
