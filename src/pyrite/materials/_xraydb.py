"""The one gate to xraydb's shared database session (#2013).

xraydb 4.6.2 answers every query, including its lazily filled table caches,
through a single process-wide SQLAlchemy ``Session`` without locking (its
``XrayDB._db_lock`` is never taken). A Session is not thread-safe. Under
free-threaded scoring lanes, two lanes preparing their first line tables at
once made ``chantler_energies`` raise ``MultipleResultsFound``, a sqlite
``InterfaceError`` or ``IndexError``, and could leave the session unusable.

Every PyRITE call into xraydb holds :data:`_LOCK` through :func:`xraydb_locked`.
That includes reads of the database's row cache and the spline evaluation
that consumes it. Callers memoize results above this layer, so the lock is
taken once per new request, never per block. ``tests/materials/test_xraydb_gate.py``
keeps every other module from importing xraydb.
"""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from types import ModuleType

# Reentrant: a locked caller may reach another locked helper.
_LOCK = threading.RLock()


@contextmanager
def xraydb_locked() -> Generator[ModuleType]:
    """Yield the ``xraydb`` module with exclusive use of its database session."""
    import xraydb

    with _LOCK:
        yield xraydb


def xraydb_module() -> ModuleType:
    """The ``xraydb`` module itself, for version checks and legacy re-export only.

    Calls made through it bypass the lock and must not run concurrently.
    """
    import xraydb

    return xraydb
