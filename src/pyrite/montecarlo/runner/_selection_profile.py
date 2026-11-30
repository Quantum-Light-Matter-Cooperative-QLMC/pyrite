"""Opt-in inclusive timings for reflection selection (#1566).

Context-local and execution-only: never written to a scientific case or
selection record. Synchronization is explicitly requested by a benchmark;
nested phase times are inclusive, not additive. Worker processes need their
own scope; parent timings include worker waits and transfers.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

_ACTIVE: ContextVar[tuple | None] = ContextVar("selection_profile", default=None)


@contextmanager
def selection_profile(*, synchronize=None):
    """Collect phase counts and seconds; optionally fence the device."""
    stats = {}
    token = _ACTIVE.set((stats, synchronize))
    try:
        yield stats
    finally:
        _ACTIVE.reset(token)


@contextmanager
def selection_phase(name):
    active = _ACTIVE.get()
    if active is None:
        yield
        return
    stats, synchronize = active
    if synchronize is not None:
        synchronize()
    start = perf_counter()
    try:
        yield
    finally:
        if synchronize is not None:
            synchronize()
        row = stats.setdefault(name, {"calls": 0, "seconds": 0.0})
        row["calls"] += 1
        row["seconds"] += perf_counter() - start


def measured_selection(name):
    """Avoid entering a timing context when profiling is disabled."""

    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            if _ACTIVE.get() is None:
                return function(*args, **kwargs)
            with selection_phase(name):
                return function(*args, **kwargs)

        return call

    return decorate


def selection_call(name, function, *args, **kwargs):
    """Time one named operation without changing its arguments/result."""
    if _ACTIVE.get() is None:
        return function(*args, **kwargs)
    with selection_phase(name):
        return function(*args, **kwargs)
