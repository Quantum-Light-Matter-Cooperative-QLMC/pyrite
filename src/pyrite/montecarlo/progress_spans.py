"""Nested fractional progress inside one spectrum stage (#1955).

An in-process run with a progress sink installs a :class:`StageProgress`
root (``runner.transport_options.run_progress``). Each spectrum stage then
owns the interval ``[0, 1]``; a loop divides its current interval among its
items with :func:`steps`, and a phase claims an explicit sub-interval with
:func:`share`. Work nested inside an item reports within that item's slice,
so fractions compose across the fiber pass, electron-block, reflection-row
and bin-reduction loops without any of them knowing the others.

Fractions are monotone within a stage and bounded by 1, but not
time-linear: items get equal shares. Without a root every helper costs one
context-variable read and reports nothing; worker threads and processes
never inherit a root. Reporting is host bookkeeping only and never changes
what is computed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from time import monotonic

#: Seconds between in-stage reports; stage starts always report.
REPORT_INTERVAL_S = 0.1

_SEPARATOR = " · "
_NULL = nullcontext()


class StageProgress:
    """Monotone, rate-limited fraction of the running spectrum stage.

    ``emit(stage, fraction, detail)`` receives the stage name, its completed
    fraction in ``[0, 1]`` and the innermost loop's position text (or
    ``None``). Reports outside a started stage are dropped.
    """

    def __init__(
        self,
        emit: Callable[[str, float, str | None], None],
        *,
        interval: float = REPORT_INTERVAL_S,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._emit = emit
        self._interval = interval
        self._clock = clock
        self.stage: str | None = None
        self.fraction = 0.0
        self._last = -math.inf

    def begin(self, stage: str) -> None:
        """Start ``stage`` at fraction 0 and report it."""
        self.stage = stage
        self.fraction = 0.0
        self._last = self._clock()
        self._emit(stage, 0.0, None)

    def end(self) -> None:
        """Stop attributing reports to the finished stage."""
        self.stage = None

    def report(self, fraction: float, detail: str | None) -> None:
        if self.stage is None:
            return
        fraction = min(max(fraction, self.fraction), 1.0)
        self.fraction = fraction
        now = self._clock()
        if now - self._last < self._interval:
            return
        self._last = now
        self._emit(self.stage, fraction, detail)


class _Span:
    """The ``[lo, hi)`` slice of the root stage owned by the current work."""

    __slots__ = ("hi", "lo", "prefix", "root")

    def __init__(self, root: StageProgress, lo: float, hi: float, prefix: str) -> None:
        self.root, self.lo, self.hi, self.prefix = root, lo, hi, prefix

    def at(self, fraction: float) -> float:
        return self.lo + (self.hi - self.lo) * fraction

    def child(self, start: float, stop: float, prefix: str) -> _Span:
        return _Span(self.root, self.at(start), self.at(stop), prefix)

    def report(self, fraction: float, detail: str | None = None) -> None:
        text = self.prefix + detail if detail else self.prefix.removesuffix(_SEPARATOR)
        self.root.report(self.at(fraction), text or None)


_SPAN: ContextVar[_Span | None] = ContextVar("pyrite_progress_span", default=None)


@contextmanager
def install(root: StageProgress):
    """Make ``root`` the progress target of spectrum work in this context."""
    token = _SPAN.set(_Span(root, 0.0, 1.0, ""))
    try:
        yield root
    finally:
        _SPAN.reset(token)


def active_root() -> StageProgress | None:
    """The installed root, else ``None``."""
    span = _SPAN.get()
    return None if span is None else span.root


def active() -> bool:
    """Whether any work in this context reports progress."""
    return _SPAN.get() is not None


@contextmanager
def _enter(span: _Span, end: float, detail: str | None):
    token = _SPAN.set(span)
    try:
        yield
    finally:
        _SPAN.reset(token)
    parent = _SPAN.get()
    if parent is not None:
        parent.report(end, detail)


def share(start: float, stop: float, label: str | None = None):
    """Context giving the enclosed work ``[start, stop)`` of the current span.

    The span reports ``stop`` on exit. ``label`` prefixes nested detail.
    """
    span = _SPAN.get()
    if span is None:
        return _NULL
    prefix = span.prefix if label is None else span.prefix + label + _SEPARATOR
    return _enter(span.child(start, stop, prefix), stop, label)


class Steps:
    """Equal shares of the current span for ``total`` loop items."""

    __slots__ = ("_span", "_total", "_unit")

    def __init__(self, span: _Span, total: int, unit: str) -> None:
        self._span, self._total, self._unit = span, total, unit

    def _position(self, done: int) -> str | None:
        # A single item adds no position to the detail text.
        return None if self._total == 1 else f"{self._unit} {done:,}/{self._total:,}"

    def item(self, index: int, count: int = 1):
        """Context owning items ``index .. index + count - 1``; reports their end."""
        stop = min(index + count, self._total)
        position = self._position(stop)
        prefix = self._span.prefix + (position + _SEPARATOR if position else "")
        child = self._span.child(index / self._total, stop / self._total, prefix)
        return _enter(child, stop / self._total, position)

    def tick(self, done: int) -> None:
        """Report ``done`` finished items of a loop that nests no reporting work."""
        self._span.report(min(done, self._total) / self._total, self._position(done))


class _NullSteps:
    __slots__ = ()

    def item(self, index: int, count: int = 1):
        return _NULL

    def tick(self, done: int) -> None:
        return None


_NULL_STEPS = _NullSteps()


def steps(total: int, unit: str) -> Steps | _NullSteps:
    """Divide the current span among ``total`` items counted in ``unit``."""
    span = _SPAN.get()
    if span is None or total <= 0:
        return _NULL_STEPS
    return Steps(span, int(total), unit)


def tracked(function, total: int, unit: str):
    """``function`` whose successive calls are the items of :func:`steps`.

    Returns ``function`` itself without a root, so untracked loops keep their
    call shape. Calls past ``total`` share the last item.
    """
    progress = steps(total, unit)
    if isinstance(progress, _NullSteps):
        return function
    calls = iter(range(progress._total))

    def call(*args, **kwargs):
        with progress.item(next(calls, progress._total - 1)):
            return function(*args, **kwargs)

    return call


def weighted_ticks(weights, unit: str):
    """Callable reporting cumulative ``weights[:k]`` share after ``k`` items.

    For a leaf loop whose items differ in cost by a known proxy (lines times
    modes of a bin-reduction rectangle). ``None`` without a root.
    """
    span = _SPAN.get()
    if span is None:
        return None
    cumulative = []
    running = 0.0
    for weight in weights:
        running += float(weight)
        cumulative.append(running)
    total = running or 1.0
    count = len(cumulative)

    def tick(done: int) -> None:
        if done <= 0:
            return
        span.report(cumulative[min(done, count) - 1] / total, f"{unit} {done:,}/{count:,}")

    return tick


__all__ = [
    "REPORT_INTERVAL_S",
    "StageProgress",
    "Steps",
    "active",
    "active_root",
    "install",
    "share",
    "steps",
    "tracked",
    "weighted_ticks",
]
