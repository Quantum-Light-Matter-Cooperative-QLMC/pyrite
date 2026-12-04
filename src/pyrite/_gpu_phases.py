"""Opt-in GPU phase instrumentation: NVTX ranges, event timing, capture window.

Scoring code marks phases with :func:`phase`. Disabled (the default), every
call returns one shared no-op context manager: no device call, no
synchronization, no allocation, and no environment read after import. Three
independent switches enable it:

* ``PYRITE_GPU_PHASES`` (any nonempty value other than ``0``) or the existing
  Nsight handoff ``PYRITE_MC_NSYS`` turn on NVTX ranges for the whole process.
  Both are read once, at import; :func:`refresh_from_environment` re-reads.
* :func:`phase_timing` records a device event pair per range on the current
  (launching) stream from a pool allocated before the timed region. Events are
  resolved by :meth:`PhaseRecorder.resolve` once, after the caller's existing
  end-of-scoring synchronization; ranges never synchronize.
* :func:`capture_window` brackets warmed repetitions with
  ``cudaProfilerStart``/``cudaProfilerStop`` and asserts that the named kernels
  were launched inside the window.

Range names are stable and machine parseable::

    [<arm>/]<phase>        arm = ref | cand  [.<arm id>]

for example ``brems.fused_kernel`` or ``cand.p0_all/brems.row_tile``
(:data:`RANGE_NAME`). :func:`phase_arm` sets the arm prefix. Ranges nest; a
range's GPU and CPU times are inclusive of its children, so values of
different phases must not be added (see :meth:`PhaseRecorder.summary`).

Device work goes through one :class:`_DeviceTracer` per backend. CUDA uses
CuPy NVTX and profiler controls. ROCm uses CuPy HIP events and the ROCprofiler
SDK ROCTx library, independently of CuPy's legacy marker shims. ROCm capture
windows are marked for trace filtering. CPU records host submission times.
Instrumentation never changes a computed value.
"""

import os
import re
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

#: Environment switch for process-wide NVTX ranges.
PHASES_ENV = "PYRITE_GPU_PHASES"
#: Existing Nsight child handoff (``pyrite remote --nsys``, ``runs.scan``).
NSYS_ENV = "PYRITE_MC_NSYS"
#: Grammar of every emitted range name.
RANGE_NAME = re.compile(
    r"^(?:(?P<role>ref|cand)(?:\.(?P<arm>[A-Za-z0-9_-]+))?/)?"
    r"(?P<phase>[a-z0-9_]+(?:\.[a-z0-9_]+)*)$"
)
_ARM_ID = re.compile(r"^[A-Za-z0-9_-]+$")
#: Outer range of a :func:`capture_window` and of each of its repetitions.
CAPTURE_WINDOW_RANGE = "capture.window"
CAPTURE_REP_RANGE = "capture.rep"


class _NullPhase:
    """Shared do-nothing context manager returned on the disabled path."""

    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_NULL = _NullPhase()


class _DeviceTracer:
    """Backend seam: ranges, timing events and a profiler window (no-op base)."""

    name = "cpu"
    ranges = False
    events = False
    profiler = False

    def push(self, message: str) -> None:
        """Open a named range."""

    def pop(self) -> None:
        """Close the innermost range."""

    def event_pair(self):
        raise RuntimeError(f"{self.name} has no device timing events")

    def elapsed_ms(self, pair) -> float:
        raise RuntimeError(f"{self.name} has no device timing events")

    def wait(self, pair) -> None:
        """Block until the pair's end event completed."""

    def start_profiler(self) -> None:
        raise RuntimeError(f"capture_window requires CUDA, not {self.name}")

    def stop_profiler(self) -> None:
        """Close the profiler window."""

    def synchronize(self) -> None:
        """Wait for the device."""


class _EventTracer(_DeviceTracer):
    events = True

    def __init__(self, cp):
        self.cp = cp

    def event_pair(self):
        return self.cp.cuda.Event(), self.cp.cuda.Event()

    def elapsed_ms(self, pair) -> float:
        return float(self.cp.cuda.get_elapsed_time(*pair))

    def synchronize(self) -> None:
        self.cp.cuda.Device().synchronize()


class _CudaTracer(_EventTracer):
    name = "cuda"
    profiler = True

    def __init__(self, cp, ranges: bool):
        super().__init__(cp)
        from cupy.cuda import nvtx

        self.ranges = ranges
        self.push = nvtx.RangePush
        self.pop = nvtx.RangePop

    def wait(self, pair) -> None:
        pair[1].synchronize()

    def start_profiler(self) -> None:
        from cupy.cuda import profiler

        profiler.start()

    def stop_profiler(self) -> None:
        from cupy.cuda import profiler

        profiler.stop()


class _HipTracer(_EventTracer):
    name = "rocm"

    def __init__(self, cp, ranges: bool):
        super().__init__(cp)
        self.markers = None
        if ranges:
            self.enable_markers()

    def enable_markers(self) -> None:
        from ._roctx import load_markers

        self.markers, self.marker_reason = load_markers()
        self.ranges = self.markers is not None

    def push(self, message: str) -> None:
        assert self.markers is not None
        self.markers.roctxRangePushA(message.encode())

    def pop(self) -> None:
        assert self.markers is not None
        self.markers.roctxRangePop()


class _NamedTracer(_DeviceTracer):
    def __init__(self, name: str):
        self.name = name


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip() not in ("", "0")


@dataclass
class _State:
    env_ranges: bool = False
    tracer: _DeviceTracer | None = None
    recorder: "PhaseRecorder | None" = None
    prefix: str = ""


_STATE = _State()
_ACTIVE = False


def _refresh_active():
    global _ACTIVE
    _ACTIVE = _STATE.env_ranges or _STATE.recorder is not None


def refresh_from_environment() -> bool:
    """Re-read the NVTX switches; return whether process-wide ranges are on."""
    _STATE.env_ranges = _env_enabled(PHASES_ENV) or _env_enabled(NSYS_ENV)
    _STATE.tracer = None
    _refresh_active()
    return _STATE.env_ranges


refresh_from_environment()


def enabled() -> bool:
    """Whether :func:`phase` currently does anything."""
    return _ACTIVE


def _resolve_tracer() -> _DeviceTracer:
    from ._backend import xp

    if getattr(xp, "__name__", "") != "cupy":
        return _NamedTracer("cpu")
    if xp.cuda.runtime.is_hip:
        return _HipTracer(xp, _STATE.env_ranges)
    return _CudaTracer(xp, _STATE.env_ranges)


def _tracer() -> _DeviceTracer:
    """The active backend's tracer, resolved on first enabled use (lazy CuPy)."""
    tracer = _STATE.tracer
    if tracer is None:
        tracer = _STATE.tracer = _resolve_tracer()
    return tracer


def backend_name() -> str:
    """``"cuda"``, ``"rocm"`` or ``"cpu"``: the tracer the active backend gets."""
    return _tracer().name


class _Phase:
    __slots__ = ("kernel", "name", "slot", "tracer")

    def __init__(self, name, kernel):
        self.name = _STATE.prefix + name
        self.kernel = kernel
        self.slot = None
        self.tracer = _tracer()

    def __enter__(self):
        if self.tracer.ranges:
            self.tracer.push(self.name)
        recorder = _STATE.recorder
        if recorder is not None:
            self.slot = recorder._open(self.name, self.kernel)
        return

    def __exit__(self, *exc):
        recorder = _STATE.recorder
        if recorder is not None and self.slot is not None:
            recorder._close(self.slot)
        if self.tracer.ranges:
            self.tracer.pop()
        return False


def phase(name: str, *, kernel: str | None = None):
    """Context manager marking one phase; a shared no-op when disabled.

    ``kernel`` names the device kernel this range launches, so a
    :func:`capture_window` can assert it ran. Do not open a phase per element
    of a hot loop: one per launch or row tile is the intended granularity.
    """
    if not _ACTIVE:
        return _NULL
    return _Phase(name, kernel)


@contextmanager
def phase_arm(role: str, arm_id: str | None = None):
    """Prefix ranges opened inside with ``ref/``, ``cand/`` or ``cand.<id>/``."""
    if role not in ("ref", "cand"):
        raise ValueError("phase arm role must be 'ref' or 'cand'")
    if arm_id is not None and not _ARM_ID.match(arm_id):
        raise ValueError("phase arm id must match [A-Za-z0-9_-]+")
    previous = _STATE.prefix
    _STATE.prefix = role + ("" if arm_id is None else f".{arm_id}") + "/"
    try:
        yield _STATE.prefix
    finally:
        _STATE.prefix = previous


@dataclass(frozen=True)
class PhaseRecord:
    """One closed range: inclusive device and host-submission times (ms)."""

    name: str
    depth: int
    parent: int | None
    kernel: str | None
    gpu_ms: float | None
    cpu_submit_ms: float


@dataclass
class PhaseRecorder:
    """Event-pair recorder with a bounded, preallocated pool.

    ``capacity`` ranges are recorded per resolve; further ranges still emit
    NVTX but are counted in ``dropped`` instead of allocating events.
    ``events`` is ``False`` when the backend has none (CPU).
    Only the thread that opened the recorder is recorded; ranges from other
    threads (pipelined scorers) still emit NVTX, which is per thread.
    """

    capacity: int = 512
    events: bool = True
    backend: str = "cpu"
    dropped: int = 0
    launches: dict[str, int] = field(default_factory=dict)
    _tracer: _DeviceTracer = field(default_factory=_DeviceTracer, repr=False)
    _pool: list = field(default_factory=list, repr=False)
    _rows: list = field(default_factory=list, repr=False)
    _stack: list = field(default_factory=list, repr=False)
    _thread: int = field(default_factory=threading.get_ident, repr=False)

    def __post_init__(self):
        if self.capacity < 1:
            raise ValueError("phase recorder capacity must be positive")
        self._tracer = _tracer()
        self.backend = self._tracer.name
        self.events = self.events and self._tracer.events
        if self.events:
            self._pool = [self._tracer.event_pair() for _ in range(self.capacity)]

    def _open(self, name, kernel):
        if threading.get_ident() != self._thread:
            return None
        if kernel is not None:
            self.launches[kernel] = self.launches.get(kernel, 0) + 1
        index = len(self._rows)
        if index >= self.capacity:
            self.dropped += 1
            return None
        parent = self._stack[-1] if self._stack else None
        if self.events:
            self._pool[index][0].record()
        self._rows.append([name, len(self._stack), parent, kernel, time.perf_counter_ns(), None])
        self._stack.append(index)
        return index

    def _close(self, index):
        row = self._rows[index]
        row[5] = time.perf_counter_ns()
        if self.events:
            self._pool[index][1].record()
        self._stack.pop()

    def resolve(self) -> list[PhaseRecord]:
        """Elapsed times of all closed ranges; call after the caller's sync.

        CUDA retains its final event wait. HIP relies on the caller's existing
        synchronization and does not issue another wait.
        """
        if self._stack:
            raise RuntimeError("phase recorder resolved with open ranges")
        rows = self._rows
        gpu: list[float | None] = [None] * len(rows)
        if self.events and rows:
            self._tracer.wait(self._pool[len(rows) - 1])
            gpu = [self._tracer.elapsed_ms(self._pool[i]) for i in range(len(rows))]
        return [
            PhaseRecord(name, depth, parent, kernel, ms, (end - start) / 1e6)
            for (name, depth, parent, kernel, start, end), ms in zip(rows, gpu, strict=True)
        ]

    def reset(self):
        """Forget recorded ranges and counters; the event pool is reused."""
        if self._stack:
            raise RuntimeError("phase recorder reset with open ranges")
        self._rows.clear()
        self.launches.clear()
        self.dropped = 0

    @staticmethod
    def summary(records: Iterable[PhaseRecord]) -> dict[str, Any]:
        """Per-name inclusive totals; nested same-name ranges count once.

        ``top_level`` sums only depth-0 ranges, the one total that does not
        double count. Per-phase values are inclusive of child phases and are
        never summed across names.
        """
        records = list(records)
        phases: dict[str, dict[str, Any]] = {}
        for record in records:
            if _has_same_name_ancestor(records, record):
                continue
            entry = phases.setdefault(
                record.name, {"calls": 0, "gpu_ms": None, "cpu_submit_ms": 0.0}
            )
            entry["calls"] += 1
            entry["cpu_submit_ms"] += record.cpu_submit_ms
            if record.gpu_ms is not None:
                entry["gpu_ms"] = (entry["gpu_ms"] or 0.0) + record.gpu_ms
        top = [r for r in records if r.depth == 0]
        timed = [r.gpu_ms for r in top if r.gpu_ms is not None]
        return {
            "phases": phases,
            "top_level": {
                "calls": len(top),
                "gpu_ms": sum(timed) if timed else None,
                "cpu_submit_ms": sum(r.cpu_submit_ms for r in top),
            },
        }


def _has_same_name_ancestor(records, record) -> bool:
    ancestor = record.parent
    while ancestor is not None:
        if records[ancestor].name == record.name:
            return True
        ancestor = records[ancestor].parent
    return False


@contextmanager
def phase_timing(*, capacity: int = 512, events: bool = True):
    """Record every :func:`phase` inside with a preallocated event pool.

    Enter it before the timed region (the pool is allocated on entry), score,
    run the existing synchronization, then call ``recorder.resolve()``.
    """
    if _STATE.recorder is not None:
        raise RuntimeError("phase timing is already active")
    recorder = PhaseRecorder(capacity=capacity, events=events)
    _STATE.recorder = recorder
    _refresh_active()
    try:
        yield recorder
    finally:
        _STATE.recorder = None
        _refresh_active()


@dataclass(frozen=True)
class CaptureReport:
    """What ran inside the warmed device capture window."""

    reps: int
    warmup: int
    kernels: dict[str, int]
    wall_s: list[float]
    records: list[PhaseRecord]
    dropped: int


def _capture_tracer(ranges: bool) -> _DeviceTracer:
    tracer = _tracer()
    if isinstance(tracer, _HipTracer):
        emitting = tracer.ranges
        tracer.enable_markers()
        tracer.ranges = emitting
        if tracer.markers is None:
            raise RuntimeError(f"ROCm capture window unavailable: {tracer.marker_reason}")
        if not ranges and not emitting:
            raise ValueError("ROCm capture windows require ROCTx ranges")
    elif not tracer.profiler:
        raise RuntimeError(f"capture_window requires CUDA, not {tracer.name}")
    return tracer


@contextmanager
def _profile_window(tracer: _DeviceTracer, ranges: bool, sync: Callable[[], None]):
    emitting = tracer.ranges
    tracer.ranges = emitting or ranges
    try:
        if tracer.profiler:
            tracer.start_profiler()
        try:
            yield
        finally:
            try:
                sync()
            finally:
                if tracer.profiler:
                    tracer.stop_profiler()
    finally:
        tracer.ranges = emitting


def capture_window(
    score: Callable[[], Any],
    *,
    reps: int,
    kernels: Iterable[str],
    warmup: int = 1,
    synchronize: Callable[[], None] | None = None,
    events: bool = False,
    ranges: bool = True,
    capacity: int = 512,
) -> CaptureReport:
    """Run ``warmup`` then ``reps`` calls of ``score``, profiling only the latter.

    Everything before the call (imports, data, transport, frozen preparation,
    table loads) and the warmup calls (NVRTC compilation, pools) stays outside
    the ``cudaProfilerStart``/``cudaProfilerStop`` window, as does anything the
    caller does afterwards (serialization). The window holds exactly ``reps``
    synchronized calls, each in a ``capture.rep`` range inside one
    ``capture.window`` range; ``ranges`` emits NVTX inside the window even
    when the environment switches are off. Raises ``RuntimeError`` unless
    every named kernel was launched inside the window. On ROCm, the surrounding
    profiler collects the marker trace and filters to this window.
    """
    if reps < 1 or warmup < 0:
        raise ValueError("capture_window needs reps >= 1 and warmup >= 0")
    wanted = tuple(kernels)
    if not wanted:
        raise ValueError("capture_window needs at least one kernel name")
    tracer = _capture_tracer(ranges)
    sync = synchronize or tracer.synchronize
    for _ in range(warmup):
        score()
    sync()
    walls: list[float] = []
    with phase_timing(capacity=capacity, events=events) as recorder:
        with _profile_window(tracer, ranges, sync), phase(CAPTURE_WINDOW_RANGE):
            for _ in range(reps):
                with phase(CAPTURE_REP_RANGE):
                    start = time.perf_counter()
                    score()
                    sync()
                    walls.append(time.perf_counter() - start)
        records = recorder.resolve()
        launched = dict(recorder.launches)
        dropped = recorder.dropped
    reps_seen = sum(1 for r in records if r.name.endswith(CAPTURE_REP_RANGE))
    if len(walls) != reps or (not dropped and reps_seen != reps):
        raise RuntimeError(f"capture window ran {len(walls)} of {reps} repetitions")
    missing = [name for name in wanted if not launched.get(name)]
    if missing:
        raise RuntimeError(
            f"capture window did not launch {', '.join(missing)}; launched: {launched or 'none'}"
        )
    return CaptureReport(reps, warmup, launched, walls, records, dropped)


__all__ = [
    "CAPTURE_REP_RANGE",
    "CAPTURE_WINDOW_RANGE",
    "NSYS_ENV",
    "PHASES_ENV",
    "RANGE_NAME",
    "CaptureReport",
    "PhaseRecord",
    "PhaseRecorder",
    "backend_name",
    "capture_window",
    "enabled",
    "phase",
    "phase_arm",
    "phase_timing",
    "refresh_from_environment",
]
