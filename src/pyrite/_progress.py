"""Shared progress-record persistence for run and checkpoint drivers."""

import json
import math
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_SWEEP_LOG: ContextVar[deque[str] | None] = ContextVar("sweep_log", default=None)


def sweep_message(message: str) -> None:
    """Keep routine sweep messages off a live screen without redirecting stdout."""
    log = _SWEEP_LOG.get()
    if log is None:
        print(message)
    else:
        log.append(message)


@contextmanager
def progress_heartbeat(report, interval):
    """Call a host-only reporter periodically until the enclosing work exits."""
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(interval):
            report()

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


class PhaseProgress:
    """Rate-limit reports from host boundaries of one phase."""

    def __init__(self, phase, emit, *, unit=None, total=None, interval=10.0, clock=time.monotonic):
        self.phase = phase
        self.emit = emit
        self.unit = unit
        self.total = total
        self.interval = interval
        self.clock = clock
        self.started = clock()
        self.last_report = None
        self.first_completion = None
        self.completed = None
        self.lock = threading.Lock()

    def update(self, done=None, *, final=False):
        with self.lock:
            self.completed = done
            self._report(done, final=final)

    def poll(self):
        """Continue showing the phase during an opaque host call."""
        with self.lock:
            self._report(self.completed, final=False, estimate=False)

    def _report(self, done, *, final, estimate=True):
        now = self.clock()
        if done and self.first_completion is None:
            self.first_completion = now, done
        if not final and self.last_report is not None and now - self.last_report < self.interval:
            return
        self.last_report = now
        elapsed = now - self.started
        message = f"{self.phase} · {elapsed:.1f}s elapsed"
        if done is not None:
            count = f"{done:,}"
            if self.total is not None:
                count += f"/{self.total:,}"
            message += f" · {count} {self.unit}"
        if final:
            message += " · complete"
            if done and elapsed > 0:
                message += f" · {done / elapsed:,.1f} {self.unit}/s"
        elif estimate and self.total is not None and done and done < self.total:
            assert self.first_completion is not None
            first_time, first_done = self.first_completion
            if done > first_done and now > first_time:
                eta = (self.total - done) * (now - first_time) / (done - first_done)
                message += f" · ETA {eta:.1f}s"
        self.emit(message)


class _ProgressTimer:
    """Persist additive active-process time and measured work across resumes."""

    def __init__(self, path, *, time_fn=None):
        self._time_fn = time.monotonic if time_fn is None else time_fn
        self._lock = threading.Lock()
        self._started = None
        self._base_seconds = 0.0
        self._base_cases = 0
        self._base_cost = 0.0
        self._sample_seconds = 0.0
        self._sample_cases = 0
        self._sample_cost = 0.0
        self._last_completion = None
        self._last_cases = 0
        self._last_cost = 0.0
        if path is None:
            return
        try:
            previous = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(previous, dict):
            return
        seconds = previous.get("active_compute_seconds")
        cases = previous.get("measured_new_cases")
        cost = previous.get("measured_new_cost")
        if (
            isinstance(seconds, (int, float))
            and not isinstance(seconds, bool)
            and 0 <= seconds < math.inf
        ):
            self._base_seconds = float(seconds)
        if isinstance(cases, int) and not isinstance(cases, bool) and cases >= 0:
            self._base_cases = cases
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and 0 <= cost < math.inf:
            self._base_cost = float(cost)
        for key, attr in (
            ("sample_compute_seconds", "_sample_seconds"),
            ("sample_new_cases", "_sample_cases"),
            ("sample_new_cost", "_sample_cost"),
        ):
            value = previous.get(key)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and 0 <= value < math.inf
            ):
                if key != "sample_new_cases" or isinstance(value, int):
                    setattr(self, attr, value)

    def start(self):
        if self._started is None:
            self._started = self._time_fn()

    def snapshot(self, *, completed_new_cases=0, computed_cost=None, sample=True):
        """Report every case, updating the rate only at a completion boundary."""
        with self._lock:
            now = self._time_fn() if self._started is not None else None
            elapsed = 0.0
            if self._started is not None and now is not None:
                elapsed = max(0.0, now - self._started)
            cases = max(0, int(completed_new_cases))
            cost = max(0.0, float(computed_cost or 0.0))
            # The first completion anchors the rate after startup/JIT/cache loading.
            # Repeated heartbeat snapshots never charge unfinished work to this rate.
            if sample and now is not None and cases > self._last_cases:
                if self._last_completion is not None:
                    self._sample_seconds += max(0.0, now - self._last_completion)
                    self._sample_cases += cases - self._last_cases
                    self._sample_cost += max(0.0, cost - self._last_cost)
                self._last_completion = now
                self._last_cases = cases
                self._last_cost = cost
            fields = {
                "active_compute_seconds": self._base_seconds + elapsed,
                "measured_new_cases": self._base_cases + cases,
                "sample_compute_seconds": self._sample_seconds,
                "sample_new_cases": self._sample_cases,
            }
            if computed_cost is not None or self._base_cost > 0:
                fields["measured_new_cost"] = self._base_cost + cost
                fields["sample_new_cost"] = self._sample_cost
            return fields


def _electron_progress_fields(activity):
    """Copy complete electron progress and optional adaptive decision telemetry."""
    keys = ("transport_electrons_done", "transport_electrons_total")
    fields = (
        {key: activity[key] for key in keys}
        if all(activity.get(key) is not None for key in keys)
        else {}
    )
    if fields and activity.get("transport_pass") is not None:
        fields["transport_pass"] = activity["transport_pass"]
        fields["transport_pass_index"] = activity.get("transport_pass_index")
    if fields and activity.get("transport_eta_seconds") is not None:
        fields["transport_eta_seconds"] = activity["transport_eta_seconds"]
    if activity.get("adaptive_progress"):
        fields["adaptive_progress"] = activity["adaptive_progress"]
    return fields


def _write_progress_record(
    path,
    *,
    material,
    total_cases,
    cached_cases,
    completed_new_cases,
    state,
    phase=None,
    current=None,
    activity=None,
    activity_stage=None,
    activity_started_at=None,
    last_completed=None,
    done_cost=None,
    total_cost=None,
    active_compute_seconds=None,
    measured_new_cases=None,
    measured_new_cost=None,
    sample_compute_seconds=None,
    sample_new_cases=None,
    sample_new_cost=None,
    transport_electrons_done=None,
    transport_electrons_total=None,
    transport_eta_seconds=None,
    transport_pass=None,
    transport_pass_index=None,
    adaptive_progress=None,
    checkpoint_stems=None,
):
    """Atomically replace one scan's compact JSON progress record.

    ``current`` (optional) is the frontier crystal case's parameters (energy,
    both tilts, thickness) so a live viewer can show what's under test; it is
    omitted from the record when None (start/done/failed/paused snapshots).
    ``phase`` identifies parallel/serial orchestration phases sharing one
    material name; legacy callers omit it.
    ``done_cost``/``total_cost`` (optional) are relative compute-weight sums
    (``sweep.case_cost``) enabling a compute-aware progress bar; omitted when
    either is None -- callers that don't cost-weight (rebrem, reline, blaze)
    keep writing the same record shape as before.
    ``transport_electrons_done``/``transport_electrons_total`` (optional) are
    the active case's within-case electron-batch progress for its current
    transport pass; omitted unless both are given. ``transport_pass`` and
    ``transport_pass_index`` name that pass and its ordinal within the case.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "material": material,
        "total_cases": total_cases,
        "cached_cases": cached_cases,
        "completed_new_cases": completed_new_cases,
        "state": state,
    }
    if phase is not None:
        record["phase"] = phase
    if current:
        record["current"] = current
    for key, value in (
        ("activity", activity),
        ("activity_stage", activity_stage),
        ("activity_started_at", activity_started_at),
    ):
        if value is not None:
            record[key] = value
    if last_completed:
        record["last_completed"] = last_completed
    if done_cost is not None and total_cost is not None:
        record["done_cost"] = done_cost
        record["total_cost"] = total_cost
    if active_compute_seconds is not None:
        record["active_compute_seconds"] = active_compute_seconds
    if measured_new_cases is not None:
        record["measured_new_cases"] = measured_new_cases
    if measured_new_cost is not None:
        record["measured_new_cost"] = measured_new_cost
    for key, value in (
        ("sample_compute_seconds", sample_compute_seconds),
        ("sample_new_cases", sample_new_cases),
        ("sample_new_cost", sample_new_cost),
    ):
        if value is not None:
            record[key] = value
    if transport_electrons_done is not None and transport_electrons_total is not None:
        record["transport_electrons_done"] = transport_electrons_done
        record["transport_electrons_total"] = transport_electrons_total
        if transport_eta_seconds is not None:
            record["transport_eta_seconds"] = transport_eta_seconds
        if transport_pass is not None and transport_pass_index is not None:
            record["transport_pass"] = transport_pass
            record["transport_pass_index"] = transport_pass_index
    if adaptive_progress:
        record["adaptive_progress"] = adaptive_progress
    if checkpoint_stems is not None:
        record["checkpoint_stems"] = checkpoint_stems
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
    os.replace(tmp, path)
