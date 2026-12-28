"""Progress, dashboard, and performance-context bookkeeping for one material sweep.

:func:`pyrite.runs.scan._run_material` owns the sweep; this module owns the
state its ``run_sweep`` callbacks update and the records derived from it: the
``--progress-file`` JSON, the in-process dashboard job record, and the
performance-logger context.
"""

import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .._progress import (
    _electron_progress_fields,
    _ProgressTimer,
    _write_progress_record,
    progress_heartbeat,
)
from .._util.env import env_value
from ..console.outputs import output_dir

_LAST_TIMING_KEYS = frozenset({"transport_seconds", "spectrum_seconds", "driver_wait_seconds"})
_NON_COMPUTING_PHASES = frozenset({"loading", "saving", "handoff"})


def _dask_stage(info):
    """Fit coordinator events into the existing human-readable activity field."""
    if info["phase"] == "dask_retry":
        count = len(info["pending_work_units"])
        units = "work unit" if count == 1 else "work units"
        return f"Dask · attempt {info['attempt']} · retrying {count} {units}"
    if "total_work_units" in info:
        total = info["total_work_units"]
        units = "work unit" if total == 1 else "work units"
        return f"Dask · {info['completed_work_units']}/{total} {units} · attempt {info['attempt']}"
    count = info.get("completed_shard_tasks", 0)
    stage = info.get("last_shard_stage")
    if not stage:
        return "Dask · preparing history shards"
    tasks = "task" if count == 1 else "tasks"
    return f"Dask shards · {count} {tasks} complete · last {stage}"


def _resumed_progress(progress_file, material, total_cases):
    """Case counters, resumed from a compatible previous progress record."""
    latest = {"total_cases": total_cases, "cached_cases": 0, "completed_new_cases": 0}
    if progress_file is None or not Path(progress_file).is_file():
        return latest
    try:
        previous = json.loads(Path(progress_file).read_text(encoding="utf-8"))
        if (
            previous.get("material") == material
            and previous.get("total_cases") == total_cases
            and all(
                isinstance(previous.get(key), int)
                for key in ("cached_cases", "completed_new_cases")
            )
            and 0 <= previous["cached_cases"] + previous["completed_new_cases"] <= total_cases
        ):
            latest.update(
                cached_cases=previous["cached_cases"],
                completed_new_cases=previous["completed_new_cases"],
            )
    except (OSError, ValueError, TypeError):
        pass
    return latest


def _case_summary(case):
    from .._backend import BackendResourceError
    from ..montecarlo import runner as montecarlo_runner

    # The runtime plan is informational here. A grid the device budget
    # cannot admit is the scheduler's to handle (CPU fallback or refusal);
    # progress reporting must not raise it first.
    try:
        plan = montecarlo_runner.case_runtime_plan(case)
    except BackendResourceError as error:
        plan = {"runtime_plan_error": str(error)}
    return {
        "configuration": str(case["name"]),
        "energy_keV": round(float(case["E0_keV"]), 3),
        "tilt_deg": round(float(case["tilt_deg"]), 2),
        "azimuth_deg": round(float(case["tilt_azim_deg"]), 2),
        "thickness_um": round(float(case["thickness_ang"]) / 1e4, 4),
        **plan,
    }


class MaterialProgress:
    """Thread-safe sweep state shared by ``run_sweep`` callbacks and reporters.

    Cost weighting uses sweep.case_cost and run_sweep's cached/done split to
    track relative matmul work; scan_app.py uses the same meter locally.
    """

    def __init__(self, args, material, total_cases):
        self.args = args
        self.material = material
        self.progress_file = getattr(args, "progress_file", None)
        self.progress_phase = getattr(args, "progress_phase", None)
        self.has_dashboard = hasattr(args, "_job_records")
        self.show_summary = not getattr(args, "no_progress", False)
        self._summary_started = time.monotonic() if self.show_summary else None
        self.log_progress = self.show_summary and not self.has_dashboard and not sys.stderr.isatty()
        self.show_bars = self.show_summary and not self.log_progress
        self.latest_progress = _resumed_progress(self.progress_file, material, total_cases)
        self.checkpoint_stems = None
        self.latest_case: dict[str, Any] = {}
        self.last_completed_case: dict[str, Any] = {}
        self.latest_cost: dict[str, Any] = {}
        self.initial_done_cost = None
        timed = self.progress_file is not None or self.has_dashboard
        self.timer = _ProgressTimer(self.progress_file) if timed else None
        self._dask_active = False
        self.runtime_info: dict[str, Any] = {}
        self.timing_info: dict[str, Any] = {
            "checkpoint_count": 0,
            "checkpoint_seconds_total": 0.0,
            "gpu_oom_retry_count_total": 0,
            "gpu_feed_wait_fraction": None,
        }
        self.activity_info: dict[str, Any] = {
            "phase": "setup",
            "active_case": None,
            "in_flight_case_count": 0,
        }
        self._activity_key = None
        self._activity_case = None
        self._stage_pending = False
        self._activity_published = False
        self.performance_state = {"state": "running"}
        self.lock = threading.Lock()

    @contextmanager
    def log_activity(self, interval=10.0):
        """Sample the last host-side state while an opaque operation runs."""
        if not self.log_progress:
            yield
            return
        from ..console.dashboard.render import _format_activity

        def report():
            with self.lock:
                if self._stage_pending:
                    self._publish_progress()
                activity = dict(self.activity_info)
                activity["activity"] = activity.pop("phase")
            detail = _format_activity(activity)
            if detail:
                print(f"{self.material} · {detail}", file=sys.stderr, flush=True)

        with progress_heartbeat(report, interval):
            yield

    def _computed_cost(self, cost):
        if self.initial_done_cost is None or "done_cost" not in cost:
            return None
        return max(0.0, cost["done_cost"] - self.initial_done_cost)

    def _timer_snapshot(self, completed_new_cases, cost, *, delivered=False):
        assert self.timer is not None
        return self.timer.snapshot(
            completed_new_cases=completed_new_cases,
            computed_cost=self._computed_cost(cost),
            sample=delivered or not self._dask_active,
        )

    def set_checkpoint_stem(self, stem, checkpoint_dir):
        """Report exact scan identities, accumulating detector stems in a job's file."""
        if self.progress_file is None:
            return
        self.checkpoint_stems = []
        # Profiling uses private checkpoint roots that normal remote pull must not read.
        if Path(checkpoint_dir).resolve() != output_dir("checkpoints").resolve():
            return
        try:
            previous = json.loads(Path(self.progress_file).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        if isinstance(previous, dict) and previous.get("material") == self.material:
            stems = previous.get("checkpoint_stems")
            if isinstance(stems, list):
                self.checkpoint_stems.extend(item for item in stems if isinstance(item, str))
        self.checkpoint_stems = sorted({*self.checkpoint_stems, stem})

    def sweep_callbacks(self, *, logged, case_cost_fn):
        """``run_sweep`` callback keywords; reporters off when nothing observes them."""
        observed = self.progress_file is not None or logged or self.show_summary
        if not observed:
            return {
                "on_progress": None,
                "on_case": None,
                "on_runtime": None,
                "_on_sweep_dispatch": None,
                "on_timing": None,
                "on_activity": None,
                "case_cost_fn": None,
                "on_cost": None,
            }
        cost_observed = self.progress_file is not None or logged or self.has_dashboard
        return {
            "on_progress": self.record_progress,
            "on_case": self.note_case if cost_observed else None,
            "on_runtime": self.record_runtime if logged else None,
            "_on_sweep_dispatch": self.record_sweep_dispatch if logged else None,
            "on_timing": self.record_timing if logged or self.show_summary else None,
            "on_activity": self.record_activity,
            "case_cost_fn": case_cost_fn if cost_observed else None,
            "on_cost": self.record_cost if cost_observed else None,
        }

    def note_case(self, case):
        # Completion callbacks are not active-case signals. Keep this separately
        # so the dashboard never presents a finished frontier as NOW TESTING.
        with self.lock:
            self.last_completed_case.clear()
            self.last_completed_case.update(_case_summary(case))

    def record_cost(self, done_cost, total_cost):
        with self.lock:
            if self.initial_done_cost is None:
                self.initial_done_cost = done_cost
            self.latest_cost.update(done_cost=done_cost, total_cost=total_cost)

    def record_progress(self, completed_new_cases, total_cases, cached_cases):
        with self.lock:
            self.latest_progress.update(
                total_cases=total_cases,
                cached_cases=cached_cases,
                completed_new_cases=completed_new_cases,
            )
            if self.log_progress:
                # Sample actual completions for ETA even when their progress
                # records share a single write at the next heartbeat.
                if self.timer is not None:
                    self._timer_snapshot(completed_new_cases, self.latest_cost)
                self._stage_pending = True
            else:
                self._publish_progress()

    def _publish_progress(self):
        """Publish a consistent snapshot with the caller holding ``self.lock``."""
        self._stage_pending = False
        progress_snapshot = dict(self.latest_progress)
        cost_snapshot = dict(self.latest_cost)
        case_snapshot = dict(self.latest_case) or None
        phase = self.activity_info.get("phase")
        activity_snapshot = {
            # A cache hit may report counts before any driver activity. The
            # private "setup" sentinel is not part of the progress format.
            "activity": None if phase == "setup" else phase,
            "activity_stage": self.activity_info.get("activity_stage"),
            "activity_started_at": self.activity_info.get("activity_started_at"),
        }
        electron_snapshot = _electron_progress_fields(self.activity_info) if case_snapshot else {}
        if hasattr(self.args, "_job_records"):
            self._update_job_record(
                progress_snapshot,
                cost_snapshot,
                case_snapshot,
                electron_snapshot,
                activity_snapshot,
            )
        if self.progress_file is not None:
            _write_progress_record(
                self.progress_file,
                material=self.material,
                phase=self.progress_phase,
                checkpoint_stems=self.checkpoint_stems,
                state="running",
                current=case_snapshot,
                **activity_snapshot,
                last_completed=dict(self.last_completed_case) or None,
                **progress_snapshot,
                **cost_snapshot,
                **electron_snapshot,
                **self._timer_snapshot(progress_snapshot["completed_new_cases"], cost_snapshot),
            )

    def _update_job_record(
        self, progress_snapshot, cost_snapshot, case_snapshot, electron_snapshot, activity_snapshot
    ):
        rec = {
            "material": self.material,
            "state": "running",
            "total_cases": progress_snapshot["total_cases"],
            "cached_cases": progress_snapshot["cached_cases"],
            "completed_new_cases": progress_snapshot["completed_new_cases"],
        }
        if case_snapshot:
            rec["current"] = case_snapshot
        rec.update({key: value for key, value in activity_snapshot.items() if value is not None})
        if self.last_completed_case:
            rec["last_completed"] = dict(self.last_completed_case)
        if "done_cost" in cost_snapshot and "total_cost" in cost_snapshot:
            rec["done_cost"] = cost_snapshot["done_cost"]
            rec["total_cost"] = cost_snapshot["total_cost"]
        rec.update(electron_snapshot)
        if self.timer:
            rec.update(
                self._timer_snapshot(progress_snapshot["completed_new_cases"], cost_snapshot)
            )
            rec["_sampled_at"] = time.monotonic()
        self.args._job_records[self.material] = rec

    def record_runtime(self, info):
        with self.lock:
            self.runtime_info.clear()
            self.runtime_info.update(info)

    def record_sweep_dispatch(self, info):
        with self.lock:
            self.runtime_info["sweep_dispatch"] = {
                **info["sweep_dispatch"],
                "launch_path": env_value("PYRITE_SWEEP_LAUNCH_PATH", "local"),
            }

    def record_timing(self, info):
        with self.lock:
            timing = self.timing_info
            checkpoint_seconds = info.get("checkpoint_seconds")
            if checkpoint_seconds is not None:
                timing["checkpoint_count"] += 1
                timing["checkpoint_seconds"] = checkpoint_seconds
                timing["checkpoint_seconds_total"] += checkpoint_seconds
            timing["gpu_oom_retry_count_total"] += info.get("gpu_oom_retry_count", 0)
            rows = info.get("spectrum_segment_rows")
            if rows is not None:
                timing["spectrum_segment_rows_total"] = (
                    timing.get("spectrum_segment_rows_total", 0) + rows
                )
                timing["spectrum_counted_cases"] = timing.get("spectrum_counted_cases", 0) + 1
            for key in ("host_rss_peak_mib", "allocator_peak_mib"):
                value = info.get(key)
                if value is not None:
                    peak_key = f"sampled_{key}"
                    timing[peak_key] = max(value, timing.get(peak_key, 0))
            for key in (
                "transport_histories",
                "spectrum_setup_seconds",
                "reduction_seconds",
                "streamed_seconds",
                "streamed_segment_rows",
                "slurm_worker_seconds",
            ):
                if (value := info.get(key)) is not None:
                    total_key = f"{key}_total"
                    timing[total_key] = timing.get(total_key, 0) + value
                    count_key = f"{key}_count"
                    timing[count_key] = timing.get(count_key, 0) + 1
            if spill_bytes := info.get("grid_spill_peak_bytes"):
                timing["grid_spill_cases"] = timing.get("grid_spill_cases", 0) + 1
                timing["largest_grid_spill_bytes"] = max(
                    timing.get("largest_grid_spill_bytes", 0), spill_bytes
                )
            if info.get("backend_fallback_reason") is not None:
                timing["backend_fallback_count"] = timing.get("backend_fallback_count", 0) + 1
            for key, value in info.items():
                if key == "gpu_oom_retry_count":
                    continue
                timing[f"last_{key}" if key in _LAST_TIMING_KEYS else key] = value
            wait = timing.get("driver_wait_seconds_total")
            if wait is not None:
                denominator = wait + timing.get("spectrum_seconds_total", 0.0)
                timing["gpu_feed_wait_fraction"] = wait / denominator if denominator > 0 else None

    def record_activity(self, info):
        info = dict(info)
        active = info.pop("case", None)
        raw_phase = info.get("phase")
        dask_event = raw_phase in {"dask_progress", "dask_retry"}
        if dask_event:
            info["activity_stage"] = _dask_stage(info)
            info["activity_step"] = info.get("attempt")
        if raw_phase == "idle":
            raw_phase = "handoff"
        phase = raw_phase if raw_phase in _NON_COMPUTING_PHASES | {"spectrum"} else "computing"
        with self.lock:
            # One future can deliver multiple cases. Time the interval between
            # deliveries, excluding the gaps between receipts from one result.
            if dask_event or (self._dask_active and raw_phase == "handoff"):
                self._dask_active = dask_event
                if self.timer is not None:
                    self._timer_snapshot(
                        self.latest_progress["completed_new_cases"],
                        self.latest_cost,
                        delivered=True,
                    )
            previous = self.activity_info
            stage = info.get("activity_stage")
            activity_key = (
                raw_phase,
                info.get("case_index"),
                info.pop("activity_step", stage),
            )
            started = (
                previous.get("activity_started_at")
                if self._activity_key == activity_key and phase != "saving"
                else time.time()
            )
            if not (
                self.has_dashboard
                or self.progress_file
                or getattr(self.args, "performance_profile", None)
            ):
                active = None
            active_case = (
                previous.get("active_case")
                if active is not None and self._activity_case is active
                else _case_summary(active)
                if active is not None
                else None
            )
            self.activity_info.clear()
            self.activity_info.update(info, phase=phase, active_case=active_case)
            self.activity_info["activity_started_at"] = started
            self._activity_key = activity_key
            self._activity_case = active
            self.latest_case.clear()
            if active_case is not None and phase in {"computing", "spectrum"}:
                self.latest_case.update(active_case)
            # Plain logs sample activity at the heartbeat cadence. Publish an
            # initial phase immediately, then coalesce later host events with
            # the next heartbeat or terminal write.
            if self.log_progress and self._activity_published:
                self._stage_pending = True
            else:
                self._activity_published = True
                self._publish_progress()

    def timing_summary(self):
        """Lines reporting measured host phases after checkpoint publication."""
        timing = self.timing_info
        rows = _phase_summary_rows(timing)
        if not rows:
            return []
        lines = [f"{self.material} phase summary (summed host elapsed times, phases can overlap)"]
        if self._summary_started is not None:
            elapsed = time.monotonic() - self._summary_started
            lines.append(f"  material run wall time {elapsed:.2f}s")
        lines.extend(f"  {row}" for row in rows)
        if retries := timing["gpu_oom_retry_count_total"]:
            lines.append(f"  GPU allocation retries {retries}")
        if fallbacks := timing.get("backend_fallback_count"):
            lines.append(f"  backend fallbacks {fallbacks}")
        if spills := timing.get("grid_spill_cases"):
            peak_mib = timing["largest_grid_spill_bytes"] / (1 << 20)
            lines.append(f"  grid spill in {spills:,} cases · largest peak {peak_mib:,.1f} MiB")
        for key, label in (
            ("sampled_host_rss_peak_mib", "largest sampled process peak RSS"),
            ("sampled_allocator_peak_mib", "sampled peak GPU allocator-pool reservation"),
        ):
            if key in timing:
                lines.append(f"  {label} {timing[key]:,.1f} MiB")
        if (wait := timing.get("gpu_feed_wait_fraction")) is not None:
            lines.append(f"  scoring-driver transport wait {wait:.1%}")
        return lines

    def performance_context(self):
        with self.lock:
            return {
                **self.runtime_info,
                **self.latest_progress,
                **self.latest_cost,
                **self.timing_info,
                **self.activity_info,
                "current": dict(self.latest_case) or None,
                **self.performance_state,
            }

    def set_state(self, state):
        with self.lock:
            self.performance_state["state"] = state

    def write_started(self):
        if self.progress_file is None:
            return
        assert self.timer is not None
        _write_progress_record(
            self.progress_file,
            material=self.material,
            phase=self.progress_phase,
            checkpoint_stems=self.checkpoint_stems,
            state="running",
            **self.latest_progress,
            **self.timer.snapshot(),
        )

    def write_failed(self):
        if self.progress_file is None:
            return
        _write_progress_record(
            self.progress_file,
            material=self.material,
            phase=self.progress_phase,
            checkpoint_stems=self.checkpoint_stems,
            state="failed",
            **self.latest_progress,
            **self.latest_cost,
            **self._timer_snapshot(self.latest_progress["completed_new_cases"], self.latest_cost),
        )

    def finish(self, state):
        """Publish the terminal ``done``/``paused`` state to dashboard and file."""
        if self.show_summary:
            # The live dashboard clears the screen, so it prints these when it exits.
            deferred = getattr(self.args, "_phase_summaries", None)
            if deferred is None:
                for line in self.timing_summary():
                    print(line, file=sys.stderr)
            else:
                deferred.extend(self.timing_summary())
        if hasattr(self.args, "_job_records") and self.material in self.args._job_records:
            self.args._job_records[self.material]["state"] = state
        if self.progress_file is None:
            return
        _write_progress_record(
            self.progress_file,
            material=self.material,
            phase=self.progress_phase,
            checkpoint_stems=self.checkpoint_stems,
            state=state,
            activity="handoff",
            last_completed=dict(self.last_completed_case) or None,
            **self.latest_progress,
            **self.latest_cost,
            **self._timer_snapshot(self.latest_progress["completed_new_cases"], self.latest_cost),
        )


def _phase_summary_rows(timing):
    rows = []
    transport = timing.get("transport_case_count", 0)
    spectrum = timing.get("spectrum_case_count", 0)
    has_rows = spectrum and spectrum == timing.get("spectrum_counted_cases")
    has_histories = transport and transport == timing.get("transport_histories_count")
    streamed = timing.get("streamed_seconds_count", 0)
    has_streamed_rows = streamed and streamed == timing.get("streamed_segment_rows_count")
    setup = timing.get("spectrum_setup_seconds_total", 0.0)
    reduction = timing.get("reduction_seconds_total", 0.0)
    split_spectrum = (
        spectrum
        and spectrum == timing.get("spectrum_setup_seconds_count")
        and spectrum == timing.get("reduction_seconds_count")
    )
    scoring = timing.get("spectrum_seconds_total", 0.0)
    if split_spectrum:
        scoring = max(0.0, scoring - setup - reduction)
    for label, elapsed, count, unit in (
        (
            "transport",
            timing.get("transport_seconds_total"),
            timing.get("transport_histories_total") if has_histories else transport,
            "histories" if has_histories else "cases",
        ),
        (
            "scoring" if split_spectrum else "scoring and reduction",
            scoring,
            timing.get("spectrum_segment_rows_total") if has_rows else spectrum,
            "segment rows" if has_rows else "cases",
        ),
        ("scoring setup", setup, timing.get("spectrum_setup_seconds_count"), "cases"),
        ("reduction", reduction, timing.get("reduction_seconds_count"), "cases"),
        (
            "streamed transport and scoring",
            timing.get("streamed_seconds_total"),
            timing.get("streamed_segment_rows_total") if has_streamed_rows else streamed,
            "segment rows" if has_streamed_rows else "cases",
        ),
        (
            "Slurm task wall time",
            timing.get("slurm_worker_seconds_total"),
            timing.get("slurm_worker_seconds_count"),
            "reported attempts",
        ),
        (
            "checkpoint I/O",
            timing["checkpoint_seconds_total"],
            timing["checkpoint_count"],
            "writes",
        ),
    ):
        if elapsed and count:
            rows.append(
                f"{label} {elapsed:.2f}s · {count:,} {unit} · {count / elapsed:,.1f} {unit}/s"
            )
    return rows


def start_performance_logger(args, material, *, identity, stem, cases, sweep, context):
    """Start the ``--performance-profile`` NDJSON logger, or return ``None``."""
    performance_profile = getattr(args, "performance_profile", None)
    if performance_profile is None:
        return None
    from ..campaign.profiles import _jsonable
    from ..perf.performance_profile import PerformanceLogger

    performance_dir = getattr(args, "performance_dir", None)
    performance_root = Path(performance_dir) if performance_dir else output_dir("performance")
    profile_dir = performance_root / performance_profile
    performance_logger = PerformanceLogger(
        profile_dir / f"{material}.ndjson",
        profile=performance_profile,
        material=material,
        static={
            "catalog_profile": identity.get("catalog_profile", "standard"),
            "parameter_sha256": identity["parameter_sha256"],
            "checkpoint_stem": stem,
            "total_case_count": len(cases),
            # Beam parameters now resolve through Sweep.beam, including
            # profile TOML values plus CLI overrides. Log that resolved
            # dataclass instead of reconstructing legacy top-level fields.
            "beam_parameters": _jsonable(sweep.beam),
        },
        context=context,
        latest_path=profile_dir / f"{material}.latest.json",
        interval_seconds=getattr(args, "performance_interval", 5.0),
    )
    performance_logger.start()
    return performance_logger
