"""Formatting and progress rendering for local and remote jobs."""

import json
import math
import re
import shutil
import sys
import textwrap
import time

from ...console import output as _cli_core
from . import state as _state
from .layout import (
    _table_widths,
    cells,
    format_fields,
    format_metrics,
    format_table,
    material_lines,
    pack,
    wrap_cell,
)
from .warning_lines import compact_warning_lines

# ``@`` is permitted so ``<material>@<label>-<digest>`` checkpoint @-stems pass
# the token check: it carries no shell meaning as a bare word (array expansion
# needs ``${...[@]}``), and every stem still reaches remote commands quoted.
SHELL_TOKEN_RE = _state.SHELL_TOKEN_RE

_STATE_COLORS = _cli_core.COLORS
# Glyph carried beside every progress track so state is never color-alone
# (colorblind / NO_COLOR / piped output all still read the state).
_STATE_GLYPHS = {"done": "✓", "failed": "×", "cancelled": "×", "paused": "Ⅱ"}
_TQDM_FRAME_RE = re.compile(
    r"^\s*(?:(?P<label>[^:\r\n]{1,80}):\s*)?"
    r"(?P<percent>\d{1,3})%\|.*?\s(?P<completed>\d+)/(?P<total>\d+)\s+"
    r"\[(?P<timing>[^\]]*)\]"
)
_TQDM_BATCH_RE = re.compile(r"^\s*(?:histories|electrons)(?: \([^)]+\))?:\s*\d{1,3}%\|")

# Keep the historical render-module names while state owns parsing and sanitization.
_FRAME_PREFIX = _state._FRAME_PREFIX
_FRAME_SECTIONS = _state._FRAME_SECTIONS
sanitize_terminal = _state.sanitize_terminal
metadata_fields = _state.metadata_fields
marked_sections = _state.marked_sections
scheduler_fields = _state.scheduler_fields
parse_progress_records = _state.parse_progress_records
_encode_sections = _state._encode_sections
_pending_queue_context = _state._pending_queue_context
_metadata_value = _state._metadata_value
_sanitize_cost_fields = _state._sanitize_cost_fields
_sanitize_timing_fields = _state._sanitize_timing_fields


def style_states(text):
    """Add redundant state color only for an interactive color-capable terminal."""
    if not color_enabled():
        return text
    # A persisted job state of "done with N warning(s) ..." (see
    # remote/state.py::_job_succeeded) means the job continued past a failed
    # step rather than completing cleanly; color it as a warning, not as
    # plain success, before the generic "done" match below would otherwise
    # paint just the leading word green. This substitution's trailing "m"
    # (from the ANSI color escape) sits directly before the literal "done"
    # text, so the later \bDONE\b pattern no longer sees a word boundary
    # there and will not repaint it.
    text = re.sub(
        r"\bdone(?=\s+with\s+\d+\s+warning\(s\))",
        lambda match: paint(match.group(0), "warning"),
        text,
        flags=re.IGNORECASE,
    )
    groups = {
        "active": ("RUNNING", "SUBMITTED"),
        "done": ("DONE", "FINISHED", "COMPLETED"),
        "warning": ("PAUSED", "PENDING", "QUEUED", "STALLED", "CANCELLING", "NOT_QUEUED"),
        "failed": ("FAILED", "CANCELLED"),
    }
    for group, words in groups.items():
        pattern = rf"\b({'|'.join(words)})\b"
        text = re.sub(
            pattern,
            lambda match, role=group: paint(match.group(0), role),
            text,
            flags=re.IGNORECASE,
        )
    return text


def color_enabled():
    return _cli_core.color_enabled(sys.stdout)


def paint(text, group):
    return _cli_core.paint(text, group, stream=sys.stdout)


def _format_material_roster(materials, *, include_count=True):
    """Compact, readable material list for the status header.

    A short roster stays on one line; a long one is summarized by count and
    wrapped so a 34-material sweep does not spill one ragged comma line across
    the terminal.  The per-material breakdown still lives in CASE PROGRESS.
    """
    materials = [material for material in materials if material and material != "-"]
    if not materials:
        return "-"
    joined = ", ".join(materials)
    if len(materials) <= 6 and len(joined) <= 60:
        return joined
    prefix = f"{len(materials)} total\n" if include_count else ""
    return prefix + textwrap.fill(joined, width=60)


def mode_summary(metadata):
    fields = metadata_fields(metadata)
    if fields.get("kind") == "trajectory-score":
        return "trajectory spectrum replay · monolithic"
    if fields.get("kind") == "rebrem":
        parts = ["brem-only recompute"]
        if fields.get("ne_brem") not in (None, "None"):
            parts.append(f"Ne_brem={fields['ne_brem']}")
        bounds = [fields.get("brem_start_eV"), fields.get("brem_stop_eV")]
        if any(value not in (None, "None") for value in bounds):
            parts.append(f"range {bounds[0]}:{bounds[1]} eV")
        if fields.get("brem_step_eV") not in (None, "None"):
            parts.append(f"step {fields['brem_step_eV']} eV")
        if fields.get("redo_all") == "True":
            parts.append("redo-all")
        return " · ".join(parts)
    if fields.get("kind") == "reline":
        parts = ["line-only recompute"]
        if fields.get("cxr_ne") not in (None, "None"):
            parts.append(f"Ne_line={fields['cxr_ne']}")
        bounds = [fields.get("cxr_start_eV"), fields.get("line_stop_eV")]
        if any(value not in (None, "None") for value in bounds):
            parts.append(f"range {bounds[0]}:{bounds[1]} eV")
        if fields.get("line_step_eV") not in (None, "None"):
            parts.append(f"step {fields['line_step_eV']} eV")
        if fields.get("redo_all") == "True":
            parts.append("redo-all")
        return " · ".join(parts)
    if "ne" in fields or fields.get("materials") == "zhai":
        return "Zhai reproduction"
    if "quick" not in fields:
        return "unspecified"
    speed = "quick" if fields.get("quick") == "True" else "standard"
    floor = fields.get("high_energy_min_kev")
    floor_suffix = f" · high-energy floor {floor} keV" if floor not in (None, "None") else ""
    cpu = fields.get("cpu") == "True"
    cpu_only = fields.get("cpu_only") == "True"
    nsys = fields.get("nsys") == "True"
    if cpu_only:
        return f"CPU profile only · monolithic{floor_suffix}"
    if "chunk_minutes" not in fields and "parallel_materials" not in fields:
        mode = speed + floor_suffix
        if nsys:
            mode += " · Nsight"
        if cpu:
            mode += " · CPU profile"
        return mode
    try:
        chunk_minutes = float(fields.get("chunk_minutes", "0"))
    except ValueError:
        chunk_minutes = 0
    if chunk_minutes > 0:
        return f"{speed} · chunked into {chunk_minutes:g} min slices{floor_suffix}"
    parallel = fields.get("parallel_materials")
    suffix = f" · {parallel} materials at once" if parallel not in {None, "None", "1"} else ""
    mode = f"{speed} · monolithic{suffix}{floor_suffix}"
    if nsys:
        mode += " · Nsight"
    if cpu:
        mode += " · CPU profile"
    return mode


def _profile_summary(fields, jobid, *, compact=False):
    """Standalone profile field for scan and component-recompute jobs."""
    profile = fields.get("profile")
    if profile in (None, "None"):
        profile = fields.get("catalog_profile")
    if profile in (None, "None") or (jobid != "local" and profile == jobid):
        return None
    return profile if compact or fields.get("job") == "local" else f"profile={profile}"


def _material_label(material):
    from ...materials import CATALOG

    spec = CATALOG.materials.get(material)
    return spec.label if spec is not None else material


def _progress_group(state):
    if state == "done":
        return "done"
    if state in {"failed", "cancelled"}:
        return "failed"
    if state == "paused":
        return "warning"
    return "active"


def _progress_track(completed, total, *, width=16):
    filled = width if total == 0 else round(width * completed / total)
    filled = min(width, max(0, filled))
    return "█" * filled + "░" * (width - filled)


def _aggregate_progress(records):
    """Sum every material's case counts into one job-wide (completed, total, state).

    The aggregate state follows severity/activity precedence so the overall bar
    reads at a glance: any still-running material dominates (active), else any
    hard failure, else a pause, else all-done.
    """
    if not records:
        return None
    completed = total = 0
    states = set()
    for record in records.values():
        completed += record["cached_cases"] + record["completed_new_cases"]
        total += record["total_cases"]
        states.add(record["state"])
    if "running" in states:
        state = "running"
    elif "failed" in states:
        state = "failed"
    elif "cancelled" in states:
        state = "cancelled"
    elif "paused" in states:
        state = "paused"
    elif states == {"done"}:
        state = "done"
    else:
        state = "running"
    return completed, total, state


def _cost_progress(record):
    """One material's (done, total) in relative compute-cost units.

    Falls back to its case counts when the source doesn't cost-weight
    (rebrem/reline/legacy scan records lack ``done_cost``/``total_cost``), so a
    caller can always ask for ``use_cost=True`` without special-casing kind."""
    total_cost = record.get("total_cost")
    done_cost = record.get("done_cost")
    if isinstance(total_cost, (int, float)) and isinstance(done_cost, (int, float)):
        return float(done_cost), float(total_cost)
    return (
        float(record["cached_cases"] + record["completed_new_cases"]),
        float(record["total_cases"]),
    )


def _has_cost_data(records):
    return any(
        isinstance(record.get("total_cost"), (int, float))
        and isinstance(record.get("done_cost"), (int, float))
        for record in records.values()
    )


def _overall_progress_line(
    records, materials=(), *, use_cost=False, state_override=None, track_width=16, compact=False
):
    """One job-wide progress bar for the status header, shown at every level.

    ``materials`` is the full roster from job metadata. The bar is material-
    weighted over that roster: each material contributes ``done/total`` in
    [0, 1] and materials that have not started yet (no progress record) count as
    0.  This keeps the headline honest -- a sweep with 2 of 34 materials barely
    begun reads a few percent, not ~99% as a records-only case sum would when
    the unstarted materials are absent from both numerator and denominator.

    ``use_cost`` weights each material's fraction by relative compute cost
    (``sweep.case_cost``, see :func:`_cost_progress`) instead of a flat case
    count -- a heavy high-energy case then moves the bar more than a cheap
    low-energy one. Compute lines report percentage only; case lines report
    job-wide completed/total case counts.
    """
    aggregate = _aggregate_progress(records)
    if aggregate is None:
        return None
    completed, recorded_total, state = aggregate
    if state_override is not None:
        state = state_override
    roster = [material for material in materials if material and material != "-"]
    n_materials = len(roster) or len(records)
    frac_sum = 0.0
    for record in records.values():
        if use_cost:
            record_done, record_total = _cost_progress(record)
        else:
            record_total = record["total_cases"]
            record_done = record["cached_cases"] + record["completed_new_cases"]
        frac_sum += 1.0 if record_total == 0 else record_done / record_total
    overall = 0.0 if n_materials == 0 else min(1.0, frac_sum / n_materials)
    percent = round(100 * overall)
    glyph = _STATE_GLYPHS.get(state, "●")
    track = _progress_track(percent, 100, width=track_width)
    accent = paint(f"{glyph} {track}", _progress_group(state))
    if use_cost:
        return f"{accent}  {percent:>3}%"
    missing = max(0, n_materials - len(records))
    typical_total = round(recorded_total / len(records)) if records else 0
    job_total = recorded_total + missing * typical_total
    if compact:
        return f"{accent}  {percent:>3}%  {completed}/{'~' if missing else ''}{job_total}"
    return f"{accent}  {percent:>3}%  {completed}/{job_total} cases"


def _time_work_units(record, *, use_cost):
    """Normalize either case counts or compute costs to matching work units."""
    if use_cost:
        done, total = _cost_progress(record)
        cost_key = "sample_new_cost" if "sample_compute_seconds" in record else "measured_new_cost"
        measured = record.get(cost_key)
        if measured is None and "done_cost" not in record:
            measured = record.get(
                "sample_new_cases" if "sample_compute_seconds" in record else "measured_new_cases"
            )
    else:
        done = float(record["cached_cases"] + record["completed_new_cases"])
        total = float(record["total_cases"])
        measured = record.get(
            "sample_new_cases" if "sample_compute_seconds" in record else "measured_new_cases"
        )
    return done, total, measured


def _time_work_sample(record, *, use_cost):
    """Return remaining fraction, sampled rate, active seconds, and sample totals.

    Only completed positive-duration intervals contribute to the pooled rate;
    cached work and unfinished intervals still count toward progress, not speed.
    """
    done, total, measured = _time_work_units(record, use_cost=use_cost)
    done_fraction = 1.0 if total == 0 else min(1.0, done / total)
    remaining_fraction = 0.0 if record["state"] == "done" else 1.0 - done_fraction
    active = record.get("active_compute_seconds")
    active_seconds = (
        float(active) if isinstance(active, (int, float)) and not isinstance(active, bool) else None
    )
    duration = record.get("sample_compute_seconds", active)
    if (
        isinstance(measured, (int, float))
        and not isinstance(measured, bool)
        and isinstance(duration, (int, float))
        and not isinstance(duration, bool)
        and total > 0
        and measured > 0
        and duration > 0
    ):
        fraction = min(done_fraction, float(measured) / total)
        if fraction > 0:
            return remaining_fraction, fraction / duration, active_seconds, fraction, duration
    return remaining_fraction, None, active_seconds, 0.0, 0.0


def _schedule_remaining_work(work, *, parallel, pooled_rate):
    """Greedily assign started work first, then unstarted work, to free slots."""
    slots = [0.0] * min(parallel, len(work))
    for started in (True, False):
        for fraction, rate, is_started in work:
            if fraction <= 0 or is_started != started:
                continue
            duration = fraction / (rate or pooled_rate)
            slot = min(range(len(slots)), key=slots.__getitem__)
            slots[slot] += duration
    return max(slots)


def _time_work_profile(records, ordered, *, use_cost):
    """Collect sampled work and CPU-active durations for each roster entry."""
    seconds = []
    work = []
    sample_seconds = 0.0
    sample_fraction = 0.0
    failed = False
    for material in ordered:
        record = records.get(material)
        if record is None:
            work.append((1.0, None, False))
            continue
        failed = failed or record["state"] == "failed"
        remaining, rate, active, fraction, duration = _time_work_sample(record, use_cost=use_cost)
        if active is not None:
            seconds.append(active)
        sample_fraction += fraction
        sample_seconds += duration
        work.append((remaining, rate, True))
    return work, seconds, failed, sample_fraction, sample_seconds


def _compute_time_estimate(records, materials=(), *, use_cost=False, parallel_materials=1):
    """Estimate per-material remaining work, then schedule it across job slots.

    Completed-interval samples exclude startup and unfinished work. Legacy
    records retain their cumulative rate. Unknown materials use the pooled
    normalized rate; their grid and setup costs are not yet available.
    """
    roster = [material for material in materials if material and material != "-"]
    ordered = roster or list(records)
    unavailable = {"elapsed": None, "remaining": None, "total": None}
    if not ordered:
        return unavailable
    try:
        parallel = max(1, int(parallel_materials))
    except (TypeError, ValueError):
        parallel = 1
    work, seconds, failed, sample_fraction, sample_seconds = _time_work_profile(
        records, ordered, use_cost=use_cost
    )
    elapsed = max(max(seconds), sum(seconds) / parallel) if seconds else None
    if elapsed is None:
        return unavailable
    if not any(fraction > 0 for fraction, _, _ in work):
        return {"elapsed": elapsed, "remaining": 0.0, "total": elapsed}
    if failed or sample_fraction <= 0 or sample_seconds <= 0:
        return {"elapsed": elapsed, "remaining": None, "total": None}
    pooled_rate = sample_fraction / sample_seconds
    remaining = _schedule_remaining_work(work, parallel=parallel, pooled_rate=pooled_rate)
    if not math.isfinite(remaining) or remaining < 0:
        return {"elapsed": elapsed, "remaining": None, "total": None}
    return {"elapsed": elapsed, "remaining": remaining, "total": elapsed + remaining}


def _format_duration(seconds):
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "—"
    rounded = int(round(seconds))
    hours, remainder = divmod(rounded, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _compute_time_suffix(estimate, *, detail=None):
    """Omit unknown estimates on screen, retaining fixed fields in plain reports."""
    elapsed = f"elapsed {_format_duration(estimate['elapsed'])}"
    if detail is not None and not estimate["remaining"]:
        return elapsed
    remaining = _format_duration(estimate["remaining"])
    times = [elapsed, f"ETA {'~' + remaining if remaining != '—' else remaining}"]
    if detail is None or detail >= 2:
        total = _format_duration(estimate["total"])
        times.append(f"est total {'~' + total if total != '—' else total}")
    return " · ".join(times)


def _format_now_testing(current):
    """Compact 'currently on this crystal case' clause -- energy, both tilts,
    thickness -- from a progress record's optional ``current`` snapshot. Returns
    "" when absent or malformed so a row simply omits it."""
    if not isinstance(current, dict):
        return ""
    try:
        return (
            f"{float(current['energy_keV']):g} keV · "
            f"tilt {float(current['tilt_deg']):g}° · "
            f"azim {float(current['azimuth_deg']):g}° · "
            f"{float(current['thickness_um']):g} µm"
        )
    except (KeyError, TypeError, ValueError):
        return ""


def _format_electron_progress(record):
    """Within-case transport electron progress of the active case, or ""."""
    if record.get("activity") == "spectrum":
        return "spectrum"
    done = record.get("transport_electrons_done")
    total = record.get("transport_electrons_total")
    if not isinstance(done, int) or not isinstance(total, int) or total <= 0:
        return ""
    label = record.get("transport_pass")
    if label == "stopping":
        # The stopping pass counts against max_histories, not a target.
        counts = f"histories {done:,} (max {total:,})"
    else:
        counts = f"histories {done:,}/{total:,} ({round(100 * done / total)}%)"
        eta = record.get("transport_eta_seconds")
        if type(eta) in (float, int) and 0 <= eta < math.inf:
            counts += f" · transport ETA {eta:.0f}s"
        if label in ("grid", "scoring"):
            counts += " · radiation may still be processing"
    if label is None:
        return counts
    return f"pass {record.get('transport_pass_index')} · {label} · {counts}"


def _format_activity(record, *, compact=False):
    """Render additive phase fields shared by the dashboard and plain log."""
    activity = record.get("activity")
    label = {
        "loading": "loading checkpoint",
        "saving": "saving checkpoint",
        "handoff": "handoff",
        "spectrum": "spectrum",
        "computing": "transport / scoring",
    }.get(activity, "")
    if not label:
        return ""
    stage = record.get("activity_stage")
    stage = sanitize_terminal(stage[:64]) if isinstance(stage, str) else ""
    if activity == "computing":
        histories = _format_electron_progress(record)
        label = histories or stage or label
        if not histories:
            stage = ""
    if stage:
        label += f" · {stage}"
    started = record.get("activity_started_at")
    if type(started) in (float, int) and 0 < started < math.inf:
        scope = "in step" if compact else "elapsed"
        label += f" · {max(0, time.time() - started):.0f}s {scope}"
    return label


def _format_case_progress(records, materials=(), *, width=None, local_state=None):
    """Render the latest validated atomic case snapshots."""
    if not records:
        if local_state == "running":
            if width is not None:
                return "  Waiting for local case progress."
            return "  Waiting for local case progress. Press Ctrl+C to interrupt."
        if local_state is not None:
            return "  No case progress recorded."
        if width is not None:
            parts = ("No case progress yet.", "See `pyrite remote job logs`.")
            return "\n".join("  " + line for line in pack(parts, width - 2, separator=" "))
        return "  No case progress reported yet. Use `pyrite remote job logs` for diagnostics."
    rank = {material: i for i, material in enumerate(materials)}
    ordered = sorted(records.values(), key=lambda r: rank.get(r["material"], len(rank)))
    rows = [_case_progress_row(record, width) for record in ordered]
    if width is not None:
        return material_lines(rows, width)
    return format_table(
        ("MATERIAL", "PROGRESS", "CASES", "DONE", "STATE", "ACTIVITY / NOW TESTING"),
        rows,
        indent="  ",
        width=width,
    )


def _case_progress_row(record, width):
    label = _material_label(record["material"])
    if record.get("phase") == "cpu":
        label += " [CPU]"
    completed = record["cached_cases"] + record["completed_new_cases"]
    total = record["total_cases"]
    percent = 100 if total == 0 else round(100 * completed / total)
    state = record["state"]
    glyph = _STATE_GLYPHS.get(state, "●")
    track = _progress_track(completed, total, width=10 if width is not None and width < 100 else 16)
    accent = paint(f"{glyph} {track}", _progress_group(state))
    now = activity = ""
    if state == "running":
        if record.get("activity") in {"computing", "spectrum"}:
            now = _format_now_testing(record.get("current"))
        activity = _format_activity(record, compact=width is not None)
    separator = "\n" if width is not None else " · "
    tail = separator.join(filter(None, (now, activity)))
    if not tail and (record["cached_cases"] or width is None):
        tail = f"{record['cached_cases']} cached · {record['completed_new_cases']} new"
    return label, accent, f"{completed}/{total}", f"{percent:>3}%", state, tail


def _adaptive_value(row, key, fmt=".3g"):
    number = row.get(key)
    return "—" if number is None else format(number, fmt)


_ADAPTIVE_SUMMARY = (
    ("Histories", "n_electrons", ",.0f"),
    ("RSE", "relative_se", ".3%"),
    ("RSE target", "target_rse", ".3%"),
    ("VOV", "variance_of_variance", ".3%"),
    ("ESS", "effective_sample_size", ",.0f"),
    ("Max share", "max_electron_share", ".3%"),
    ("Stability", "stability", ".3g"),
    ("Stability limit", "stability_limit", ".3g"),
)
_ADAPTIVE_POLICY = (
    ("Min histories", "min_electrons", ",.0f"),
    ("Max histories", "max_electrons", ",.0f"),
    ("Next check", "next_point", ",.0f"),
    ("Pilot projection", "projected_electrons", ",.0f"),
    ("Checks", "checks", ",.0f"),
    ("VOV guard", "max_variance_of_variance", ".3%"),
    ("ESS min", "min_effective_histories", ",.0f"),
    ("Share cap", "max_history_share", ".3%"),
)
_ADAPTIVE_DIAGNOSTICS = (
    ("CV", "coefficient_of_variation", ".3g"),
    ("VOV slope", "vov_trend_slope", ".3g"),
    ("Tail slope", "tail_slope", ".3g"),
    ("Shift/SE", "shift_over_se", ".3g"),
    ("FOM", "figure_of_merit", ".3g"),
)
_ADAPTIVE_BATCH = (
    ("Last block", "block_histories"),
    ("Chunk floor", "chunk_floor"),
    ("Budget MiB", "chunk_budget_mib"),
    ("Max rows/history", "rows_per_electron"),
    ("Decision growth", "decision_growth"),
    ("Stability checks", "stability_checks"),
    ("Stability fraction", "stability_fraction"),
)


def _adaptive_metric_table(populations, metrics, width, *, inline):
    metrics = [
        metric
        for metric in metrics
        if any(row.get(metric[1]) is not None for row in populations.values())
    ]
    if not metrics:
        return ""
    headers = ("POP", *(label for label, _, _ in metrics))
    rows = [
        (name.upper(), *(_adaptive_value(row, key, fmt) for _, key, fmt in metrics))
        for name, row in populations.items()
    ]
    return format_metrics(headers, rows, width, inline=inline)


def _adaptive_status(populations, width, *, final):
    labels = {
        "relative_se": "RSE",
        "effective_sample_size": "ESS",
        "max_electron_share": "max share",
    }
    groups = {}
    for name, row in populations.items():
        unmet = [key for key, passed in row.get("passes", {}).items() if not passed]
        if width is not None:
            unmet = [labels.get(key, key.replace("_", " ")) for key in unmet]
        failed = ", ".join(unmet)
        if final:
            status = row.get("stop_reason") or ("unmet: " + failed if failed else "stopped")
        else:
            status = row.get("stop_reason") or ("waiting: " + failed if failed else "checking")
        groups.setdefault(status, []).append(name.upper())
    rows = [(", ".join(names), status) for status, names in groups.items()]
    return format_fields(rows, indent="  ", width=width)


def _adaptive_batch(data, width):
    rows = [(label, f"{data[key]:.5g}") for label, key in _ADAPTIVE_BATCH if key in data]
    if not rows:
        return ""
    if width is not None and len(rows) <= 3:
        return "\n".join("  " + line for line in pack([f"{k} {v}" for k, v in rows], width - 2))
    headers, values = zip(*rows, strict=True)
    natural = _table_widths(headers, [values], None)
    if width is None or (natural is not None and sum(natural) + 2 * len(headers) <= width):
        return format_table(headers, [values], indent="  ", width=width)
    return format_fields(rows, indent="  ", width=width)


def _format_adaptive_progress(records, detail, *, width=None, inline=False):
    """Latest folded estimates; never label unmeasured histories as samples."""
    sections = []
    for record in records.values():
        data = record.get("adaptive_progress")
        if (
            not data
            or record["state"] != "running"
            or record.get("activity") not in {"computing", "spectrum"}
        ):
            continue
        label = _material_label(record["material"])
        if record.get("phase") == "cpu":
            label += " [CPU]"
        populations = data["populations"]
        # Past the stopping pass the decision is fixed; later passes rerun it.
        final = record.get("transport_pass") in {"grid", "scoring", "cascade"}
        heading = (
            "stopped (later passes rerun the realized population)"
            if final
            else "latest stopping check"
        )
        if final and width is not None and width < 72:
            heading = "stopped · replaying histories"
        lines = [
            f"  {label} · {heading}",
            _adaptive_metric_table(populations, _ADAPTIVE_SUMMARY, width, inline=inline),
            _adaptive_status(populations, width, final=final),
        ]
        if detail >= 2:
            metrics = _ADAPTIVE_POLICY
            if final:
                metrics = [m for m in metrics if m[1] != "next_point"]
            if policy := _adaptive_metric_table(populations, metrics, width, inline=inline):
                lines.extend(["  Stopping policy" if final else "  Policy / next decision", policy])
            if diagnostics := _adaptive_metric_table(
                populations, _ADAPTIVE_DIAGNOSTICS, width, inline=inline
            ):
                lines.extend(["  Diagnostics", diagnostics])
            if batch := _adaptive_batch(data, width):
                lines.extend(["  Batch plan", batch])
        sections.append("\n".join(filter(None, lines)))
    return "\n\n".join(sections)


def _format_case_numerics(records, *, width=None):
    rows = []
    for record in records.values():
        current = record.get("current")
        if record["state"] != "running" or not isinstance(current, dict):
            continue
        fields = []
        for key in ("spec_chunk", "brem_chunk", "line_grid_bins", "brem_grid_bins"):
            value = current.get(key)
            fields.append(f"{value:,}" if type(value) is int and 0 <= value < 10**18 else "—")
        if any(value != "—" for value in fields):
            label = _material_label(record["material"])
            if record.get("phase") == "cpu":
                label += " [CPU]"
            rows.append((label, *fields))
    if not rows:
        return ""
    headers = ("MATERIAL", "CXR chunk", "Brem chunk", "Line bins", "Brem bins")
    columns = [col for col in zip(headers, *rows, strict=True) if any(v != "—" for v in col[1:])]
    if width is not None and len(rows) == 1:
        values = " · ".join(f"{name} {value}" for name, value in columns[1:])
        return format_fields([(rows[0][0], values)], width=width)
    header, *values = zip(*columns, strict=True)
    return format_table(header, values, indent="  ", width=width)


def _format_compute_usage(payload, *, width=None):
    """Render optional host/GPU utilization sampled by the remote status probe."""
    fields = scheduler_fields(payload)
    specs = [
        ("CPU", "cpu_percent", None, "active"),
        ("Host memory", "memory_percent", ("memory_used_bytes", "memory_total_bytes"), "warning"),
        ("GPU", "gpu_percent", None, "done"),
        ("GPU VRAM", "vram_percent", ("vram_used_mib", "vram_total_mib"), "inactive"),
    ]
    lines = []
    for label, percent_key, absolute_keys, color in specs:
        try:
            percent = float(fields[percent_key])
        except (KeyError, ValueError):
            continue
        if not math.isfinite(percent):
            continue
        percent = min(100.0, max(0.0, percent))
        suffix = ""
        if absolute_keys is not None:
            try:
                used = float(fields[absolute_keys[0]])
                total = float(fields[absolute_keys[1]])
            except (KeyError, ValueError):
                pass
            else:
                if percent_key == "memory_percent":
                    used /= 1024**3
                    total /= 1024**3
                    suffix = f"  {used:.1f}/{total:.1f} GiB"
                else:
                    suffix = f"  {used:.0f}/{total:.0f} MiB"
        size = 16 if width is None else min(16, width - 39)
        track = (
            paint(_progress_track(round(percent), 100, width=size), color) + "  "
            if size >= 5
            else ""
        )
        line = f"  {label:<11} {track}{percent:>5.1f}%"
        if width is not None and cells(line + suffix) > width:
            suffix = "\n    " + suffix.strip()
        lines.append(line + suffix)
    return "\n".join(lines) if lines or width is not None else "  Resource metrics unavailable."


def _format_performance_profiles(payload, *, width=None):
    """Render latest persisted resource sample beside case-progress ticks."""
    records = []
    for line in payload.splitlines():
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(record, dict) or record.get("schema") != "cxr.performance.v1":
            continue
        material = record.get("material")
        profile = record.get("profile")
        if (
            not isinstance(material, str)
            or SHELL_TOKEN_RE.fullmatch(material) is None
            or not isinstance(profile, str)
            or SHELL_TOKEN_RE.fullmatch(profile) is None
        ):
            continue
        records.append(record)
    if not records:
        return None

    def percent(record, key):
        value = record.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            return "-"
        return f"{value:.0f}%"

    def gib(record, key):
        value = record.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
            return "-"
        return f"{value / 1024**3:.1f} GiB"

    rows = []
    for record in sorted(records, key=lambda item: str(item["material"])):
        workers = sanitize_terminal(record.get("effective_workers", "-"))
        chunks = sanitize_terminal(
            f"{record.get('spec_chunk', '-')}/{record.get('brem_chunk', '-')}"
        )
        rows.append(
            (
                _material_label(record["material"]),
                percent(record, "cpu_percent"),
                percent(record, "memory_percent"),
                gib(record, "process_rss_bytes"),
                percent(record, "gpu_percent"),
                percent(record, "vram_percent"),
                workers,
                chunks,
                record["profile"],
            )
        )
    return format_table(
        ("MATERIAL", "CPU", "RAM", "RSS", "GPU", "VRAM", "WORKERS", "CHUNKS", "PROFILE"),
        rows,
        indent="  ",
        width=width,
    )


def _active_work_label(state):
    match = re.match(r"(?:running|warning at)\s+(.+)", state, flags=re.IGNORECASE)
    if match is None:
        return "last case batch"
    label = re.split(
        r"\s+\[\d+/\d+\]|\s+(?:since\s+)?\d{4}-\d{2}-\d{2}", match.group(1), maxsplit=1
    )[0]
    return _material_label(label.strip())


def _outer_log_lines(log):
    """Skip nested bars, keeping diagnostics after tqdm's cursor-up escape."""
    for line in log.replace("\x1b[A", "\n").splitlines():
        if not _TQDM_BATCH_RE.match(line):
            yield line


def _legacy_progress(log, state, *, width=None):
    frame = None
    for line in _outer_log_lines(log):
        if match := _TQDM_FRAME_RE.match(line):
            frame = match.groupdict()
    if frame is None:
        return None
    completed = int(frame["completed"])
    total = int(frame["total"])
    label = (frame["label"] or "").strip()
    if label.lower() in {"", "case", "cases"}:
        label = _active_work_label(state)
    else:
        if label.lower().endswith(" cases"):
            label = label[: -len(" cases")]
        label = _material_label(sanitize_terminal(label))
    if completed >= total:
        progress_state = "done"
    elif state.lower().startswith(("failed", "cancelled")):
        progress_state = "failed"
    elif state.lower().startswith("done"):
        progress_state = "paused"
    else:
        progress_state = "running"
    percent = 100 if total == 0 else round(100 * completed / total)
    glyph = _STATE_GLYPHS.get(progress_state, "●")
    accent = paint(
        f"{glyph} {_progress_track(completed, total)}",
        _progress_group(progress_state),
    )
    timing = sanitize_terminal(frame["timing"])
    if width is not None:
        row = label, accent, f"{completed}/{total}", f"{percent:>3}%", progress_state, timing
        return material_lines([row], width)
    return (
        "  MATERIAL / WORK      PROGRESS          CASES  DONE  TIMING\n"
        f"  {label:<20} {accent}  {completed}/{total}  {percent:>3}%  {timing}"
    )


def _clean_recent_log(log, *, limit=12, empty="  (no recent diagnostic messages)"):
    lines = [line for line in _outer_log_lines(log) if _TQDM_FRAME_RE.match(line) is None]
    diagnostics = [line.strip() for line in compact_warning_lines(lines) if line.strip()]
    if not diagnostics:
        return empty
    return sanitize_terminal("\n".join(diagnostics[-limit:]), multiline=True)


def _status_phase_records(records, *, cpu_phase):
    """Select the active phase for the headline without hiding other rows."""
    if cpu_phase:
        selected = {
            record["material"]: record
            for record in records.values()
            if record.get("phase") == "cpu"
        }
    else:
        selected = {
            record["material"]: record
            for record in records.values()
            if record.get("phase") != "cpu"
        }
    return selected or records


def _status_context(sections):
    """Normalize shared local/remote status fields before building display rows."""
    metadata = sections.get("META", "")
    fields = metadata_fields(metadata)
    scheduler = scheduler_fields(sections.get("SQUEUE", ""))
    jobid = sanitize_terminal(sections.get("JOB") or fields.get("job", "?"))
    state_text = sanitize_terminal(sections.get("STATE") or "(no state yet)", multiline=True)
    kind = fields.get("kind", "material-sweep")
    diagnostic = kind == "line-grid-bounds"
    scheduler_id = scheduler.get("job_id") or fields.get("slurm_job_id", "-")
    scheduler_state = scheduler.get("state", "NOT_QUEUED")
    queued = scheduler_state.upper() == "PENDING" or state_text.lower().startswith("queued")
    display_state = (
        scheduler_state
        if scheduler_state not in ("", "NOT_QUEUED")
        else ("PENDING" if queued else state_text)
    )
    # Progress is fetched at all verbosity levels, but legacy log parsing
    # remains restricted to -vv. Diagnostic jobs do not consume progress.
    records = {} if diagnostic else parse_progress_records(sections.get("PROGRESS", ""))
    if jobid == "local" and state_text in {"failed", "cancelled", "paused", "done"}:
        # A local exception may end the sweep before the next material heartbeat.
        # Only the display snapshot changes. The saved progress format stays intact.
        display_state = state_text
        if state_text != "done":
            for record in records.values():
                if record["state"] == "running":
                    record["state"] = state_text
                    record.pop("activity", None)
    cpu_phase = fields.get("cpu_only") == "True" or state_text.startswith(
        ("profiling CPU", "completed CPU", "CPU profile failed", "done CPU", "FAILED CPU")
    )
    return {
        "metadata": metadata,
        "fields": fields,
        "scheduler": scheduler,
        "jobid": jobid,
        "state_text": state_text,
        "kind": kind,
        "diagnostic": diagnostic,
        "materials": fields.get("materials", "-").split(),
        "scheduler_id": scheduler_id,
        "queued": queued,
        "display_state": display_state,
        "progress_state": "paused" if queued else None,
        "records": records,
        "cpu_phase": cpu_phase,
        "phase_records": _status_phase_records(records, cpu_phase=cpu_phase),
    }


def _status_queue_rows(sections, context):
    """Pending-queue position and priority caveat, when a snapshot exists."""
    queue_context = (
        _pending_queue_context(sections.get("QUEUE", ""), context["scheduler_id"])
        if context["queued"]
        else None
    )
    if queue_context is None:
        return []
    top = queue_context["top"]
    return [
        (
            "Queue position",
            f"{queue_context['rank']}/{queue_context['count']} pending in "
            f"{queue_context['partition']}",
        ),
        (
            "Queue leader",
            f"{top['job_id']} · {top['user']}/{top['name']} · {top['reason']}",
        ),
        (
            "Queue note",
            "Priority snapshot; priority can change and backfill may run lower-ranked jobs first.",
        ),
    ]


def _status_diagnostic_rows(context):
    fields = context["fields"]
    slice_text = fields.get("slice_minutes", "-")
    try:
        hard_minutes = max(1, math.ceil(float(slice_text) * 3))
    except ValueError:
        hard_minutes = "-"
    return [
        ("Kind", context["kind"]),
        ("Energies", f"{fields.get('energies', '-')} keV"),
        ("Slice", f"{slice_text} min soft / {hard_minutes} min hard"),
        ("Output", fields.get("json_out", "-")),
    ]


def _status_summary_rows(context, *, compact=False):
    """Material and mode rows common to scan and material-based remote jobs."""
    records = context["phase_records"]
    materials = context["materials"]
    done_materials = sum(1 for record in records.values() if record["state"] == "done")
    material_count = len([material for material in materials if material != "-"])
    mode = mode_summary(context["metadata"])
    profile = _profile_summary(context["fields"], context["jobid"], compact=compact)
    material_summary = f"{done_materials}/{material_count} complete"
    rows = []
    if compact:
        if profile:
            rows.append(
                ("Profile", profile if mode in ("unspecified", profile) else f"{profile} · {mode}")
            )
        elif mode != "unspecified":
            rows.append(("Mode", mode))
        if material_count > 1:
            rows.append(("Materials", material_summary))
        elif material_count and not records:
            rows.append(("Material", materials[0]))
    else:
        roster = _format_material_roster(materials, include_count=False)
        if roster != "-":
            material_summary += f"\n{roster}"
        rows.extend([("Materials", material_summary), ("Mode", mode)])
        if profile is not None:
            rows.append(("Profile", profile))
    if execution := context["fields"].get("execution"):
        rows.append(("Execution", execution))
    return rows


def _status_progress_rows(context, detail, width):
    """Keep weighted compute, case completion and measured time distinct."""
    records = context["phase_records"]
    if not records:
        return []
    materials = context["materials"]
    has_cost = _has_cost_data(records)
    timing = _compute_time_estimate(
        records,
        materials,
        use_cost=has_cost,
        parallel_materials=context["fields"].get("parallel_materials", 1),
    )
    bars = dict(
        state_override=context["progress_state"],
        track_width=16 if width is None or width >= 60 else 8,
        compact=width is not None,
    )
    overall = _overall_progress_line(records, materials, use_cost=has_cost, **bars)
    # Piped status keeps the established comparison rows. In the terminal
    # a single material already has exact case counts and a bar of its own.
    single = width is not None and len(materials) <= 1 and len(context["records"]) == 1
    rows = []
    if width is None:
        label = "Progress (compute)" if has_cost and detail >= 1 else "Progress"
        rows.append((label, f"{overall}  ·  {_compute_time_suffix(timing)}"))
    elif not single or (has_cost and next(iter(records.values()))["total_cases"] > 1):
        rows.append(("Compute" if has_cost else "Cases", overall))
    if has_cost and detail >= 1 and not single:
        label = "Progress (cases)" if width is None else "Cases"
        rows.append((label, _overall_progress_line(records, materials, **bars)))
    if width is not None and timing["elapsed"] is not None:
        rows.append(("Time", _compute_time_suffix(timing, detail=detail)))
    return rows


def _status_header_rows(sections, context, detail, width):
    rows = [("State", context["display_state"])] if width is None else []
    capture_sizes = sanitize_terminal(sections.get("TRAJECTORIES", ""), multiline=True).strip()
    if capture_sizes:
        rows.append(("Trajectory bytes / stem", capture_sizes))
    timeout_event = sanitize_terminal(sections.get("TIMEOUT", "")).strip()
    if timeout_event:
        rows.append(("Last timeout", timeout_event))
    if context["cpu_phase"] and context["state_text"] != context["display_state"]:
        rows.append(("Phase", context["state_text"]))
    rows.extend(_status_queue_rows(sections, context))
    if context["diagnostic"]:
        rows.extend(_status_diagnostic_rows(context))
    else:
        rows.extend(_status_summary_rows(context, compact=width is not None))
        rows.extend(_status_progress_rows(context, detail, width))
    return rows


def _status_allocation_rows(context):
    scheduler = context["scheduler"]
    rows = [
        ("SLURM job", context["scheduler_id"]),
        ("Partition", scheduler.get("partition", "-")),
        ("Elapsed", scheduler.get("elapsed", "-")),
        ("Remaining", scheduler.get("left", "-")),
    ]
    nodes = scheduler.get("nodes", "-")
    reason = scheduler.get("reason", "-")
    # squeue %R is a node list while running and a reason while pending.
    if scheduler.get("state") == "RUNNING" and reason not in ("", "-", "None"):
        rows.append(("Nodes", f"{nodes} ({reason})" if nodes != "-" else reason))
    else:
        rows.extend([("Nodes", nodes), ("Reason", reason)])
    rows.append(("Workers", context["fields"].get("workers", "-")))
    return rows


def _case_groups(context, width):
    """Keep work needing attention above a compact summary of completed materials."""
    records = context["records"]
    completed = []
    if width is not None and len(records) > 1:
        rank = {m: i for i, m in enumerate(context["materials"])}
        done = [r for r in records.values() if r["state"] == "done"]
        for record in sorted(done, key=lambda r: rank.get(r["material"], len(rank))):
            label, _, count, _, _, split = _case_progress_row(record, width)
            if width < 48:
                split = f"{record['cached_cases']}/{record['completed_new_cases']}"
            completed.append((label, " · ".join(filter(None, (count, split)))))
        records = {k: r for k, r in records.items() if r["state"] != "done"}
    return records, completed


def _case_sections(sections, context, detail, width):
    """Group material activity, scientific detail and still-unreported names."""
    records, completed = _case_groups(context, width)
    progress = _format_case_progress(
        records,
        context["materials"],
        width=width,
        local_state=context["state_text"] if context["jobid"] == "local" else None,
    )
    if not context["records"] and detail >= 2:
        progress = (
            _legacy_progress(sections.get("LOG", ""), context["state_text"], width=width)
            or progress
        )
    if records or not completed:
        yield "CASE PROGRESS", progress
    if detail >= 1 and (
        adaptive := _format_adaptive_progress(records, detail, width=width, inline=context["live"])
    ):
        yield "ADAPTIVE STOPPING", adaptive
    if detail >= 2 and (numerics := _format_case_numerics(records, width=width)):
        yield "CASE NUMERICS (runtime plan)", numerics
    if performance := _format_performance_profiles(sections.get("PERFORMANCE", ""), width=width):
        yield "PERFORMANCE PROFILE", performance
    if completed:
        heading = "COMPLETED · cases · cached/new" if width < 48 else "COMPLETED MATERIALS"
        yield heading, format_fields(completed, width=width)
    if width is not None and len(context["materials"]) > 1:
        waiting = [m for m in context["materials"] if m not in context["phase_records"]]
        if waiting:
            yield "AWAITING PROGRESS", "  " + ", ".join(waiting)


def _status_sections(sections, context, detail, width):
    """Give both full and paged views the same headings, order and content."""
    if rows := _status_header_rows(sections, context, detail, width):
        yield "", format_fields(rows, width=width)
    if not context["diagnostic"]:
        yield from _case_sections(sections, context, detail, width)
    if detail >= 1:
        allocation = _status_allocation_rows(context)
        if width is None:
            yield "ALLOCATION", format_fields(allocation)
        elif parts := [f"{k} {v}" for k, v in allocation if v not in {"", "-", "None"}]:
            yield "ALLOCATION", "\n".join("  " + line for line in pack(parts, width - 2))
    if detail >= 2:
        if usage := _format_compute_usage(sections.get("RESOURCES", ""), width=width):
            heading = "COMPUTE USAGE"
            if context["fields"].get("execution"):
                heading = "COORDINATOR USAGE"
            elif context["jobid"] != "local":
                heading += " · SSH host"
            yield heading, usage
        log = sections.get("LOG", "")
        diagnostics = (
            _clean_recent_log(log, empty="") if width is not None else _clean_recent_log(log)
        )
        if diagnostics:
            yield "RECENT LOG (diagnostics only)", diagnostics


def _status_blocks(sections, detail, width, *, live=False):
    context = _status_context(sections)
    context["live"] = live
    title = f"JOB {context['jobid']}"
    if width is not None:
        title += f" · {context['display_state']}"
    return title, _status_sections(sections, context, detail, width)


def format_job_status(sections, detail, *, width=None):
    """Render shared status, fitting tables to the current terminal width."""
    if width is None and sys.stdout.isatty():
        width = shutil.get_terminal_size((100, 24)).columns
    title, blocks = _status_blocks(sections, detail, width)
    output = [title]
    for heading, body in blocks:
        if heading:
            output.extend(["", heading])
        output.append(body)
    # Cover free text too: diagnostics, queue notes, legacy bars and headings.
    return "\n".join(wrap_cell("\n".join(output), width))
