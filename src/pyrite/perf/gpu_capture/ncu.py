"""Nsight Compute driver: bounded launches, dynamic metric query, CSV parsing.

Requested metrics are filtered against ``ncu --query-metrics`` for the
device before the run, because ncu aborts on an unknown metric name. Each
launch row of the report then carries every catalog metric as
``{"value", "unit", "reason"}``: a metric the device lacks, the query could
not establish, or the run did not produce is ``value: null`` with the reason,
never 0. Keys are namespaced ``nvidia.ncu.<metric>`` so other vendors' tools
(#1626) add their own namespace.

Replay perturbs clocks and caches: ncu durations are counter context, not
speedup evidence.
"""

from __future__ import annotations

import csv
import io
import re
import subprocess
from pathlib import Path

from .tools import classify_ncu_failure

NAMESPACE = "nvidia.ncu"
SECTIONS = (
    "SpeedOfLight",
    "LaunchStats",
    "Occupancy",
    "InstructionStats",
    "MemoryWorkloadAnalysis",
    "SchedulerStats",
    "WarpStateStats",
)
# Logical name -> raw ncu metric. Missing names on a device become nulls.
METRIC_CATALOG = {
    "duration_ns": "gpu__time_duration.sum",
    "inst_fp64_fma": "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
    "inst_fp64_add": "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum",
    "inst_fp64_mul": "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum",
    "inst_fp32_fma": "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "inst_fp32_add": "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "inst_fp32_mul": "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "inst_conversion": "smsp__sass_thread_inst_executed_op_conversion_pred_on.sum",
    "pipe_fp64_pct": "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active",
    "pipe_xu_pct": "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "dram_bytes": "dram__bytes.sum",
    "dram_throughput_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "registers_per_thread": "launch__registers_per_thread",
    "local_load_bytes": "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
    "local_store_bytes": "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "achieved_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "eligible_warps_per_cycle": "smsp__warps_eligible.avg.per_cycle_active",
    "issued_warps_per_cycle": "smsp__issue_active.avg.per_cycle_active",
    "stall_long_scoreboard": (
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
    ),
    "stall_short_scoreboard": (
        "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
    ),
    "branch_uniform_pct": "smsp__sass_average_branch_targets_threads_uniform.pct",
    "thread_inst_per_inst": "smsp__thread_inst_executed_per_inst_executed.ratio",
}
_METRIC_LINE = re.compile(r"^\s*([a-z0-9]+__[A-Za-z0-9_]+)\b")
_ID_COLUMNS = {
    "ID": "id",
    "Process ID": "pid",
    "Kernel Name": "kernel",
    "Block Size": "block",
    "Grid Size": "grid",
    "Stream": "stream",
    "Device": "device",
    "CC": "cc",
}


def base_metric(name: str) -> str:
    """Metric base name without rollup/submetric suffixes (``a__b.sum`` -> ``a__b``)."""
    return name.split(".", 1)[0]


def parse_query_metrics(text: str) -> set[str]:
    """Base metric names listed by ``ncu --query-metrics``."""
    names = set()
    for line in text.splitlines():
        match = _METRIC_LINE.match(line)
        if match:
            names.add(base_metric(match.group(1)))
    return names


def query_metrics(ncu: str, timeout: float = 120.0) -> tuple[set[str] | None, str | None]:
    """Device metric base names, or ``(None, reason)`` when the query fails."""
    try:
        result = subprocess.run(
            [ncu, "--query-metrics"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"ncu --query-metrics did not run: {exc}"
    names = parse_query_metrics(result.stdout)
    if result.returncode != 0 or not names:
        reason = classify_ncu_failure(result.stdout + result.stderr)
        return None, reason or f"ncu --query-metrics exited {result.returncode} with no metrics"
    return names, None


def select_metrics(
    available: set[str] | None, requested: dict[str, str] | None = None
) -> tuple[list[str], dict[str, str]]:
    """Metrics safe to request and ``{metric: reason}`` for those withheld."""
    requested = METRIC_CATALOG if requested is None else requested
    if available is None:
        return [], {}
    selected, withheld = [], {}
    for metric in requested.values():
        if base_metric(metric) in available:
            selected.append(metric)
        else:
            withheld[metric] = "metric not offered by this device (ncu --query-metrics)"
    return sorted(set(selected)), withheld


def ncu_command(
    ncu: str,
    output_base: Path,
    child: list[str],
    *,
    metrics: list[str],
    sections: tuple[str, ...] = SECTIONS,
    kernel_regex: str | None = None,
    launch_skip: int = 0,
    launch_count: int = 10,
    nvtx_include: tuple[str, ...] = (),
    capture_range: str = "cudaProfilerApi",
) -> list[str]:
    """``ncu`` argv around ``child`` writing ``output_base.ncu-rep``."""
    if launch_count < 1:
        raise ValueError("launch count must be at least 1")
    if launch_skip < 0:
        raise ValueError("launch skip must not be negative")
    argv = [
        ncu,
        "--target-processes",
        "all",
        "--launch-skip",
        str(launch_skip),
        "--launch-count",
        str(launch_count),
        "--force-overwrite",
        "--export",
        str(output_base),
    ]
    if capture_range == "cudaProfilerApi":
        argv += ["--profile-from-start", "off"]
    if kernel_regex:
        argv += ["--kernel-name", f"regex:{kernel_regex}"]
    if nvtx_include:
        argv.append("--nvtx")
        for expression in nvtx_include:
            argv += ["--nvtx-include", expression]
    for section in sections:
        argv += ["--section", section]
    if metrics:
        argv += ["--metrics", ",".join(metrics)]
    return [*argv, *child]


def import_csv_command(ncu: str, report: Path) -> list[str]:
    """``ncu --import`` argv printing every collected metric as raw CSV."""
    return [ncu, "--import", str(report), "--page", "raw", "--csv", "--print-units", "base"]


def import_source_command(ncu: str, report: Path) -> list[str]:
    """``ncu --import`` argv printing per-instruction SASS (with source lines) as CSV."""
    return [ncu, "--import", str(report), "--page", "source", "--print-source", "sass", "--csv"]


def _number(text: str):
    cleaned = text.replace(",", "").strip()
    if cleaned in ("", "n/a", "N/A", "nan"):
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    return int(value) if value.is_integer() and "." not in cleaned else value


def parse_raw_csv(text: str) -> list[dict]:
    """Launch rows of ``ncu --page raw --csv``: identity fields plus raw metrics.

    The first CSV row names columns; with ``--print-units`` the second row
    holds units. Metric values keep their unit.
    """
    lines = [line for line in text.splitlines() if line.startswith('"')]
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if not rows:
        return []
    header = rows[0]
    # The units row leaves the identity columns (``ID`` first) empty.
    units = rows[1] if len(rows) > 1 and rows[1][:1] == [""] else None
    body = rows[2:] if units is not None else rows[1:]
    launches = []
    for values in body:
        launch: dict = {"metrics": {}}
        for index, column in enumerate(header):
            value = values[index] if index < len(values) else ""
            if column in _ID_COLUMNS:
                launch[_ID_COLUMNS[column]] = value
            elif "__" in column:
                launch["metrics"][column] = {
                    "value": _number(value),
                    "unit": (units[index] or None) if units and index < len(units) else None,
                }
        launches.append(launch)
    return launches


def normalize_launch(launch: dict, withheld: dict[str, str], failure: str | None) -> dict:
    """Catalog metrics of one launch: values, or nulls with a reason."""
    raw = launch.get("metrics", {})
    metrics = {}
    for logical, metric in METRIC_CATALOG.items():
        entry = raw.get(metric)
        key = f"{NAMESPACE}.{metric}"
        if entry is not None and entry["value"] is not None:
            metrics[key] = {"logical": logical, **entry, "reason": None}
            continue
        reason = withheld.get(metric) or failure or "metric absent from ncu output for this launch"
        metrics[key] = {"logical": logical, "value": None, "unit": None, "reason": reason}
    extra = {
        f"{NAMESPACE}.{name}": {
            **entry,
            "reason": None if entry["value"] is not None else "empty in ncu output",
        }
        for name, entry in raw.items()
        if name not in METRIC_CATALOG.values()
    }
    return {
        "kernel": launch.get("kernel"),
        "id": launch.get("id"),
        "grid": launch.get("grid"),
        "block": launch.get("block"),
        "stream": launch.get("stream"),
        "metrics": metrics,
        "section_metrics": extra,
    }


def verify_launches(launches: list[dict], kernel_regex: str | None, failure: str | None) -> dict:
    """Whether ncu profiled the requested kernel (or any kernel)."""
    pattern = re.compile(kernel_regex) if kernel_regex else None
    matched = [
        launch
        for launch in launches
        if pattern is None or pattern.search(str(launch.get("kernel") or ""))
    ]
    names: dict[str, int] = {}
    for launch in matched:
        names[str(launch.get("kernel"))] = names.get(str(launch.get("kernel")), 0) + 1
    reason = None
    if not matched:
        reason = failure or (
            f"ncu profiled no kernel matching {kernel_regex!r}"
            if kernel_regex
            else "ncu profiled no kernel"
        )
    return {
        "ok": reason is None,
        "regex": kernel_regex,
        "matched": [{"name": name, "launches": count} for name, count in names.items()],
        "launches": len(matched),
        "reason": reason,
    }
