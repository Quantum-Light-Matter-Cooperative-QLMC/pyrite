"""Native rocprofv3 CSV captures filtered to a warmed ROCTx window."""

import csv
import gzip
import math
import re
from collections import defaultdict
from pathlib import Path

from ..._gpu_phases import CAPTURE_WINDOW_RANGE


def trace_command(tool: str, output: Path, workload: list[str]) -> list[str]:
    """Keep HIP API, device dispatch and marker outputs as separate native CSVs."""
    return [
        tool,
        "--hip-trace",
        "--kernel-trace",
        "--marker-trace",
        "--output-format",
        "csv",
        "--output-directory",
        str(output),
        "--",
        *workload,
    ]


def _rows(path: Path, required: set[str]):
    open_text = gzip.open if path.suffix == ".gz" else open
    with open_text(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name}: missing expected ROCprofiler CSV columns")
        yield from reader


def _bounds(row):
    return int(row["Start_Timestamp"]), int(row["End_Timestamp"])


def _traces(directory: Path):
    timestamps = {"Start_Timestamp", "End_Timestamp"}
    for trace in sorted(directory.glob("*kernel_trace.csv")):
        marker = trace.with_name(
            trace.name.removesuffix("kernel_trace.csv") + "marker_api_trace.csv"
        )
        if not marker.is_file():
            continue
        windows = [
            _bounds(row)
            for row in _rows(marker, timestamps | {"Function"})
            if row["Function"] == CAPTURE_WINDOW_RANGE
        ]
        yield (
            [(start, end) for start, end in windows if start < end],
            _rows(trace, timestamps | {"Kernel_Name", "Dispatch_Id"}),
        )


def _in_window(bounds, windows):
    start, end = bounds
    return start <= end and any(lo <= start <= end <= hi for lo, hi in windows)


def summarize_trace(directory: Path, expression: str, minimum_launches: int) -> dict:
    """Require a native range and enough matching real dispatches inside it."""
    selector = re.compile(expression)
    names = defaultdict(list)
    windows_seen = 0
    matches = 0
    for windows, rows in _traces(directory):
        windows_seen += len(windows)
        for row in rows:
            start, end = _bounds(row)
            if _in_window((start, end), windows):
                name = row["Kernel_Name"]
                names[name].append(end - start)
                matches += bool(selector.search(name))
    kernels = [
        dict(
            name=name,
            launches=len(times),
            total_ns=sum(times),
            mean_ns=sum(times) / len(times),
            geometry=None,
            distinct_geometries=None,
        )
        for name, times in sorted(names.items())
    ]
    reason = None
    if not windows_seen:
        reason = "no ROCTx capture.window range found in a process with a kernel trace"
    elif matches < minimum_launches:
        reason = f"found {matches} matching dispatches inside the window; need {minimum_launches}"
    return {
        "kernels": kernels,
        "windows": windows_seen,
        "verification": {"ok": reason is None, "matching_launches": matches, "reason": reason},
    }


def trace_report(run_dir: Path, entry: dict, config: dict) -> dict:
    """Verify native output independently of the workload's claimed launches."""
    result = dict(entry)
    if entry["status"] == "skipped":
        return result
    reason = entry.get("reason")
    if entry["status"] == "ran" and entry["returncode"] == 0:
        try:
            summary = summarize_trace(
                run_dir / "rocprofv3",
                config["kernel_regex"],
                config["launch_skip"] + config["launch_count"],
            )
        except (OSError, TypeError, ValueError) as exc:
            reason = f"invalid rocprofv3 output: {exc}"
        else:
            result["verification"] = summary.pop("verification")
            result["summary"] = summary
            reason = result["verification"]["reason"]
            result["status"] = "ok" if reason is None else "failed"
    if result["status"] != "ok":
        result["reason"] = (
            reason or f"rocprofv3 exited {entry.get('returncode')} (see logs/rocprofv3.log)"
        )
        result["verification"] = {"ok": False, "reason": result["reason"]}
        if result["status"] == "ran":
            result["status"] = "failed"
    return result


def counter_target(directory: Path, expression: str, skip: int, count: int) -> dict:
    """Map warmed dispatch IDs to per-kernel iteration indices for counter replay."""
    traces = list(_traces(directory))
    if len(traces) != 1:
        raise ValueError("counter replay needs a single process with a marker and dispatch trace")
    windows, rows = traces[0]
    rows = sorted(rows, key=lambda row: int(row["Dispatch_Id"]))
    selected = [
        row
        for row in rows
        if re.search(expression, row["Kernel_Name"]) and _in_window(_bounds(row), windows)
    ]
    names = {row["Kernel_Name"] for row in selected}
    if len(names) != 1 or len(selected) < skip + count:
        raise ValueError("counter replay needs one matching kernel and enough warmed dispatches")
    name = names.pop()
    if any(name in row["Kernel_Name"] and row["Kernel_Name"] != name for row in rows):
        raise ValueError("rocprof-compute substring filter also matches another kernel")
    dispatches = [int(row["Dispatch_Id"]) for row in selected[skip : skip + count]]
    iterations = [
        index
        for index, row in enumerate((row for row in rows if row["Kernel_Name"] == name), 1)
        if int(row["Dispatch_Id"]) in dispatches
    ]
    return {"kernel": name, "dispatches": dispatches, "iterations": iterations}


def counter_command(tool: str, output: Path, workload: list[str], target: dict) -> list[str]:
    return [
        tool,
        "profile",
        "--no-roof",
        "--name",
        "pyrite",
        "--output-directory",
        str(output),
        "--kernel",
        target["kernel"],
        "--kernel-iteration-range",
        *(str(index) for index in target["iterations"]),
        "--",
        *workload,
    ]


def _counter_metric(row, name):
    try:
        value = float(row.get(name, ""))
    except (TypeError, ValueError):
        value = math.nan
    valid = math.isfinite(value)
    return {
        "value": value if valid else None,
        "unit": None,
        "logical": name,
        "reason": None if valid else "metric unavailable in the collected counter rows",
    }


def read_counters(directory: Path, target: dict, metrics: list[str]) -> list[dict]:
    """Accept only the exact native replay dispatch set observed in the warm trace."""
    paths = sorted(directory.rglob("pmc_perf.csv*"))
    if not paths:
        paths = sorted(directory.rglob("results_pmc_perf_*.csv*"))
    if not paths:
        raise ValueError("no ROCm Compute Profiler counter CSVs found; output format unsupported")
    captures = {dispatch: {} for dispatch in target["dispatches"]}
    for path in paths:
        rows = _counter_rows(path, target)
        for dispatch, row in rows.items():
            captures[dispatch].update(
                {key: row[key] for key in metrics if key in row and key not in captures[dispatch]}
            )
    return [
        {
            "kernel": target["kernel"],
            "grid": None,
            "block": None,
            "metrics": {
                f"amd.rocprof-compute.{name}": _counter_metric(row, name) for name in metrics
            },
        }
        for row in captures.values()
    ]


def _counter_rows(path: Path, target: dict) -> dict:
    rows = list(_rows(path, {"Kernel_Name", "Dispatch_ID"}))
    by_id = {int(row["Dispatch_ID"]): row for row in rows}
    if (
        len(by_id) != len(rows)
        or sorted(by_id) != target["dispatches"]
        or any(row["Kernel_Name"] != target["kernel"] for row in rows)
    ):
        raise ValueError(
            f"{path.name}: counter dispatch IDs or kernel name differ from the warmed trace"
        )
    return by_id


def counter_report(run_dir: Path, entry: dict, config: dict) -> dict:
    result = dict(entry)
    reason = entry.get("reason")
    if entry["status"] == "ran" and entry["returncode"] == 0:
        try:
            result["launches"] = read_counters(
                run_dir / "rocprof-compute", entry["target"], config["extra_metrics"]
            )
        except (OSError, TypeError, ValueError) as exc:
            reason = str(exc)
        else:
            result.update(status="ok", verification={"ok": True, "reason": None})
            return result
    reason = (
        reason or f"rocprof-compute exited {entry.get('returncode')} (see logs/rocprof-compute.log)"
    )
    if entry["status"] == "ran":
        result["status"] = "failed"
    result.update(reason=reason, verification={"ok": False, "reason": reason})
    return result
