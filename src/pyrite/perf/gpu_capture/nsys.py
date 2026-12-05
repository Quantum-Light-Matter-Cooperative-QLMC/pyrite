"""Nsight Systems driver: capture-range command, SQLite export and summary.

The default capture range is ``cudaProfilerApi``: only the workload's warmed
``cudaProfilerStart/Stop`` window is recorded. ``nvtx`` capture starts at the
first push of a named NVTX range instead; ``none`` records the whole process.
The summary reads the exported SQLite with the standard library: kernels
(name, launches, total/mean device time, launch geometry, registers), NVTX
ranges with the device-busy time of kernels launched inside them, memcpy
traffic, CUDA API and synchronization totals. A table the trace lacks is
reported with a reason, never as zero.
"""

from __future__ import annotations

import bisect
import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

CAPTURE_RANGES = ("cudaProfilerApi", "nvtx", "none")
_COPY_KIND = {1: "h2d", 2: "d2h", 8: "d2d", 10: "p2p"}
_SYNC_KIND = {1: "event", 2: "stream_wait_event", 3: "stream", 4: "context", 5: "device"}


def nsys_command(
    nsys: str,
    output_base: Path,
    child: list[str],
    *,
    capture_range: str = "cudaProfilerApi",
    nvtx_capture: str | None = None,
    osrt: bool = False,
) -> list[str]:
    """``nsys profile`` argv around ``child`` writing ``output_base.nsys-rep``."""
    if capture_range not in CAPTURE_RANGES:
        raise ValueError(f"capture range must be one of {', '.join(CAPTURE_RANGES)}")
    if capture_range == "nvtx" and not nvtx_capture:
        raise ValueError("nvtx capture range needs an NVTX range name")
    trace = "cuda,nvtx,osrt" if osrt else "cuda,nvtx"
    argv = [
        nsys,
        "profile",
        f"--trace={trace}",
        "--sample=none",
        "--cpuctxsw=none",
        "--wait=all",
        "--force-overwrite=true",
        f"--output={output_base}",
    ]
    if capture_range != "none":
        argv += [f"--capture-range={capture_range}", "--capture-range-end=stop"]
    if capture_range == "nvtx":
        argv.append(f"--nvtx-capture={nvtx_capture}")
    return [*argv, *child]


def export_sqlite_command(nsys: str, report: Path, sqlite_path: Path) -> list[str]:
    """``nsys export`` argv writing the trace's SQLite database."""
    return [
        nsys,
        "export",
        "--type",
        "sqlite",
        "--force-overwrite",
        "true",
        "--output",
        str(sqlite_path),
        str(report),
    ]


def _tables(db: sqlite3.Connection) -> set[str]:
    return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def _strings(db: sqlite3.Connection, tables: set[str]) -> dict[int, str]:
    if "StringIds" not in tables:
        return {}
    return dict(db.execute("SELECT id, value FROM StringIds"))


def _union_ns(intervals: list[tuple[int, int]]) -> int:
    total, end = 0, None
    for start, stop in sorted(intervals):
        if end is None or start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def _device_activity_windows(db, tables):
    """Union trace-observed kernel, copy and memset intervals per device."""
    intervals = defaultdict(list)
    for table in (
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "CUPTI_ACTIVITY_KIND_MEMSET",
    ):
        if table not in tables:
            continue
        if not {"deviceId", "start", "end"} <= _columns(db, table):
            return {"value": None, "reason": f"trace has no device intervals in {table}"}
        for device, start, end in db.execute(
            f"SELECT deviceId, start, end FROM {table} WHERE end > start"
        ):
            if device is None:
                return {"value": None, "reason": f"trace has unassigned activity in {table}"}
            intervals[device].append((start, end))

    windows = []
    for device, rows in sorted(intervals.items()):
        span = max(end for _, end in rows) - min(start for start, _ in rows)
        active = _union_ns(rows)
        windows.append(
            {"device_id": device, "window_ns": span, "activity_ns": active, "gap_ns": span - active}
        )
    return {"devices": windows, "scope": "first to last traced kernel, copy or memset per device"}


def _kernel_rows(db, tables, strings):
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        return None
    columns = _columns(db, "CUPTI_ACTIVITY_KIND_KERNEL")
    wanted = [
        "start",
        "end",
        "shortName",
        "correlationId",
        "gridX",
        "gridY",
        "gridZ",
        "blockX",
        "blockY",
        "blockZ",
        "registersPerThread",
        "staticSharedMemory",
        "dynamicSharedMemory",
        "localMemoryPerThread",
    ]
    present = [name for name in wanted if name in columns]
    rows = []
    for values in db.execute(f"SELECT {', '.join(present)} FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        row = dict(zip(present, values, strict=True))
        row["name"] = strings.get(row.get("shortName"), str(row.get("shortName")))
        rows.append(row)
    return rows


def _geometry(row: dict) -> dict:
    def triple(prefix):
        parts = [row.get(f"{prefix}{axis}") for axis in "XYZ"]
        return None if any(part is None for part in parts) else parts

    return {
        "grid": triple("grid"),
        "block": triple("block"),
        "registers_per_thread": row.get("registersPerThread"),
        "static_shared_bytes": row.get("staticSharedMemory"),
        "dynamic_shared_bytes": row.get("dynamicSharedMemory"),
        "local_bytes_per_thread": row.get("localMemoryPerThread"),
    }


def summarize_kernels(rows: list[dict]) -> list[dict]:
    """Per kernel name: launches, device time and the first launch's geometry."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["name"]].append(row)
    out = []
    for name, launches in grouped.items():
        durations = [row["end"] - row["start"] for row in launches]
        geometries = {repr(_geometry(row)) for row in launches}
        out.append(
            {
                "name": name,
                "launches": len(launches),
                "total_ns": sum(durations),
                "mean_ns": sum(durations) / len(durations),
                "min_ns": min(durations),
                "max_ns": max(durations),
                "geometry": _geometry(launches[0]),
                "distinct_geometries": len(geometries),
            }
        )
    return sorted(out, key=lambda item: item["total_ns"], reverse=True)


def _nvtx_ranges(db, tables, strings):
    if "NVTX_EVENTS" not in tables:
        return None
    columns = _columns(db, "NVTX_EVENTS")
    text_id = "textId" if "textId" in columns else "NULL"
    rows = db.execute(
        f"SELECT start, end, text, {text_id}, globalTid FROM NVTX_EVENTS "
        "WHERE end IS NOT NULL AND end >= start"
    ).fetchall()
    return [
        (start, end, text or strings.get(tid_text, ""), tid)
        for start, end, text, tid_text, tid in rows
        if text or strings.get(tid_text)
    ]


def _launches(db, tables):
    """``{correlationId: (launch start, thread)}`` of CUDA runtime/driver calls."""
    out = {}
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            for start, tid, cid in db.execute(
                f"SELECT start, globalTid, correlationId FROM {table}"
            ):
                out.setdefault(cid, (start, tid))
    return out


def summarize_nvtx(ranges, kernels, launches) -> list[dict]:
    """Per NVTX range name: count, host span, and device-busy of its kernels.

    A kernel belongs to every range open on its launching thread when the
    launch call started; busy time is the union of those kernels' device
    intervals, so overlapping kernels are not double counted.
    """
    by_thread: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    for start, end, name, tid in ranges:
        by_thread[tid].append((start, end, name))
    for spans in by_thread.values():
        spans.sort()
    device: dict[str, list[tuple[int, int]]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)
    for kernel in kernels:
        launch = launches.get(kernel.get("correlationId"))
        if launch is None:
            continue
        start, tid = launch
        spans = by_thread.get(tid, [])
        upto = bisect.bisect_right(spans, (start, float("inf"), ""))
        for span_start, span_end, name in spans[:upto]:
            if span_start <= start <= span_end:
                device[name].append((kernel["start"], kernel["end"]))
                counts[name] += 1
    summary: dict[str, dict] = {}
    for start, end, name, _tid in ranges:
        item = summary.setdefault(name, {"name": name, "count": 0, "host_ns": 0})
        item["count"] += 1
        item["host_ns"] += end - start
    for name, item in summary.items():
        item["kernel_launches"] = counts.get(name, 0)
        item["gpu_busy_ns"] = _union_ns(device.get(name, []))
    return sorted(summary.values(), key=lambda item: item["host_ns"], reverse=True)


def _memcpy(db, tables):
    if "CUPTI_ACTIVITY_KIND_MEMCPY" not in tables:
        return None
    out: dict[str, dict] = {}
    for kind, size, duration in db.execute(
        "SELECT copyKind, bytes, end - start FROM CUPTI_ACTIVITY_KIND_MEMCPY"
    ):
        item = out.setdefault(
            _COPY_KIND.get(kind, f"kind{kind}"), {"count": 0, "bytes": 0, "total_ns": 0}
        )
        item["count"] += 1
        item["bytes"] += size or 0
        item["total_ns"] += duration
    return out


def _api(db, tables, strings):
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        return None
    out: dict[str, dict] = {}
    for name_id, duration in db.execute(
        "SELECT nameId, end - start FROM CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        name = re.sub(r"_v\d+$", "", strings.get(name_id, str(name_id)))
        item = out.setdefault(name, {"name": name, "calls": 0, "total_ns": 0})
        item["calls"] += 1
        item["total_ns"] += duration
    return sorted(out.values(), key=lambda item: item["total_ns"], reverse=True)


def _sync(db, tables):
    if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" not in tables:
        return None
    columns = _columns(db, "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")
    kind = "syncType" if "syncType" in columns else "NULL"
    out: dict[str, dict] = {}
    for sync_kind, duration in db.execute(
        f"SELECT {kind}, end - start FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"
    ):
        item = out.setdefault(
            _SYNC_KIND.get(sync_kind, str(sync_kind)), {"count": 0, "total_ns": 0}
        )
        item["count"] += 1
        item["total_ns"] += duration
    return out


def _missing(value, table: str):
    return value if value is not None else {"value": None, "reason": f"trace has no {table} table"}


def summarize_sqlite(path: Path, kernel_regex: str | None = None) -> dict:
    """Normalized summary of one exported Nsight Systems SQLite trace."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        tables = _tables(db)
        strings = _strings(db, tables)
        kernels = _kernel_rows(db, tables, strings)
        ranges = _nvtx_ranges(db, tables, strings)
        launches = _launches(db, tables)
        kernel_summary = summarize_kernels(kernels) if kernels is not None else None
        nvtx = summarize_nvtx(ranges, kernels or [], launches) if ranges is not None else None
        busy = None
        window = None
        if kernels:
            busy = _union_ns([(row["start"], row["end"]) for row in kernels])
            window = max(row["end"] for row in kernels) - min(row["start"] for row in kernels)
        summary = {
            "kernels": _missing(kernel_summary, "CUPTI_ACTIVITY_KIND_KERNEL"),
            "nvtx": _missing(nvtx, "NVTX_EVENTS"),
            "memcpy": _missing(_memcpy(db, tables), "CUPTI_ACTIVITY_KIND_MEMCPY"),
            "cuda_api": _missing(_api(db, tables, strings), "CUPTI_ACTIVITY_KIND_RUNTIME"),
            "synchronization": _missing(_sync(db, tables), "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"),
            "gpu_busy_ns": busy,
            "kernel_window_ns": window,
            "device_activity_windows": _device_activity_windows(db, tables),
        }
    finally:
        db.close()
    summary["verification"] = verify_kernels(kernel_summary, kernel_regex)
    return summary


def verify_kernels(kernels: list[dict] | None, kernel_regex: str | None) -> dict:
    """Whether the requested kernel (or any kernel) ran inside the capture."""
    if kernels is None:
        return {"ok": False, "matched": [], "launches": 0, "reason": "trace recorded no kernels"}
    pattern = re.compile(kernel_regex) if kernel_regex else None
    matched = [k for k in kernels if pattern is None or pattern.search(k["name"])]
    launches = sum(k["launches"] for k in matched)
    reason = None
    if not launches:
        reason = (
            f"no kernel matching {kernel_regex!r} ran inside the capture"
            if kernel_regex
            else "no kernel ran inside the capture"
        )
    return {
        "ok": reason is None,
        "regex": kernel_regex,
        "matched": [{"name": k["name"], "launches": k["launches"]} for k in matched],
        "launches": launches,
        "reason": reason,
    }


def write_csvs(summary: dict, directory: Path) -> list[Path]:
    """CSV views of the kernel and NVTX tables next to the native report."""
    written = []
    for key, fields in (
        ("kernels", ["name", "launches", "total_ns", "mean_ns", "min_ns", "max_ns"]),
        ("nvtx", ["name", "count", "host_ns", "kernel_launches", "gpu_busy_ns"]),
    ):
        rows = summary.get(key)
        if not isinstance(rows, list):
            continue
        path = directory / f"{key}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        written.append(path)
    return written
