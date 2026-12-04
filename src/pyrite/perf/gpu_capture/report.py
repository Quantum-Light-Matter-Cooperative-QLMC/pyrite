"""Normalized GPU capture report (schema ``pyrite.gpu-capture.v1``) and comparison.

:func:`build_report` derives the report from a capture directory: its
``manifest.json`` (what ran, with which tools and options) and the native
artifacts (``nsys`` SQLite, ``ncu`` raw CSV, telemetry, workload records). It
can be re-run on the same directory (``pyrite-dev performance report``).

Top-level fields: ``schema``, ``benchmark_id``, ``created``, ``code`` (git
revision), ``vendor``, ``host``, ``hardware``, ``software`` (tool versions
keyed by tool), ``config``, ``workload``, ``passes`` (per tool: status,
reason, artifacts, summary, verification), ``kernels`` (identity, launches,
geometry), ``phases`` (NVTX host vs GPU-busy time, plus any CPU/GPU phase
times the workload reports), ``hardware_metrics`` (per kernel, per
``<vendor>.<tool>.<metric>`` key: mean over profiled launches, or ``null``
with ``reason``), ``dispatch`` and ``qualification`` (from the workload
record, else ``null`` with reason), ``telemetry``, ``build`` and
``verification``. Unavailable values are ``null`` with a reason, never 0.

Workloads report extra facts by writing JSON to the path in
``PYRITE_GPU_CAPTURE_RECORD``; recognized keys are ``phases``, ``dispatch``
and ``qualification``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

SCHEMA = "pyrite.gpu-capture.v1"
RECORD_ENV = "PYRITE_GPU_CAPTURE_RECORD"
PROFILED_TIMES_NOTE = (
    "profiled durations: tracing and replay perturb clocks and caches; "
    "not speedup evidence (use uninstrumented paired runs)"
)


class ReportError(ValueError):
    """A capture directory or report file cannot be read as schema v1."""


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError(f"cannot read {path}: {exc}") from None


def _unavailable(reason: str) -> dict:
    return {"value": None, "reason": reason}


def _nsys_pass(run_dir: Path, entry: dict, kernel_regex: str | None) -> dict:
    from .nsys import summarize_sqlite, write_csvs

    result = dict(entry)
    if entry.get("status") != "ran":
        result["verification"] = {"ok": False, "reason": entry.get("reason")}
        return result
    sqlite = run_dir / entry.get("artifacts", {}).get("sqlite", "missing.sqlite")
    if not sqlite.is_file():
        result["status"] = "failed"
        result["reason"] = entry.get("reason") or "nsys produced no SQLite export"
        result["verification"] = {"ok": False, "reason": result["reason"]}
        return result
    summary = summarize_sqlite(sqlite, kernel_regex)
    write_csvs(summary, sqlite.parent)
    result["summary"] = summary
    result["verification"] = summary.pop("verification")
    result["status"] = "ok" if entry.get("returncode") == 0 else "failed"
    if result["status"] == "failed":
        result["reason"] = f"workload under nsys exited {entry.get('returncode')}"
    return result


def _ncu_pass(run_dir: Path, entry: dict, kernel_regex: str | None) -> dict:
    from .ncu import normalize_launch, parse_raw_csv, verify_launches
    from .tools import classify_ncu_failure

    result = dict(entry)
    if entry.get("status") != "ran":
        result["verification"] = {"ok": False, "reason": entry.get("reason")}
        result["launches"] = []
        return result
    log = run_dir / entry.get("artifacts", {}).get("log", "missing.log")
    log_text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    failure = classify_ncu_failure(log_text)
    raw = run_dir / entry.get("artifacts", {}).get("csv", "missing.csv")
    launches = (
        parse_raw_csv(raw.read_text(encoding="utf-8", errors="replace")) if raw.is_file() else []
    )
    if not raw.is_file() and failure is None:
        code = entry.get("returncode")
        failure = (
            f"workload under ncu exited {code} and ncu produced no report (see logs/ncu.log)"
            if code not in (0, None)
            else "ncu produced no report: no kernel matched inside the capture range"
        )
    withheld = entry.get("withheld_metrics", {})
    if entry.get("metric_query_reason"):
        withheld = {
            **withheld,
            **dict.fromkeys(entry.get("catalog_metrics", []), entry["metric_query_reason"]),
        }
    result["launches"] = [normalize_launch(launch, withheld, failure) for launch in launches]
    result["verification"] = verify_launches(launches, kernel_regex, failure)
    ok = entry.get("returncode") == 0 and result["verification"]["ok"]
    result["status"] = "ok" if ok else "failed"
    if not ok:
        result["reason"] = (
            failure
            or result["verification"]["reason"]
            or (f"workload under ncu exited {entry.get('returncode')}")
        )
    return result


def _mean_metrics(launches: list[dict]) -> dict[str, dict]:
    """Per kernel: mean of each metric over launches; null+reason if none valued."""
    by_kernel: dict[str, list[dict]] = {}
    for launch in launches:
        by_kernel.setdefault(str(launch.get("kernel")), []).append(launch)
    out = {}
    for kernel, rows in by_kernel.items():
        metrics = {}
        for key in rows[0]["metrics"]:
            entries = [row["metrics"][key] for row in rows]
            values = [e["value"] for e in entries if isinstance(e["value"], int | float)]
            if values:
                metrics[key] = {
                    "logical": entries[0].get("logical"),
                    "value": sum(values) / len(values),
                    "unit": next((e["unit"] for e in entries if e["unit"]), None),
                    "launches": len(values),
                    "reason": None,
                }
            else:
                metrics[key] = {
                    "logical": entries[0].get("logical"),
                    "value": None,
                    "unit": None,
                    "launches": 0,
                    "reason": entries[0].get("reason") or "no valued launch",
                }
        out[kernel] = {"launches": len(rows), "metrics": metrics}
    return out


def _workload_record(run_dir: Path, manifest: dict) -> dict:
    for name in manifest.get("workload_records", []):
        path = run_dir / name
        if path.is_file():
            record = _read_json(path)
            if isinstance(record, dict):
                return record
    return {}


def _kernels(passes: dict) -> list[dict]:
    summary = (passes.get("nsys") or passes.get("rocprofv3") or {}).get("summary", {})
    kernels = summary.get("kernels")
    if isinstance(kernels, list):
        return [
            {
                "name": k["name"],
                "launches": k["launches"],
                "geometry": k["geometry"],
                "distinct_geometries": k["distinct_geometries"],
                "total_ns": k["total_ns"],
                "mean_ns": k["mean_ns"],
            }
            for k in kernels
        ]
    seen: dict[str, dict] = {}
    for launch in passes.get("ncu", {}).get("launches", []):
        item = seen.setdefault(
            str(launch["kernel"]),
            {
                "name": launch["kernel"],
                "launches": 0,
                "grid": launch["grid"],
                "block": launch["block"],
            },
        )
        item["launches"] += 1
    return list(seen.values())


def _verification(passes: dict) -> dict:
    reasons = []
    for name, entry in passes.items():
        if entry.get("status") == "skipped":
            continue
        verification = entry.get("verification") or {}
        if entry.get("status") != "ok" or not verification.get("ok"):
            reasons.append(f"{name}: {entry.get('reason') or verification.get('reason')}")
    if not any(entry.get("status") != "skipped" for entry in passes.values()):
        reasons.append("no profiler pass was requested")
    return {"ok": not reasons, "reasons": reasons}


def build_report(run_dir: Path) -> dict:
    """Schema-v1 report of one capture directory (re-derived from its artifacts)."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ReportError(f"{run_dir} has no manifest.json (not a capture directory)")
    manifest = _read_json(manifest_path)
    kernel_regex = manifest.get("config", {}).get("kernel_regex")
    raw_passes = manifest.get("passes", {})
    passes = {}
    for name, entry in raw_passes.items():
        if name == "nsys":
            passes[name] = _nsys_pass(run_dir, entry, kernel_regex)
        elif name == "ncu":
            passes[name] = _ncu_pass(run_dir, entry, kernel_regex)
        elif name == "rocprofv3":
            from .rocprof import trace_report

            passes[name] = trace_report(run_dir, entry, manifest["config"])
        elif name == "rocprof-compute":
            from .rocprof import counter_report

            passes[name] = counter_report(run_dir, entry, manifest["config"])
        else:
            passes[name] = dict(entry)
    record = _workload_record(run_dir, manifest)
    nvtx = passes.get("nsys", {}).get("summary", {}).get("nvtx")
    from .telemetry import summarize_samples

    report = {
        "schema": SCHEMA,
        "benchmark_id": manifest.get("benchmark_id"),
        "created": manifest.get("finished") or manifest.get("started"),
        "code": manifest.get("code"),
        "vendor": manifest.get("vendor", "nvidia"),
        "host": manifest.get("host"),
        "hardware": manifest.get("hardware"),
        "software": manifest.get("software"),
        "config": manifest.get("config"),
        "workload": manifest.get("workload"),
        "passes": passes,
        "kernels": _kernels(passes),
        "phases": {
            "nvtx": nvtx if isinstance(nvtx, list) else _unavailable("no NVTX ranges captured"),
            "workload": record.get("phases")
            or _unavailable("workload reported no CPU/GPU phase times"),
            "note": PROFILED_TIMES_NOTE,
        },
        "hardware_metrics": _mean_metrics(
            (passes.get("ncu") or passes.get("rocprof-compute") or {}).get("launches", [])
        ),
        "dispatch": record.get("dispatch")
        or _unavailable("workload reported no dispatch/fallback counters"),
        "qualification": record.get("qualification")
        or _unavailable("workload reported no numeric qualification result"),
        "telemetry": summarize_samples(run_dir / "telemetry.ndjson"),
        "build": manifest.get("build"),
        "verification": _verification(passes),
    }
    return report


def write_report(run_dir: Path) -> dict:
    """Build and write ``report.json``; return the report."""
    report = build_report(run_dir)
    path = Path(run_dir) / "report.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def load_report(path: Path) -> dict:
    """A schema-v1 report from a capture directory or a report JSON file."""
    path = Path(path)
    if path.is_dir():
        path = path / "report.json"
    report = _read_json(path)
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        found = report.get("schema") if isinstance(report, dict) else type(report).__name__
        raise ReportError(f"{path} is not a {SCHEMA} report (schema: {found})")
    return report


def _ratio(base, candidate):
    if not isinstance(base, int | float) or not isinstance(candidate, int | float):
        return None
    if base == 0 or not math.isfinite(base) or not math.isfinite(candidate):
        return None
    return candidate / base


def _identity_warnings(base: dict, candidate: dict) -> list[str]:
    warnings = []
    for key, label in (("hardware", "hardware"), ("software", "software")):
        b, c = base.get(key) or {}, candidate.get(key) or {}
        if key == "hardware" and b.get("name") != c.get("name"):
            warnings.append(f"{label} differs: {b.get('name')} vs {c.get('name')}")
        if key == "software" and b.get("tools") != c.get("tools"):
            warnings.append("profiler tool versions differ")
    if (base.get("config") or {}).get("capture_range") != (candidate.get("config") or {}).get(
        "capture_range"
    ):
        warnings.append("capture ranges differ")
    return warnings


def compare_reports(base: dict, candidate: dict) -> dict:
    """Per-kernel time and metric ratios (candidate / base) of two reports."""
    if base.get("vendor", "nvidia") != candidate.get("vendor", "nvidia"):
        raise ReportError("capture reports use different GPU vendors")
    base_kernels = {k["name"]: k for k in base.get("kernels", [])}
    cand_kernels = {k["name"]: k for k in candidate.get("kernels", [])}
    kernels = []
    for name in sorted(set(base_kernels) | set(cand_kernels)):
        b, c = base_kernels.get(name, {}), cand_kernels.get(name, {})
        kernels.append(
            {
                "name": name,
                "base_launches": b.get("launches"),
                "candidate_launches": c.get("launches"),
                "base_mean_ns": b.get("mean_ns"),
                "candidate_mean_ns": c.get("mean_ns"),
                "mean_ns_ratio": _ratio(b.get("mean_ns"), c.get("mean_ns")),
            }
        )
    metrics = []
    base_hw, cand_hw = base.get("hardware_metrics", {}), candidate.get("hardware_metrics", {})
    for kernel in sorted(set(base_hw) & set(cand_hw)):
        for key, b in base_hw[kernel]["metrics"].items():
            c = cand_hw[kernel]["metrics"].get(key)
            if c is None:
                continue
            reason = None
            if b["value"] is None or c["value"] is None:
                reason = b.get("reason") or c.get("reason")
            metrics.append(
                {
                    "kernel": kernel,
                    "metric": key,
                    "logical": b.get("logical"),
                    "base": b["value"],
                    "candidate": c["value"],
                    "ratio": _ratio(b["value"], c["value"]),
                    "reason": reason,
                }
            )
    return {
        "schema": f"{SCHEMA}.compare",
        "base": base.get("benchmark_id"),
        "candidate": candidate.get("benchmark_id"),
        "warnings": _identity_warnings(base, candidate),
        "kernels": kernels,
        "metrics": metrics,
        "note": PROFILED_TIMES_NOTE,
    }


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def render_summary(report: dict) -> list[str]:
    """Human summary lines of one report."""
    lines = [
        f"benchmark: {report.get('benchmark_id')}  schema: {report.get('schema')}",
        f"code: {_fmt((report.get('code') or {}).get('revision'))}  "
        f"device: {_fmt((report.get('hardware') or {}).get('name'))}",
    ]
    for name, entry in report.get("passes", {}).items():
        reason = entry.get("reason")
        lines.append(f"{name}: {entry.get('status')}" + (f" ({reason})" if reason else ""))
    for kernel in report.get("kernels", [])[:10]:
        lines.append(
            f"  kernel {kernel['name']}: {kernel['launches']} launch(es), "
            f"mean {_fmt(kernel.get('mean_ns'))} ns"
        )
    for kernel, data in report.get("hardware_metrics", {}).items():
        valued = sum(1 for m in data["metrics"].values() if m["value"] is not None)
        lines.append(
            f"  ncu {kernel}: {data['launches']} launch(es), "
            f"{valued}/{len(data['metrics'])} catalog metrics valued"
        )
    verification = report.get("verification", {})
    lines.append("verification: " + ("ok" if verification.get("ok") else "FAILED"))
    lines += [f"  {reason}" for reason in verification.get("reasons", [])]
    lines.append(f"note: {PROFILED_TIMES_NOTE}")
    return lines


def render_comparison(comparison: dict) -> list[str]:
    """Human summary lines of a comparison."""
    lines = [f"compare: {comparison['base']} -> {comparison['candidate']}"]
    lines += [f"warning: {warning}" for warning in comparison["warnings"]]
    for kernel in comparison["kernels"]:
        lines.append(
            f"  {kernel['name']}: mean {_fmt(kernel['base_mean_ns'])} -> "
            f"{_fmt(kernel['candidate_mean_ns'])} ns (x{_fmt(kernel['mean_ns_ratio'])})"
        )
    for metric in comparison["metrics"]:
        if metric["reason"]:
            continue
        lines.append(
            f"  {metric['kernel']} {metric['logical'] or metric['metric']}: "
            f"{_fmt(metric['base'])} -> {_fmt(metric['candidate'])}"
        )
    lines.append(f"note: {comparison['note']}")
    return lines
