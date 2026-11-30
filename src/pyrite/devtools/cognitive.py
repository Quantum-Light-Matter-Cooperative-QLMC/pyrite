"""Informational Complexipy reporting; never part of the Radon ratchet."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pyrite.devtools.complexity import ComplexityToolError

if TYPE_CHECKING:
    from complexipy import CodeComplexity, FunctionComplexity, RefactorPlan

    from pyrite.devtools.complexity import Routine, Scan

COGNITIVE_THRESHOLDS = (15, 20, 30, 50, 100)
COGNITIVE_REPORT_SCHEMA = 2
_ACCOUNTING = {
    "radon": "One score per definition, including nested definitions.",
    "complexipy": "Nested functions can contribute to the enclosing score.",
    "matching": "Matched locations can represent different routine scopes.",
}


def _complexipy_api() -> Callable[..., CodeComplexity]:
    try:
        from complexipy import code_complexity
    except ImportError as exc:
        raise ComplexityToolError(
            "complexipy is not installed; restore the lint dependency group with `pixi install`"
        ) from exc
    return code_complexity


def _qualified_name(routine: Routine) -> str:
    return routine.name.split("#", 1)[0]


def _match_candidates(function: FunctionComplexity, candidates: list[Routine]) -> list[Routine]:
    """Require lexical qualification as well as containment in the analyzer range."""
    qualified = function.name.replace("::", ".")
    return [
        routine
        for routine in candidates
        if function.line_start <= routine.lineno <= function.line_end
        and _qualified_name(routine) == qualified
    ]


def _ordinal_identity(name: str, repeated: set[str]) -> bool:
    """An occurrence suffix or a repeated enclosing def is order-dependent."""
    parts = name.split(".")
    return any(".".join(parts[:i]) in repeated for i in range(1, len(parts) + 1))


def _file_rows(
    path: str, functions: list[FunctionComplexity], candidates: list[Routine]
) -> list[dict[str, Any]]:
    """Resolve one-to-one matches; never silently select among competing claims."""
    matches = [_match_candidates(function, candidates) for function in functions]
    claims = Counter(routine.name for group in matches for routine in group)
    repeated = {
        name for name, count in Counter(map(_qualified_name, candidates)).items() if count > 1
    }
    return [
        _function_row(path, function, group, claims, repeated)
        for function, group in zip(functions, matches, strict=True)
    ]


def _function_row(
    path: str,
    function: FunctionComplexity,
    candidates: list[Routine],
    claims: Counter[str],
    repeated: set[str],
) -> dict[str, Any]:
    routine = None
    if not candidates:
        status = "no_candidate"
    elif len(candidates) > 1:
        status = "ambiguous_candidates"
    elif claims[candidates[0].name] > 1:
        status = "duplicate_claim"
    else:
        status = "matched"
        routine = candidates[0]
    stability = None
    if routine is not None:
        stability = "ordinal" if _ordinal_identity(_qualified_name(routine), repeated) else "unique"
    return {
        "path": path,
        "name": function.name,
        "line_start": function.line_start,
        "line_end": function.line_end,
        "cognitive": function.complexity,
        "radon_match": None if routine is None else routine.name,
        "cc": None if routine is None else routine.cc,
        "identity": None if routine is None else {"path": path, "name": routine.name},
        "identity_stability": stability,
        "match_status": status,
        "match_candidates": [candidate.name for candidate in candidates],
    }


def _enclosing_match(routine: Routine, rows: list[dict[str, Any]]) -> str | None:
    """Find the nearest matched lexical ancestor, not merely an overlapping range."""
    name = _qualified_name(routine)
    parents = [
        row
        for row in rows
        if row["radon_match"] is not None
        and name.startswith(row["radon_match"].split("#", 1)[0] + ".")
        and row["line_start"] <= routine.lineno <= row["line_end"]
    ]
    if not parents:
        return None
    nearest = max(parents, key=lambda row: row["line_start"])
    return nearest["radon_match"]


def _coverage(
    by_path: dict[str, list[Routine]], rows: list[dict[str, Any]], failed_paths: set[str]
) -> dict[str, Any]:
    """Explain missing independent records without assigning nested cognitive scores."""
    rows_by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_path[row["path"]].append(row)
    details = []
    for path, routines in sorted(by_path.items()):
        file_rows = rows_by_path[path]
        matched = {row["radon_match"] for row in file_rows}
        for routine in routines:
            if routine.name not in matched:
                details.append(_unmatched_record(routine, file_rows, path in failed_paths))
    return {
        "match_status_counts": dict(sorted(Counter(row["match_status"] for row in rows).items())),
        "identity_stability_counts": dict(
            sorted(
                Counter(
                    row["identity_stability"] for row in rows if row["identity"] is not None
                ).items()
            )
        ),
        "unmatched_radon_counts": dict(sorted(Counter(row["reason"] for row in details).items())),
        "unmatched_radon_details": details,
    }


def _unmatched_record(routine: Routine, rows: list[dict[str, Any]], failed: bool) -> dict[str, Any]:
    parent = _enclosing_match(routine, rows)
    if failed:
        reason = "scan_failed"
    elif any(routine.name in row["match_candidates"] for row in rows):
        reason = "match_conflict"
    elif parent is not None:
        reason = "nested_in_matched"
    else:
        reason = "unexplained"
    return {
        "path": routine.path,
        "name": routine.name,
        "lineno": routine.lineno,
        "col": routine.col,
        "cc": routine.cc,
        "reason": reason,
        "enclosing_radon_match": parent,
    }


def _plan_record(plan: RefactorPlan) -> dict[str, Any]:
    return {
        "rule_id": plan.rule_id,
        "title": plan.title,
        "line_start": plan.line_start,
        "line_end": plan.line_end,
        "estimated_reduction": plan.estimated_reduction,
        "reduction_is_measured": plan.reduction_is_measured,
        "description": plan.description,
        "doc_url": plan.doc_url,
    }


def build_cognitive_report(
    root: Path, current: Scan, *, top: int, suggest: bool = False
) -> dict[str, Any]:
    """Scan exactly the successfully parsed Radon files, ignoring inline suppressions."""
    analyze = _complexipy_api()
    by_path: dict[str, list[Routine]] = defaultdict(list)
    for routine in current.routines:
        by_path[routine.path].append(routine)
    rows: list[dict[str, Any]] = []
    failures = []
    failed_paths: set[str] = set()
    for path in sorted(current.module_lines):
        try:
            result = analyze(
                (root / path).read_text(encoding="utf-8"), no_ignore=True, with_plans=False
            )
        except (OSError, ValueError) as exc:
            failures.append(f"{path}: {exc}")
            failed_paths.add(path)
            continue
        rows.extend(_file_rows(path, list(result.functions), by_path[path]))
    coverage = _coverage(by_path, rows, failed_paths)
    matched_count = sum(row["identity"] is not None for row in rows)
    rows.sort(key=lambda row: (row["path"], row["line_start"], row["name"]))
    ranked = sorted(rows, key=lambda row: (-row["cognitive"], row["path"], row["line_start"]))
    hotspots = [row for row in ranked if row["cognitive"] > 15][:top]
    if suggest:
        failures.extend(_add_suggestions(root, hotspots, analyze))
    scores = [row["cognitive"] for row in rows]
    return {
        "schema": COGNITIVE_REPORT_SCHEMA,
        "version": version("complexipy"),
        "accounting": dict(_ACCOUNTING),
        "routines": len(rows),
        "mean": round(sum(scores) / len(scores), 2) if scores else 0.0,
        "above": {str(n): sum(score > n for score in scores) for n in COGNITIVE_THRESHOLDS},
        "matched_radon": matched_count,
        "unmatched_radon": len(current.routines) - matched_count,
        "unmatched_cognitive": sum(row["radon_match"] is None for row in rows),
        "coverage": coverage,
        "hotspots": hotspots,
        "per_routine": rows,
        "failures": failures,
    }


def _add_suggestions(
    root: Path, hotspots: list[dict[str, Any]], analyze: Callable[..., CodeComplexity]
) -> list[str]:
    """Compute plans only for files containing displayed hotspots; never apply them."""
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in hotspots:
        by_path[row["path"]].append(row)
    failures = []
    for path, rows in by_path.items():
        try:
            result = analyze(
                (root / path).read_text(encoding="utf-8"), no_ignore=True, with_plans=True
            )
        except (OSError, ValueError) as exc:
            failures.append(f"{path} (suggestions): {exc}")
            continue
        functions: dict[tuple[str, int, int], list[FunctionComplexity]] = defaultdict(list)
        for function in result.functions:
            functions[(function.name, function.line_start, function.line_end)].append(function)
        for row in rows:
            candidates = functions.get((row["name"], row["line_start"], row["line_end"]), [])
            if len(candidates) != 1:
                failures.append(f"{path}:{row['line_start']}: suggestion identity changed")
                continue
            row["suggestions"] = [_plan_record(plan) for plan in candidates[0].refactor_plans]
    return failures


def _counts_text(counts: dict[str, int]) -> str:
    return " ".join(f"{name}={count}" for name, count in counts.items()) or "none"


def render_cognitive(report: dict[str, Any]) -> str:
    lines = [
        f"Cognitive complexity (informational; complexipy {report['version']}): "
        f"{report['routines']} routines, mean {report['mean']}",
        "Above thresholds: " + " ".join(f">{n}: {v}" for n, v in report["above"].items()),
        f"Matched Radon locations: {report['matched_radon']}; "
        f"unmatched Radon: {report['unmatched_radon']}; "
        f"unmatched Complexipy: {report['unmatched_cognitive']}",
        f"Radon: {report['accounting']['radon']}",
        f"Complexipy: {report['accounting']['complexipy']} {report['accounting']['matching']}",
        "Match status: " + _counts_text(report["coverage"]["match_status_counts"]),
        "Identity stability: " + _counts_text(report["coverage"]["identity_stability_counts"]),
        "Unmatched Radon reasons: " + _counts_text(report["coverage"]["unmatched_radon_counts"]),
        "Top cognitive hotspots (>15):",
    ]
    for row in report["hotspots"]:
        cc = "Radon location unmatched" if row["cc"] is None else f"matched Radon CC {row['cc']}"
        lines.append(
            f"  {row['path']}:{row['line_start']} {row['name']} cognitive {row['cognitive']} / {cc}"
        )
        for plan in row.get("suggestions", []):
            lines.append(f"    {plan['rule_id']} line {plan['line_start']}: {plan['title']}")
    if not report["hotspots"]:
        lines.append("  none")
    lines.extend(f"  cognitive scan failure: {failure}" for failure in report["failures"])
    return "\n".join(lines)
