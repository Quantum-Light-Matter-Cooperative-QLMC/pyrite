"""Advisory merge-base cognitive complexity comparison for committed source."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from html import escape
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from pyrite.devtools.cognitive import COGNITIVE_REPORT_SCHEMA, build_cognitive_report
from pyrite.devtools.complexity import (
    EXCLUDED_PARTS,
    SCOPES,
    ComplexityToolError,
    radon_modules,
    scan,
)

THRESHOLD = 30


def _git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=root)


def _commit(root: Path, ref: str) -> str:
    raw = _git(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    return raw.decode().strip()


def _source_path(path: str) -> bool:
    scope = PurePosixPath(SCOPES["src"].as_posix())
    relative = PurePosixPath(path)
    return (
        relative.is_relative_to(scope)
        and relative.suffix == ".py"
        and not EXCLUDED_PARTS.intersection(relative.parts)
        and ".." not in relative.parts
    )


def _tree(root: Path, commit: str) -> dict[str, tuple[str, str]]:
    """Inventory Git objects, without importing or checking out either revision."""
    entries = {}
    for record in _git(root, "ls-tree", "-r", "-z", commit, "--", "src/pyrite").split(b"\0"):
        if not record:
            continue
        header, raw_path = record.split(b"\t", 1)
        path = raw_path.decode("utf-8")
        if _source_path(path):
            mode, _, oid = header.decode("ascii").split()
            entries[path] = (mode, oid)
    return entries


def _changed_paths(
    before: dict[str, tuple[str, str]], after: dict[str, tuple[str, str]]
) -> list[str]:
    # Identical Git entries need no analyzer invocation.
    return sorted(
        path for path in before.keys() | after.keys() if before.get(path) != after.get(path)
    )


def _snapshot(
    root: Path, dest: Path, tree: dict[str, tuple[str, str]], paths: list[str]
) -> dict[str, Any]:
    (dest / SCOPES["src"]).mkdir(parents=True)
    for path in paths:
        entry = tree.get(path)
        if entry is None:
            continue
        mode, oid = entry
        if mode not in {"100644", "100755"}:
            raise ComplexityToolError(f"unsupported source Git object: {path} ({mode})")
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_git(root, "cat-file", "blob", oid))
    current = scan(dest, maintainability=False)
    if current.failures:
        details = "; ".join(f"{f.path}: {f.message}" for f in current.failures)
        raise ComplexityToolError(f"Radon scan incomplete: {details}")
    report = build_cognitive_report(dest, current, top=0)
    if report["failures"]:
        raise ComplexityToolError("Complexipy scan incomplete: " + "; ".join(report["failures"]))
    return report


def _by_file(report: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in report["per_routine"]:
        groups[row["path"]].append(row)
    return groups


def _coverage_issues(report: dict[str, Any]) -> dict[str, list[str]]:
    issues: dict[str, list[str]] = defaultdict(list)
    for row in report["per_routine"]:
        if row["match_status"] != "matched" or row["identity"] is None:
            issues[row["path"]].append(f"{row['name']}: {row['match_status']}")
    for row in report["coverage"]["unmatched_radon_details"]:
        if row["reason"] != "nested_in_matched":
            issues[row["path"]].append(f"{row['name']}: {row['reason']}")
    return issues


def _nested_identities(report: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        (row["path"], row["name"])
        for row in report["coverage"]["unmatched_radon_details"]
        if row["reason"] == "nested_in_matched"
    }


def _index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed = {}
    for row in rows:
        name = row["identity"]["name"]
        if name in indexed:
            raise ComplexityToolError(f"duplicate matched identity: {row['path']}:{name}")
        indexed[name] = row
    return indexed


def _ordinal_groups(rows: list[dict[str, Any]]) -> set[str]:
    return {
        row["identity"]["name"].split("#", 1)[0]
        for row in rows
        if row["identity_stability"] == "ordinal"
    }


def _score(row: dict[str, Any] | None) -> int | None:
    return None if row is None else row["cognitive"]


def _category(before: int | None, after: int | None, threshold: int) -> str | None:
    if before is None:
        return "new" if after is not None and after > threshold else None
    if after is None:
        return "removed" if before > threshold else None
    if after > before and after > threshold:
        return "worsened"
    if after < before and before > threshold:
        return "improved"
    return None


def _location(row: dict[str, Any] | None) -> int | None:
    return None if row is None else row["line_start"]


def _file_changes(
    path: str,
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    nested: set[tuple[str, str]],
    threshold: int,
) -> list[dict[str, Any]]:
    left, right = _index(before), _index(after)
    ordinal = _ordinal_groups(before) | _ordinal_groups(after)
    changes = []
    for name in sorted(left.keys() | right.keys()):
        old, new = left.get(name), right.get(name)
        a, b = _score(old), _score(new)
        if name.split("#", 1)[0] in ordinal:
            category = "ordinal_review"
        elif (old is None or new is None) and (path, name) in nested:
            category = "scope_review"
        else:
            category = _category(a, b, threshold)
        if category is not None:
            changes.append(
                {
                    "path": path,
                    "name": name,
                    "category": category,
                    "before": a,
                    "after": b,
                    "before_line": _location(old),
                    "after_line": _location(new),
                }
            )
    return changes


def compare_reports(
    before: dict[str, Any], after: dict[str, Any], *, threshold: int = THRESHOLD
) -> dict[str, Any]:
    """Compare only unambiguous stable identities; quarantine incomplete files."""
    for report in (before, after):
        if report["schema"] != COGNITIVE_REPORT_SCHEMA:
            raise ComplexityToolError("unsupported cognitive report schema")
        if report["failures"]:
            raise ComplexityToolError("cannot compare incomplete cognitive scans")
    if before["version"] != after["version"]:
        raise ComplexityToolError("Complexipy versions differ; score comparison refused")
    left, right = _by_file(before), _by_file(after)
    left_issues, right_issues = _coverage_issues(before), _coverage_issues(after)
    nested = _nested_identities(before) | _nested_identities(after)
    changes = []
    warnings = {}
    for path in sorted(left.keys() | right.keys() | left_issues.keys() | right_issues.keys()):
        if path in left_issues or path in right_issues:
            warnings[path] = {
                "before": left_issues.get(path, []),
                "after": right_issues.get(path, []),
            }
            continue
        changes.extend(_file_changes(path, left[path], right[path], nested, threshold))
    return {
        "status": "partial" if warnings else "complete",
        "threshold": threshold,
        "complexipy": after["version"],
        "counts": dict(sorted(Counter(row["category"] for row in changes).items())),
        "changes": changes,
        "coverage_warnings": warnings,
    }


def analyze_diff(root: Path, base: str, head: str = "HEAD") -> dict[str, Any]:
    """Analyze changed blobs at the merge base and head using one analyzer version."""
    base_sha, head_sha = _commit(root, base), _commit(root, head)
    merge_base = _git(root, "merge-base", base_sha, head_sha).decode().strip()
    before, after = _tree(root, merge_base), _tree(root, head_sha)
    paths = _changed_paths(before, after)
    with TemporaryDirectory(prefix="pyrite-cognitive-diff-") as directory:
        dest = Path(directory)
        left = _snapshot(root, dest / "before", before, paths)
        right = _snapshot(root, dest / "after", after, paths)
    return {
        "merge_base": merge_base,
        "head": head_sha,
        "radon": radon_modules()[0],
        "changed_files": paths,
        **compare_reports(left, right),
    }


def _cell(value: Any) -> str:
    """Escape HTML and Markdown table separators in Git paths."""
    if value is None:
        return "—"
    return (
        escape(str(value))
        .replace("|", "&#124;")
        .replace("\n", " ")
        .replace("\r", " ")
        .replace("`", "&#96;")
        .replace("[", "&#91;")
        .replace("]", "&#93;")
        .replace("*", "&#42;")
        .replace("_", "&#95;")
    )


def render_markdown(report: dict[str, Any], *, limit: int = 30) -> str:
    lines = [
        "## Cognitive complexity review (advisory)",
        "",
        f"Merge base `{report['merge_base'][:12]}` → head `{report['head'][:12]}`; "
        f"Complexipy {report['complexipy']}, Radon {report['radon']}.",
        f"Changed Python files: {len(report['changed_files'])}. Threshold: >{report['threshold']}.",
        "No cognitive score changes block CI. Removed identities may represent moves or renames.",
        "",
    ]
    warnings = report["coverage_warnings"]
    if warnings:
        lines.append(
            f"**Partial comparison:** {len(warnings)} files excluded for matching/coverage issues."
        )
        lines.extend(f"- {_cell(path)}" for path in sorted(warnings)[:limit])
        lines.append("See the JSON report for matching and coverage diagnostics.")
        lines.append("")
    for category in ("new", "worsened", "improved", "removed", "ordinal_review", "scope_review"):
        rows = [row for row in report["changes"] if row["category"] == category]
        if not rows:
            continue
        rows.sort(
            key=lambda row: (-max(row["before"] or 0, row["after"] or 0), row["path"], row["name"])
        )
        lines.extend(
            [
                f"### {category.replace('_', ' ').title()} ({len(rows)})",
                "",
                "| File | Routine | Before | After |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for row in rows[:limit]:
            line = row["after_line"] or row["before_line"]
            lines.append(
                f"| {_cell(row['path'])}:{line} | {_cell(row['name'])} | "
                f"{_cell(row['before'])} | {_cell(row['after'])} |"
            )
        if len(rows) > limit:
            lines.extend(["", f"Showing {limit} of {len(rows)}; see the JSON report."])
        lines.append("")
    if not report["changes"] and not warnings:
        lines.append("No hotspot changes or identity-review items in changed files.")
    lines.append(
        "Ordinal and scope-review rows are not reliable score deltas; inspect them manually."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Target branch or commit (merge base)")
    parser.add_argument("--head", default="HEAD", help="Committed revision to compare")
    parser.add_argument(
        "--json", type=Path, dest="json_path", help="Write the full machine-readable delta"
    )
    args = parser.parse_args()
    try:
        root = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip())
        report = analyze_diff(root, args.base, args.head)
        if args.json_path is not None:
            args.json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(render_markdown(report), end="")
    except (ComplexityToolError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"## Cognitive complexity review (advisory)\n\nComparison unavailable: {_cell(exc)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
