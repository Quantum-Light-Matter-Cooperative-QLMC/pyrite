"""PR complexity review compares committed sources, never gates on scores."""

import subprocess

import pytest

from pyrite.devtools import cognitive_diff
from pyrite.devtools.complexity import ComplexityToolError

PATH = "src/pyrite/sample.py"


def _row(name, score, *, path=PATH, line=1, stability="unique", status="matched"):
    return {
        "path": path,
        "name": name,
        "line_start": line,
        "cognitive": score,
        "identity": {"path": path, "name": name} if status == "matched" else None,
        "identity_stability": stability,
        "match_status": status,
    }


def _report(*rows, nested=(), failures=(), version="9.0.0"):
    return {
        "schema": 2,
        "version": version,
        "per_routine": list(rows),
        "failures": list(failures),
        "coverage": {"unmatched_radon_details": list(nested)},
    }


def test_hotspot_changes_only():
    before = _report(
        _row("grow", 30),
        _row("shrink", 40),
        _row("gone", 45),
        _row("same", 50),
        _row("small", 20),
    )
    after = _report(
        _row("grow", 31),
        _row("shrink", 30),
        _row("new", 31),
        _row("same", 50, line=99),
        _row("small", 30),
    )
    changes = cognitive_diff.compare_reports(before, after)
    assert {row["name"]: row["category"] for row in changes["changes"]} == {
        "grow": "worsened",
        "shrink": "improved",
        "new": "new",
        "gone": "removed",
    }


def test_ordinal_transitions_are_not_score_deltas():
    before = _report(_row("prop", 50))
    after = _report(_row("prop", 1, stability="ordinal"), _row("prop#2", 60, stability="ordinal"))
    assert cognitive_diff.compare_reports(before, after)["counts"] == {"ordinal_review": 2}
    assert cognitive_diff.compare_reports(after, before)["counts"] == {"ordinal_review": 2}


def test_scope_transition_is_not_a_removal():
    before = _report(_row("outer.inner", 45))
    after = _report(nested=({"path": PATH, "name": "outer.inner", "reason": "nested_in_matched"},))
    assert cognitive_diff.compare_reports(before, after)["counts"] == {"scope_review": 1}
    assert cognitive_diff.compare_reports(after, before)["counts"] == {"scope_review": 1}


def test_conflict_quarantines_only_affected_file():
    other = "src/pyrite/other.py"
    before = _report(_row("old", 40), _row("other", 32, path=other))
    after = _report(_row("unknown", 99, status="duplicate_claim"), _row("other", 40, path=other))
    report = cognitive_diff.compare_reports(before, after)
    assert report["counts"] == {"worsened": 1}
    assert report["status"] == "partial"
    assert set(report["coverage_warnings"]) == {PATH}


def test_unexplained_nested_record_quarantines_file():
    before = _report(_row("old", 40))
    after = _report(nested=({"path": PATH, "name": "old", "reason": "unexplained"},))
    report = cognitive_diff.compare_reports(before, after)
    assert not report["changes"]
    assert report["status"] == "partial"
    assert set(report["coverage_warnings"]) == {PATH}


def test_version_mismatch_refuses_comparison():
    with pytest.raises(ComplexityToolError, match="versions differ"):
        cognitive_diff.compare_reports(_report(), _report(version="10.0.0"))


def test_failed_scan_refuses_comparison():
    with pytest.raises(ComplexityToolError, match="incomplete"):
        cognitive_diff.compare_reports(_report(), _report(failures=("parse error",)))


def test_duplicate_identity_refuses_comparison():
    with pytest.raises(ComplexityToolError, match="duplicate matched identity"):
        cognitive_diff.compare_reports(_report(_row("f", 1), _row("f", 40)), _report())


def test_schema_mismatch_refuses_comparison():
    before = _report()
    before["schema"] = 1
    with pytest.raises(ComplexityToolError, match="unsupported cognitive report schema"):
        cognitive_diff.compare_reports(before, _report())


def _git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root).decode().strip()


def _commit(root, message):
    _git(root, "add", "src")
    _git(root, "commit", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def _write(root, path, source):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(source, encoding="utf-8")


def test_git_merge_base_and_changed_blobs(tmp_path):
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.name", "Fixture")
    _git(tmp_path, "config", "user.email", "fixture@example.invalid")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    _git(tmp_path, "config", "core.hooksPath", str(tmp_path / "no-hooks"))
    _write(tmp_path, PATH, "def f():\n    return 1\n")
    _write(tmp_path, "src/pyrite/unchanged.py", "def same():\n    return 0\n")
    _write(tmp_path, "src/pyrite/deleted.py", "def gone():\n    return 0\n")
    base = _commit(tmp_path, "base")
    _git(tmp_path, "switch", "-c", "topic")
    _write(tmp_path, PATH, "def f(x):\n" + "    if x:\n        pass\n" * 31)
    _write(tmp_path, "src/pyrite/new.py", "def new():\n    return 0\n")
    (tmp_path / "src/pyrite/deleted.py").unlink()
    head = _commit(tmp_path, "topic")
    _git(tmp_path, "switch", "main")
    _write(tmp_path, "src/pyrite/base_only.py", "def base_only():\n    return 0\n")
    _commit(tmp_path, "target advanced")
    _write(tmp_path, PATH, "not valid Python at all!")
    report = cognitive_diff.analyze_diff(tmp_path, "main", head)
    assert report["merge_base"] == base
    assert report["head"] == head
    assert report["changed_files"] == ["src/pyrite/deleted.py", "src/pyrite/new.py", PATH]
    assert report["counts"] == {"worsened": 1}
    assert report["changes"][0]["before"] == 0
    assert report["changes"][0]["after"] == 31
    assert not report["coverage_warnings"]
    assert (tmp_path / PATH).read_text(encoding="utf-8") == "not valid Python at all!"
    assert "Worsened (1)" in cognitive_diff.render_markdown(report)
