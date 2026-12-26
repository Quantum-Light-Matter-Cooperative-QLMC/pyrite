"""Only a successful, sampled CPU test may publish a fresh Scalene report."""

import json
import subprocess
import sys
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from tests.helpers import scalene_profile


@pytest.mark.parametrize("size", [0, 2])
def test_only_one_selected_case_can_run(size):
    with pytest.raises(pytest.UsageError, match="exactly one"):
        scalene_profile.pytest_collection_finish(SimpleNamespace(items=[None] * size))


def test_existing_profile_is_preserved(tmp_path, monkeypatch):
    path = tmp_path / "existing.json"
    path.write_text("previous result")
    monkeypatch.setattr(scalene_profile, "_capture", lambda *_: pytest.fail("unexpected capture"))
    with pytest.raises(SystemExit) as exc:
        scalene_profile.main(["--scalene-output", str(path), "test.py::test_cpu"])
    assert exc.value.code == 2
    assert path.read_text() == "previous result"


def test_only_sampled_pyrite_cpu_lines_count():
    row = {"n_cpu_percent_python": 0, "n_cpu_percent_c": 0, "n_copy_mb_s": 0}
    data = {"lines": [row]}
    report = {"memory": True, "files": {"/checkout/src/pyrite/task.py": data}}
    assert not scalene_profile._has_samples(report)
    row["n_cpu_percent_c"] = 1
    assert scalene_profile._has_samples(report)
    assert not scalene_profile._has_samples({"memory": True, "files": {"test.py": data}})


@pytest.mark.parametrize("failed", [False, True])
def test_empty_or_failed_run_leaves_no_profile(tmp_path, monkeypatch, failed):
    def capture(node, report):
        # Scalene can write an empty object for a short or skipped case.
        report.write_text("{}")
        if failed:
            raise subprocess.CalledProcessError(1, "scalene")

    path = tmp_path / "result.json"
    monkeypatch.setattr(scalene_profile, "_capture", capture)
    with pytest.raises(SystemExit) as exc:
        scalene_profile.main(["--scalene-output", str(path), "test.py::test_cpu"])
    assert exc.value.code == (1 if failed else 2)
    assert not list(tmp_path.iterdir())


@pytest.mark.slow
@pytest.mark.skipif(find_spec("scalene") is None, reason="requires the scalene environment")
@pytest.mark.parametrize("outcome", ["pass", "skip", "xfail"])
def test_scalene_reports_cpu_and_copies_only_after_success(tmp_path, outcome):
    path = tmp_path / "profile.json"
    # Each call materializes 8 MiB in PyRITE's checkpoint encoder. Repeat well
    # beyond a copy sampling interval without requiring a large live array.
    workload = tmp_path / "test_array_copy.py"
    workload.write_text(
        """import numpy as np
import pytest
from pyrite.checkpoints._result_v2 import _content_key

@pytest.mark.parametrize("outcome", ["pass", "skip", "xfail"])
def test_copy(outcome):
    array = np.arange(2**20, dtype=np.float64)
    for _ in range(32):
        _content_key(array)
    if outcome == "skip":
        pytest.skip("skipped after sampling")
    if outcome == "xfail":
        pytest.xfail("expected failure after sampling")
"""
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.helpers.scalene_profile",
            "--scalene-output",
            str(path),
            f"{workload}::test_copy[{outcome}]",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if outcome != "pass":
        assert result.returncode == 1
        assert "requires a passing case" in result.stdout
        assert not path.exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(path.read_text())
    assert report["memory"] and not report["gpu"]
    rows = [
        line
        for filename, data in report["files"].items()
        if filename.endswith("/src/pyrite/checkpoints/_result_v2.py")
        for line in data["lines"]
    ]
    assert any(row["n_cpu_percent_python"] + row["n_cpu_percent_c"] > 0 for row in rows)
    assert any(row["n_copy_mb_s"] > 0 for row in rows)
