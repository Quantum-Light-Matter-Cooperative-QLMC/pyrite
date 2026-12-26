"""Headless Scalene launcher and call-only pytest plugin for the scalene-test task."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from pyrite.devtools import repo_root


def pytest_collection_finish(session):
    if len(session.items) != 1:
        raise pytest.UsageError("scalene-test requires exactly one selected test")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """A test can skip or xfail after collecting real samples."""
    report = yield
    if report.skipped:
        report.outcome = "failed"
        report.longrepr = (
            f"scalene-test requires a passing case. {item.nodeid} skipped {report.longrepr}"
        )
        if hasattr(report, "wasxfail"):
            del report.wasxfail
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Start after fixture setup, stop even if the test raises."""
    from scalene import scalene_profiler

    scalene_profiler.start()
    try:
        return (yield)
    finally:
        scalene_profiler.stop()


def _capture(node, report):
    # The profiler must start the interpreter that runs the test. Wrapping
    # pyrite-dev test itself would profile the parent waiting for its child.
    # In Scalene 2.4, stack collection suppressed even known large copies in
    # the Linux pilot. Request CPU + memory explicitly to exclude GPU sampling.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scalene",
            "run",
            "--off",
            "--memory",
            "--no-async",
            "--no-stacks",
            "--program-path",
            "src/pyrite",
            "--profile-only",
            "/src/pyrite/",
            "-o",
            str(report),
            "-m",
            "pytest",
            "---",
            "-p",
            "no:xdist",
            "-p",
            "tests.helpers.scalene_profile",
            "--durations=0",
            node,
        ],
        cwd=repo_root(),
        stderr=subprocess.PIPE,
        text=True,
    )
    # Scalene's viewer instructions refer to the temporary staging file.
    for line in result.stderr.splitlines():
        if not (
            line.endswith(str(report))
            and line.lstrip().startswith(("Scalene: profile saved", "To view in"))
        ):
            print(line, file=sys.stderr)
    result.check_returncode()


def _has_samples(report):
    return report.get("memory") and any(
        row.get("n_cpu_percent_python", 0) + row.get("n_cpu_percent_c", 0) > 0
        and "n_copy_mb_s" in row
        for filename, data in report.get("files", {}).items()
        if "/src/pyrite/" in filename
        for row in data["lines"]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scalene-test", description=__doc__)
    parser.add_argument("--scalene-output", required=True, type=Path, metavar="FILE")
    parser.add_argument("node", metavar="NODE_ID", help="one fully specified CPU test")
    args = parser.parse_args(argv)
    if "::" not in args.node:
        parser.error("choose a single test node, e.g. tests/path/test_file.py::test_name")
    path = args.scalene_output.absolute()
    if path.exists() or path.is_symlink():
        parser.error(f"Scalene output already exists: {path}")
    if not path.parent.is_dir():
        parser.error(f"create the Scalene output directory first: {path.parent}")
    with TemporaryDirectory(dir=path.parent) as tmp:
        report = Path(tmp) / "profile.json"
        try:
            _capture(args.node, report)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(exc.returncode) from exc
        if not report.is_file() or not _has_samples(json.loads(report.read_bytes())):
            parser.error("no PyRITE samples recorded. Choose a longer CPU test.")
        # Publish only a successful run. A concurrent writer wins without loss.
        try:
            path.hardlink_to(report)
        except FileExistsError:
            parser.error(f"Scalene output already exists: {path}")
    print(f"Scalene profile saved to {path}")


if __name__ == "__main__":
    main()
