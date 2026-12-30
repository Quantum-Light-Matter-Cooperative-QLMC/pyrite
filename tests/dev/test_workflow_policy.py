"""Regression checks for CI coverage and release ordering."""

import ast
import json
import re
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_ferrite_macos_requires_manual_opt_in():
    workflow = _workflow("ferrite.yml")
    # PyYAML also reads an unquoted 'on' as True.
    events = workflow.get("on") or workflow[True]
    assert {"pull_request", "push"} <= events.keys()
    inputs = events["workflow_dispatch"]["inputs"]
    assert inputs["macos"]["type"] == "boolean"
    assert inputs["macos"]["default"] is False
    assert inputs["qualify_cxr"]["default"] is False

    native = workflow["jobs"]["native"]
    assert native["runs-on"] == "${{ matrix.os }}"
    matrix = native["strategy"]["matrix"]
    assert set(matrix) == {"include"}
    # Check both choices before scheduling, so a skipped step cannot queue a Mac.
    expression = " ".join(matrix["include"].split())
    assert "github.event_name == 'workflow_dispatch' && inputs.macos &&" in expression
    optional, automatic = [json.loads(value) for value in re.findall(r"'(\[.*?\])'", expression)]
    linux = {"os": "ubuntu-latest", "arch": "x86_64", "environment": "default"}
    assert automatic == [linux]
    assert optional == [linux, {"os": "macos-15", "arch": "arm64", "environment": "py314"}]


def test_fast_quickstart_is_scoped_to_the_pr_smoke_step():
    ci = _workflow("ci.yml")
    smoke = ci["jobs"]["runtime-smoke"]
    command = "pixi run --locked -e runtime-cpu quickstart"
    (step,) = [s for s in smoke["steps"] if s.get("run") == command]
    assert step["env"]["PYRITE_MATH"] == (
        "${{ github.event_name == 'pull_request' && 'fast' || 'reproducible' }}"
    )
    for scope in (ci, smoke, *smoke["steps"]):
        if scope is not step:
            assert "PYRITE_MATH" not in scope.get("env", {})
    for name in ("focused", "quantum", "numba-online"):
        job = ci["jobs"][name]
        for scope in (ci, job, *job["steps"]):
            assert scope.get("env", {}).get("PYRITE_TEST_MATH", "reproducible") == "reproducible"


def test_quantum_filter_covers_direct_imports_and_build_inputs():
    changes = _workflow("ci.yml")["jobs"]["changes"]
    filters = next(
        step["with"]["filters"] for step in changes["steps"] if step.get("id") == "filter"
    )
    patterns = yaml.safe_load(filters)["quantum"]
    required = {
        "src/pyrite/quantum/__init__.py",
        "src/pyrite/montecarlo/runner/axial.py",
        "src/pyrite/devtools/test_suites.py",
        "src/pyrite/devtools/suite_inventory.py",
        "pyproject.toml",
        "pixi.lock",
        ".github/actions/setup-pyrite/action.yml",
    }
    for file in (ROOT / "tests/montecarlo/quantum").rglob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
                names.extend(f"{node.module}.{alias.name}" for alias in node.names)
            for name in names:
                if name == "pyrite" or name.startswith("pyrite."):
                    path = ROOT / "src" / name.replace(".", "/")
                    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
                        if candidate.is_file():
                            required.add(candidate.relative_to(ROOT).as_posix())
    missing = sorted(path for path in required if not any(fnmatchcase(path, p) for p in patterns))
    assert not missing


def test_release_publication_depends_on_verified_build():
    jobs = _workflow("release.yml")["jobs"]
    assert "needs" not in jobs["build"]
    assert jobs["release"]["needs"] == "build"
    assert set(jobs["publish"]["needs"]) == {"build", "release"}
    steps = [step.get("name") for step in jobs["build"]["steps"]]
    assert steps.index("Audit distribution contents") < steps.index("Upload distributions")
    assert steps.index("Clean-install smoke of the built wheel and sdist") < steps.index(
        "Upload distributions"
    )
    for job in (jobs["publish"], jobs["release"], _workflow("ci.yml")["jobs"]["format"]):
        for step in job["steps"]:
            action = step.get("uses", "")
            if action and not action.startswith("./"):
                ref = action.rsplit("@", 1)[-1]
                assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref)
