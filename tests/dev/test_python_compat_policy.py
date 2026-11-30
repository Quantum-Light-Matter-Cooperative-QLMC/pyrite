"""Compatibility sampling stays separate from primary ownership and fails closed."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from pyrite.devtools import test_suites as suites
from tests.helpers import python_compat

ROOT = Path(__file__).resolve().parents[2]


def test_compatibility_inventory_has_real_unique_functions():
    nodes = suites.compatibility_nodes(python_next=True)
    assert len(nodes) == len(set(nodes))
    assert set(suites.compatibility_nodes(kernels_only=True)) < set(nodes)
    assert all(suites.COMPATIBILITY_ANCHORS.values())
    for selector in nodes:
        path, name = selector.split("::")
        tree = ast.parse((ROOT / "tests" / path).read_text(encoding="utf-8"))
        assert any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body), (
            selector
        )
    selected = {
        path.relative_to(ROOT / "tests").as_posix()
        for path in suites.test_files_for_suite("python-compat")
    }
    assert selected == {node.split("::")[0] for node in nodes}
    assert set(suites.SAMPLED_TEST_SUITES).isdisjoint(suites.PRIMARY_TEST_SUITE_NAMES)


def test_parameterized_anchor_receives_both_markers():
    marks = []
    node = suites.compatibility_nodes(kernels_only=True)[0]
    item = SimpleNamespace(nodeid=f"tests/{node}[case]", add_marker=marks.append)
    python_compat.mark_compatibility_tests([item])
    assert [mark.name for mark in marks] == ["python_compat", "kernel_smoke"]


def test_required_collection_fails_on_missing_anchor(monkeypatch):
    monkeypatch.setenv("PYRITE_REQUIRE_COMPAT", "1")
    monkeypatch.setattr(python_compat, "_expected", lambda: {"test_example.py::test_anchor"})
    config = SimpleNamespace(getoption=lambda *args: 0)
    session = SimpleNamespace(config=config, items=[])
    with pytest.raises(pytest.UsageError, match="missing required Python compatibility anchors"):
        python_compat.pytest_collection_finish(session)
    session.items.append(SimpleNamespace(nodeid="tests/test_example.py::test_anchor[param]"))
    python_compat.pytest_collection_finish(session)


def test_required_skip_becomes_failure(monkeypatch):
    monkeypatch.setenv("PYRITE_REQUIRE_COMPAT", "1")
    node = suites.compatibility_nodes()[0]
    item = SimpleNamespace(nodeid=f"tests/{node}")
    report = SimpleNamespace(skipped=True, outcome="skipped", longrepr="missing native dependency")
    hook = python_compat.pytest_runtest_makereport(item, None)
    next(hook)
    with pytest.raises(StopIteration):
        hook.send(report)
    assert report.outcome == "failed"
    assert "missing native dependency" in report.longrepr


def test_workflow_keeps_supported_and_experimental_contracts_separate():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    assert not jobs["python-compat"].get("continue-on-error", False)
    assert jobs["python-next"]["continue-on-error"] is True
    assert "if" not in jobs["python-next"]
    assert jobs["python-compat"]["steps"][-1]["with"]["environment"] == "py314"
    assert jobs["python-next"]["steps"][-1]["with"]["environment"] == "py315"
    changes = jobs["changes"]["steps"]
    filters = yaml.safe_load(
        next(step["with"]["filters"] for step in changes if step.get("id") == "filter")
    )
    assert {"pixi.lock", "pyproject.toml", ".github/py315-build-constraints.txt"} <= set(
        filters["dependencies"]
    )
    policy = next(step for step in changes if step.get("id") == "policy")["env"]["FULL_MATRIX"]
    assert all(
        event in policy for event in ("schedule", "workflow_dispatch", "dependencies != 'false'")
    )
