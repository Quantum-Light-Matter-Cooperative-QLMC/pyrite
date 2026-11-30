"""Select existing compatibility anchors; make the required CI lane fail closed."""

import os
import sys

import pytest

from pyrite.devtools.test_suites import compatibility_nodes


def _required() -> bool:
    return os.environ.get("PYRITE_REQUIRE_COMPAT") == "1"


def _node(item: pytest.Item) -> str:
    # Parameterized cases all belong to their owning function.
    return item.nodeid.split("[", 1)[0].removeprefix("tests/")


def _expected() -> set[str]:
    return set(compatibility_nodes(python_next=sys.version_info >= (3, 15)))


def mark_compatibility_tests(items: list[pytest.Item]) -> None:
    expected = _expected()
    kernels = set(compatibility_nodes(kernels_only=True))
    for item in items:
        node = _node(item)
        if node in expected:
            item.add_marker(pytest.mark.python_compat)
        if node in kernels:
            item.add_marker(pytest.mark.kernel_smoke)


def pytest_collection_finish(session: pytest.Session) -> None:
    """On every collecting worker, reject missing/deselected required functions."""
    if not _required():
        return
    # The xdist controller does not collect; workers do. Local serial runs do too.
    if not hasattr(session.config, "workerinput") and session.config.getoption("numprocesses", 0):
        return
    selected = {_node(item) for item in session.items}
    if missing := sorted(_expected() - selected):
        raise pytest.UsageError(
            "missing required Python compatibility anchors: " + ", ".join(missing)
        )


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    """Reject skips/xfails for required anchors without affecting primary suites."""
    report = yield
    if _required() and _node(item) in _expected() and report.skipped:
        reason = str(report.longrepr)
        report.outcome = "failed"
        report.longrepr = f"Required Python compatibility anchor skipped: {item.nodeid}: {reason}"
        if hasattr(report, "wasxfail"):
            del report.wasxfail
    return report
