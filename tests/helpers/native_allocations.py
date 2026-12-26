"""Opt-in Memray recorder for a single CPU test, loaded by the memray-test task."""

from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--memray-output",
        type=Path,
        required=True,
        metavar="FILE",
        help="save native allocations during one test call to a new file",
    )


def pytest_collection_finish(session):
    if len(session.items) != 1:
        raise pytest.UsageError("memray-test requires exactly one selected test")
    path = session.config.getoption("memray_output")
    if path.exists():
        raise pytest.UsageError(f"Memray output already exists: {path}")
    if not path.parent.is_dir():
        raise pytest.UsageError(f"create the Memray output directory first: {path.parent}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Exclude collection, fixture setup and teardown from the allocation peak."""
    import memray

    with memray.Tracker(item.config.getoption("memray_output"), native_traces=True):
        return (yield)
