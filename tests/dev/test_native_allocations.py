"""The opt-in recorder must never overwrite a previous test's evidence."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.helpers import native_allocations


def test_capture_requires_one_test_and_a_fresh_path(tmp_path):
    path = tmp_path / "capture.bin"
    session = SimpleNamespace(items=[], config=SimpleNamespace(getoption=lambda _: path))
    for size in (0, 2):
        session.items = list(range(size))
        with pytest.raises(pytest.UsageError, match="exactly one"):
            native_allocations.pytest_collection_finish(session)
    session.items = [0]
    native_allocations.pytest_collection_finish(session)
    path.write_bytes(b"earlier capture")
    with pytest.raises(pytest.UsageError, match="already exists"):
        native_allocations.pytest_collection_finish(session)
    assert path.read_bytes() == b"earlier capture"


def test_native_capture_records_the_selected_test(tmp_path):
    memray = pytest.importorskip("memray")
    path = tmp_path / "capture.bin"
    case = "test_default_coherent_step_resolves_a_straight_track_half_maximum"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pyrite._dev",
            "test",
            "-p",
            "no:xdist",
            "-p",
            "tests.helpers.native_allocations",
            "--memray-output",
            str(path),
            f"tests/energy-grid/test_coherent_windowed_line_grid.py::{case}",
        ],
        check=True,
    )
    with memray.FileReader(path) as reader:
        assert reader.metadata.has_native_traces
        assert reader.metadata.peak_memory > 0
        peak = list(reader.get_high_watermark_allocation_records())
        assert any(name == case for a in peak for name, _, _ in a.stack_trace())
        assert any(
            "/src/pyrite/" in filename and a.native_stack_trace()
            for a in peak
            for _, filename, _ in a.stack_trace()
        )
