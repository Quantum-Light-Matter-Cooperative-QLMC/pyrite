"""Focused VTP encoding and atomic-publication contracts."""

import h5py
import numpy as np
import pytest

from pyrite.montecarlo import trajectory_export as export
from pyrite.montecarlo.trajectory_selection import TrajectorySelection


@pytest.fixture
def export_input(tmp_path, monkeypatch):
    # Isolate the exporter from artifact schema validation and physics while
    # using real on-disk datasets, including stored-to-transported row IDs.
    path = tmp_path / "rows.h5"
    with h5py.File(path, "w") as handle:
        rows = handle.create_group("transport")
        rows["r_mid"] = np.arange(15, dtype=np.float64).reshape(5, 3)
        rows["L_ang"] = np.arange(1, 6, dtype=np.float64)
        rows["v_hat"] = np.tile([0.0, 0.0, 1.0], (5, 1))
        rows["electron_id"] = np.array([0, 0, 1, 2, 2], dtype=np.int16)
        rows["E_start_keV"] = np.arange(5, dtype=np.float32)
        rows["vacuum_start_ang"] = np.zeros((3, 3))
        rows["vacuum_end_ang"] = np.eye(3)
        rows["vacuum_elec_id"] = np.array([0, 1, 2], dtype=np.int32)
        rows["vacuum_E_keV"] = np.arange(3, dtype=np.float32)
        handle["transport_order"] = np.array([2, 0, 4, 1, 3], dtype=np.int64)
    monkeypatch.setattr(export, "read_trajectory_header", lambda _: None)
    monkeypatch.setattr(export, "transport_view", lambda handle: handle["transport"])
    return path


@pytest.mark.parametrize("include_vacuum", [False, True])
@pytest.mark.parametrize("selected", [False, True])
def test_vtp_bytes_do_not_depend_on_block_size(
    export_input, tmp_path, monkeypatch, include_vacuum, selected
):
    selection = None
    if selected:
        selection = TrajectorySelection(
            path=export_input,
            ranges=((0, 2), (3, 5)),
            vacuum_ranges=((0, 1), (2, 3)),
            segments=4,
            histories=2,
            request={"histories": [0, 2]},
        )
    opts = dict(
        selection=selection,
        include_vacuum=include_vacuum,
        _rotation=np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
        _origin_ang=np.array([2.0, -3.0, 4.0]),
        _metadata={"label": "\u00b5m"},
    )
    small, large = tmp_path / "small.vtp", tmp_path / "large.vtp"
    monkeypatch.setattr(export, "_BLOCK_ROWS", 1)
    summary = export.export_segments_vtp(export_input, small, **opts)
    monkeypatch.setattr(export, "_BLOCK_ROWS", 100)
    assert export.export_segments_vtp(export_input, large, **opts) == summary
    assert small.read_bytes() == large.read_bytes()
    assert summary["segments"] == (4 if selected else 5)
    assert summary["vacuum_legs"] == ((2 if selected else 3) if include_vacuum else 0)
    assert ("segment_id" in summary["fields"]) == selected
    assert ("is_vacuum" in summary["fields"]) == include_vacuum


def test_failed_vtp_publication_preserves_existing_file(export_input, tmp_path, monkeypatch):
    output = tmp_path / "saved.vtp"
    original = b"existing complete export"
    output.write_bytes(original)
    emit = export._emit
    calls = []

    def fail_after_points(stream, size, blocks):
        calls.append(size)
        if len(calls) == 2:
            raise OSError("injected VTP write failure")
        emit(stream, size, blocks)

    monkeypatch.setattr(export, "_emit", fail_after_points)
    with pytest.raises(OSError, match="injected VTP write failure"):
        export.export_segments_vtp(export_input, output)
    assert len(calls) == 2
    assert output.read_bytes() == original
    assert not output.with_suffix(".vtp.partial").exists()
