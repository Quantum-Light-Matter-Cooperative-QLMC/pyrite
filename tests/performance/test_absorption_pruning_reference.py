"""Fixed-inventory checks for independent #1939 references."""

import hashlib
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t

CHECK = runpy.run_path(
    str(Path(__file__).parents[2] / "checks/absorption_pruning_reference_1939.py")
)
CFG = dict(
    size=8,
    blocks=2,
    bands=dict(a=[], b=[]),
    coverage=0.95,
    max_percent=1.0,
    confirmation=dict(variance_target=0.25, max_centered_variance_share=0.35),
)
SCALES = {"a": 1.0, "b": 1.0}


def test_fixed_reference_uses_simultaneous_half_widths():
    x = np.tile([[0.999, 1.002], [1.001, 0.998]], (8, 1))
    result = CHECK["summarize"](x, SCALES, CFG)
    assert result["reference_status"] == "passed"
    width = t.ppf(1 - 0.05 / 4, 15) * x.std(axis=0, ddof=1) / 4
    for k, w in zip(SCALES, width, strict=True):
        assert result["observations"][k]["interval"] == pytest.approx([1 - w, 1 + w])
    with pytest.raises(ValueError, match="complete"):
        CHECK["summarize"](x[:-1], SCALES, CFG)


@pytest.mark.parametrize("signal", [np.ones(16), np.tile([0.8, 1.2], 8), np.r_[np.ones(15), 1.001]])
def test_degenerate_noisy_or_dominated_band_blocks_admission(signal):
    scores = np.column_stack([np.tile([0.999, 1.001], 8), signal])
    result = CHECK["summarize"](scores, SCALES, CFG)
    assert result["observations"]["a"]["passed"]
    assert not result["observations"]["b"]["passed"]
    assert result["reference_status"] == "inconclusive"


def test_rejects_duplicate_and_changed_evidence(tmp_path):
    artifact = tmp_path / "data"
    artifact.write_bytes(b"fixed")
    manifest = tmp_path / "SHA256SUMS"
    line = f"{hashlib.sha256(b'fixed').hexdigest()}  ./data\n"
    manifest.write_text(line * 2)
    with pytest.raises(ValueError, match="archive path"):
        CHECK["verify_manifest"](manifest)
    manifest.write_text(line)
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        CHECK["verify_manifest"](manifest)


def test_reused_stream_rejected_before_artifact_access(tmp_path):
    row = dict(offset=1, stream={"continuation": "old"}, draws=128)
    with pytest.raises(ValueError, match="wrong stream"):
        CHECK["read_unit"](tmp_path, row, 1, {"continuation": "new"}, {"draws": 128}, {})
