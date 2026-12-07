"""Numerical comparison must preserve zero scores and verify the paired input."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from pyrite._util.hashing import file_sha256

CHECK = Path(__file__).resolve().parents[2] / "checks/geant4_performance/compare_cone_replay.py"
COMPARE = runpy.run_path(str(CHECK))["compare"]


def _replay(path, counts, *, capture="capture", ids=(0, 1, 2)):
    values = np.asarray(counts, dtype=np.float64)
    raw = path.with_suffix(".npz")
    np.savez(raw, primary_ids=ids, source_photons=values, source_energy_eV=10 * values)
    path.write_text(
        json.dumps(
            dict(
                schema="pyrite.geant4-performance.spectral-replay.v1",
                spectral_rule=dict(
                    bin_edges_eV=[1, 2, 3, 4],
                    center_deg=0,
                    half_angle_deg=30,
                    score_floor_eV=1,
                ),
                audit_only=False,
                backend="cpu",
                real_dtype="float64",
                physics_fallbacks=[],
                histories=3,
                capture_sha256=capture,
                capture_manifest_sha256=capture,
                raw_scores_sha256=file_sha256(raw),
            )
        )
    )
    return path


def test_compare_replay_measures_paired_counts_energy_and_variance(tmp_path):
    candidate = _replay(tmp_path / "c.json", [[2, 0, 0], [0, 4, 1e-5], [0, 0, 0]])
    reference = _replay(tmp_path / "r.json", [[1, 0, 0], [0, 2, 0], [0, 0, 0]])
    scores = COMPARE(candidate, reference, "C", 1e-3)["scores"]
    counts = scores["source_photons"]
    assert counts["signed_bin_bias"] == [1, 2, 1e-5]
    assert counts["primary_bin"]["max_relative_significant"] == 1
    assert counts["primary_bin"]["zero_mismatches"] == 1
    assert counts["primary_bin_variance"]["max_relative_significant"] == pytest.approx(3)
    assert counts["primary_total_variance"]["max_relative_significant"] == pytest.approx(3.00002)
    assert scores["source_energy_eV"]["signed_total_bias"] == pytest.approx(30.0001)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"capture": "different"}, "same trajectory capture"),
        ({"ids": (0, 2, 1)}, "ordered, complete primary IDs"),
    ],
)
def test_compare_replay_refuses_unpaired_scores(tmp_path, overrides, message):
    values = [[1, 0, 0], [0, 2, 0], [0, 0, 0]]
    candidate = _replay(tmp_path / "c.json", values, **overrides)
    reference = _replay(tmp_path / "r.json", values)
    with pytest.raises(ValueError, match=message):
        COMPARE(candidate, reference, "C", 1e-3)
