"""The recorded transport and continuum selection survive optical replay."""

import json
from dataclasses import replace

import h5py
import numpy as np
import pytest

import pyrite as pr
from pyrite.checkpoints.trajectory_scoring import plan_scoring, score_saved
from pyrite.montecarlo.trajectories import TrajectoryArtifactError
from pyrite.scoring import ScoringRefusedError
from pyrite.storage import load_trajectories, save_trajectories
from pyrite.transport import simulate_trajectories
from tests.campaign.test_cherenkov_production import _scene


def _transport(*, seed=11, brem_source="mc"):
    scene = _scene(seed=seed, count=1)
    return simulate_trajectories(
        scene.beam,
        scene.target,
        detector=scene.detector,
        physics=replace(scene.physics, brem_source=brem_source),
        numerics=scene.numerics,
    )


@pytest.fixture(scope="module")
def capture():
    return _transport()


@pytest.mark.parametrize("replacement", [{"seed": 12}, {"brem_source": "none"}])
def test_stale_optical_source_refused_before_stream_or_export(tmp_path, capture, replacement):
    path = save_trajectories(capture, tmp_path / "capture.h5")
    stream = load_trajectories(path, stream=True)
    [artifact] = plan_scoring([path]).saved
    save_trajectories(_transport(**replacement), path, overwrite=True)
    with pytest.raises(ScoringRefusedError, match=r"changed|fingerprint"):
        pr.score_spectra(stream)
    target = tmp_path / "capture.npz"
    with pytest.raises(TrajectoryArtifactError, match="changed"):
        score_saved(artifact, target, max_segments=1)
    assert not target.exists()


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("segment_fingerprint", "invalid", "fingerprint"),
        ("segment_fingerprint", None, "fingerprint"),
        ("brem_source", "external", "brem_source"),
    ],
)
def test_invalid_optical_capture_settings_refused(tmp_path, capture, field, value, reason):
    path = save_trajectories(capture, tmp_path / "capture.h5")
    with h5py.File(path, "r+") as handle:
        settings = json.loads(handle["settings"].attrs["json"])
        settings[field] = value
        handle["settings"].attrs["json"] = json.dumps(settings)
    with pytest.raises(ScoringRefusedError, match=reason):
        pr.score_spectra(load_trajectories(path, stream=True))


def test_changed_rows_after_planning_cannot_be_exported(tmp_path, capture):
    path = save_trajectories(capture, tmp_path / "capture.h5")
    [artifact] = plan_scoring([path]).saved
    with h5py.File(path, "r+") as handle:
        handle["transport/r_mid"][0, 0] += 1e-12
    target = path.with_suffix(".npz")
    with pytest.raises(ScoringRefusedError, match="fingerprint"):
        score_saved(artifact, target, max_segments=1)
    assert not target.exists()


@pytest.mark.parametrize("stream", [False, True])
def test_saved_optical_capture_preserves_disabled_continuum(tmp_path, stream):
    capture = _transport(brem_source="none")
    reference = pr.score_spectra(capture)
    path = save_trajectories(capture, tmp_path / "capture.h5")
    replay = pr.score_spectra(load_trajectories(path, stream=stream))
    assert replay.optical["content_sha256"] == reference.optical["content_sha256"]
    np.testing.assert_array_equal(reference.brem.density, 0)
    np.testing.assert_array_equal(replay.brem.density, 0)


def test_resaved_optical_capture_exports_disabled_continuum(tmp_path):
    original = save_trajectories(_transport(brem_source="none"), tmp_path / "capture.h5")
    path = save_trajectories(load_trajectories(original), tmp_path / "copy.h5")
    [artifact] = plan_scoring([path]).saved
    target = path.with_suffix(".npz")
    assert score_saved(artifact, target, max_segments=1).written
    assert not score_saved(artifact, target, max_segments=1).written
    with np.load(target, allow_pickle=False) as data:
        assert json.loads(str(data["metadata"]))["case"]["brem_source"] == "none"
        np.testing.assert_array_equal(data["brem_density"], 0)
