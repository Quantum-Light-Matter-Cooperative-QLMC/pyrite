"""Portable optical campaigns via the public run and checkpoint commands."""

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from pyrite.cli import command
from pyrite.config import Cherenkov
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector


@pytest.fixture
def disk():
    detector = CalibratedPulseEnergyDetector(
        np.array([1.5, 3.0]), np.array([0.25, 0.75]), 1e8, "synthetic isolated pulse"
    )
    return dict(
        beam_energy_keV=[175, 230],
        histories=1,
        seed=11,
        bunch_charge_pc=2.0,
        cherenkov=Cherenkov.silica(detector=detector, distance_um=2).to_record(),
    )


def _invoke(*args, **kwargs):
    return CliRunner().invoke(command, args, env={"PYRITE_MC_BACKEND": "cpu"}, **kwargs)


def _json(result, schema="cxr.run.cherenkov", code=0):
    assert result.exit_code == code, (result.output, result.exception)
    assert result.stdout.count("\n") == 1 and result.stdout.endswith("\n")
    envelope = json.loads(result.stdout)
    assert envelope["schema"] == schema and envelope["schema_version"] == 1
    assert envelope["ok"] == (code == 0)
    return envelope["payload"] if not code else envelope["errors"][0]["message"]


def _run(tmp_path, settings, *flags):
    path = tmp_path / "disk.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    return _invoke("run", "--cherenkov", path, "--checkpoint-dir", tmp_path / "out", *flags)


def test_inspect_cherenkov_without_profile_or_transport(tmp_path, disk, monkeypatch):
    monkeypatch.setenv("PYRITE_PROFILE", "unused")
    plan = _json(_run(tmp_path, disk, "--dry-run", "-o", "json"))
    assert plan["dry_run"]
    assert plan["stem"].startswith("sio2@cherenkov-")
    assert plan["cherenkov"] == disk["cherenkov"]
    assert [(r["beam_energy_keV"], r["seed"]) for r in plan["records"]] == [(175, 11), (230, 12)]
    assert all(r["histories"] == 1 and r["bunch_charge_pc"] == 2 for r in plan["records"])
    assert all(r["rep_rate_hz"] == 5000.0 for r in plan["records"])
    explicit = _json(_run(tmp_path, dict(disk, rep_rate_hz=500.0), "--dry-run", "-o", "json"))
    assert explicit["stem"] != plan["stem"]
    assert all(r["rep_rate_hz"] == 500.0 for r in explicit["records"])
    other = _json(_run(tmp_path, dict(disk, seed=0), "--dry-run", "-o", "json"))
    assert other["stem"] != plan["stem"]
    assert other["records"][0]["seed"] == 0
    changed = dict(disk, seed=0, parameter_sha256=plan["parameter_sha256"])
    assert "mismatch" in _json(_run(tmp_path, changed, "-o", "json"), code=2)
    assert not (tmp_path / "out").exists()


def test_human_inspection_and_single_energy(tmp_path, disk):
    disk.update(beam_energy_keV=[230], bunch_charge_pc=0)
    result = _run(tmp_path, disk, "--dry-run")
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.stdout and "230 keV" in result.stdout
    assert "0 pC" in result.stdout and "synthetic isolated pulse" in result.stdout
    assert "2 µm beyond exit" in result.stdout
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("stem", ["../foreign", "absent"])
def test_invalid_checkpoint_stem_refused(tmp_path, stem):
    result = _invoke("checkpoint", "cherenkov", stem, "--checkpoint-dir", tmp_path, "-o", "json")
    assert "checkpoint" in _json(result, "cxr.checkpoint.cherenkov", code=1)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"beam_energy_keV": [175, 175]}, "beam_energy_keV"),
        ({"beam_energy_keV": [180]}, "175"),
        ({"beam_energy_keV": []}, "beam_energy_keV"),
        ({"histories": True}, "histories"),
        ({"histories": 0}, "histories"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**64 - 1}, "seed"),
        ({"bunch_charge_pc": False}, "bunch_charge_pc"),
        ({"rep_rate_hz": -1}, "rep_rate_hz"),
        ({"rep_rate_hz": False}, "rep_rate_hz"),
        ({"bunch_charge_pc": float("nan")}, "finite"),
        ({"cherenkov": {}}, "calibration"),
        ({"crystal": "silicon"}, "crystal"),
    ],
)
def test_invalid_request(tmp_path, disk, override, message):
    result = _run(tmp_path, disk | override, "-o", "json")
    assert message in _json(result, code=2)
    assert not (tmp_path / "out").exists()


def test_refuse_changed_response_and_duplicate_fields(tmp_path, disk):
    disk["cherenkov"]["detector"]["efficiency"][1] = 0.1
    assert "digest" in _json(_run(tmp_path, disk, "-o", "json"), code=2)
    path = tmp_path / "bad.json"
    path.write_text('{"seed":0,"seed":12}', encoding="utf-8")
    result = _invoke("run", "--cherenkov", path, "-o", "json")
    assert "duplicate" in _json(result, code=2)


@pytest.mark.parametrize(
    "flags",
    [
        ["standard"],
        ["-m", "silicon"],
        ["--ephemeral"],
        ["--photon-source", "none"],
        ["--quick"],
        ["--execution", "local"],
        ["--deployment", "0123456789ab"],
        ["--remote", "--wait", "--detach"],
        ["-o", "wide"],
    ],
)
def test_no_ignored_run_flags(tmp_path, disk, flags):
    result = _run(tmp_path, disk, *flags)
    assert result.exit_code == 2, (result.output, result.exception)
    assert not (tmp_path / "out").exists()


def test_explicit_defaults_and_remote_json_refused_before_read(tmp_path):
    args = ["run", "--cherenkov", tmp_path / "missing.json", "-o", "json"]
    result = _invoke(*args, default_map={"run": {"workers": 0}})
    assert "--workers" in _json(result, code=2)
    assert "remote" in _json(_invoke(*args, "--remote"), code=2)


def test_checkpoint_repairs_keep_the_recorded_optical_measurement(tmp_path, disk, monkeypatch):
    from pyrite.montecarlo.runner import case_tables
    from pyrite.results import records
    from pyrite.storage import load_checkpoint

    run = _json(_run(tmp_path, dict(disk, beam_energy_keV=[175]), "-o", "json"))
    stem = run["stem"]
    root = tmp_path / "out"
    target = [stem, "--checkpoint-dir", root]
    pointers = root / stem / "cases.json"
    expected = json.loads(pointers.read_text())
    (original,) = records(load_checkpoint(stem, checkpoint_dir=root))
    for channel in ("brem", "cxr"):
        args = ["checkpoint", "recompute", channel, *target, "--redo-all"]
        repaired = _invoke(*args)
        assert repaired.exit_code == 0, repaired.output
        # Resume rewrites this manifest. Verify the repair itself before it can do so.
        assert json.loads(pointers.read_text()) == expected
        inspected = _json(
            _invoke("checkpoint", "cherenkov", *target, "-o", "json"), "cxr.checkpoint.cherenkov"
        )
        assert inspected["records"] == run["records"]
        (record,) = records(load_checkpoint(stem, checkpoint_dir=root))
        assert record["case"]["Ne"] == record["case"]["Ne_brem"] == 1
        for key in ("E_grid", "E_grid_brem", "spec", "spec_characteristic", "brem", "brem_wide"):
            np.testing.assert_allclose(record[key], original[key], rtol=1e-12, atol=0)
        bad = _invoke(*args, f"--{channel}-histories", "2")
        assert bad.exit_code != 0 and "optical" in bad.output, bad.output
        retune = _invoke(*args, "--start", "100", "--stop", "500")
        assert retune.exit_code != 0 and "grid" in retune.output, retune.output
        profile = _invoke(*args, "--profile", "standard")
        assert profile.exit_code != 0 and "profile" in profile.output, profile.output
        with monkeypatch.context() as changes:
            changes.setattr(case_tables, "case_table_markers", lambda case: {"stale": "0" * 64})
            changes.setattr(
                "pyrite.checkpoints.recompute._RepairProgress.start",
                lambda self: pytest.fail("started a repair against different tables"),
            )
            stale = _invoke(*args)
            assert stale.exit_code != 0 and "source" in stale.output, stale.output
        assert json.loads(pointers.read_text()) == expected
    resumed = _json(_run(tmp_path, dict(disk, beam_energy_keV=[175]), "-o", "json"))
    assert resumed["computed"] == 0
    assert resumed["records"] == run["records"]


@pytest.mark.slow
def test_run_resume_and_inspect(tmp_path, disk):
    from pyrite.montecarlo.trajectories import read_trajectory_artifact

    root = tmp_path / "captures"
    progress = tmp_path / "progress" / "sio2.json"
    run = _json(
        _run(tmp_path, disk, "--trajectories", root, "--progress-file", progress, "-o", "json")
    )
    snapshot = json.loads(progress.read_text())
    assert (snapshot["material"], snapshot["state"]) == ("sio2", "done")
    assert snapshot["total_cases"] == snapshot["completed_new_cases"] == 2
    assert snapshot["cached_cases"] == 0
    assert run["computed"] == 2
    assert (Path(run["checkpoint"]) / "optical.h5").is_file()
    assert run["cherenkov"] == disk["cherenkov"]
    captures = list((root / run["stem"]).rglob("*.h5"))
    assert len(captures) == 2
    for path in captures:
        saved = read_trajectory_artifact(path, load_transport=False)
        assert saved.provenance["checkpoint_stem"] == run["stem"]
        assert saved.provenance["dataset_identity"]["parameter_sha256"] == run["parameter_sha256"]
    for row in run["records"]:
        score = row["optical"]
        assert score["units"] == "photons/(incident primary eV)"
        assert score["n_incident"] == 1
        assert len(score["energy_eV"]) == 33
        assert (max(score["cherenkov_internal"]) > 0) == (row["beam_energy_keV"] == 230)
        assert np.all(np.asarray(score["optical_joint"]) > score["collected"])
        # Q/e incident primaries times e joules per eV. The synthetic gain is 1e8 V/J.
        e = np.asarray(score["energy_eV"])
        absorbed = 2e-12 * np.trapezoid(e * score["collected"] * np.linspace(0.25, 0.75, 33), e)
        assert score["optical_detected"]["expected_voltage_v"] == pytest.approx(
            absorbed * 1e8, rel=1e-12, abs=0
        )
    refused = _run(tmp_path, disk, "--recompute", "--trajectories", root, "-o", "json")
    assert "--overwrite-trajectories" in _json(refused, code=1)
    resumed = _json(_run(tmp_path, disk, "--progress-file", progress, "-o", "json"))
    snapshot = json.loads(progress.read_text())
    assert snapshot["state"] == "done"
    assert snapshot["cached_cases"] == 2
    assert snapshot["completed_new_cases"] == 0
    assert resumed["computed"] == 0
    assert resumed["records"] == run["records"]
    args = ["checkpoint", "cherenkov", run["stem"], "--checkpoint-dir", tmp_path / "out"]
    read = _json(_invoke(*args, "-o", "json"), "cxr.checkpoint.cherenkov")
    assert read["records"] == run["records"]
    assert read["cherenkov"] == run["cherenkov"]
    human = _invoke(*args)
    assert human.exit_code == 0, human.output
    for text in ("cherenkov_internal", "optical_joint", "optical_detected", "V/pulse"):
        assert text in human.stdout
