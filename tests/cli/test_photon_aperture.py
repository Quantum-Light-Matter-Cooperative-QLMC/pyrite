"""Profile and CLI admission, parity and checked photon checkpoint readback."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from click.testing import CliRunner

import pyrite as pr
from pyrite import api
from pyrite.cli import command
from pyrite.materials.catalog import load_material_catalog
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import case_tables, photon_aperture
from tests.helpers.user_catalog import copy_full_catalog
from tests.montecarlo.transport.test_photon_production import _controlled_payload
from tests.montecarlo.transport.test_photon_production import (
    synthetic_si_tables as synthetic_si_tables,
)

_PROFILE = """
materials = ["silicon"]
beam = "trajectory_demo"
detector = "aperture"
thickness_ang = { values = [100.0] }
energy_keV = { values = [40.0] }
tilt_deg = { values = [5.0] }
tilt_azim_deg = { values = [0.0] }
cxr_histories = { values = [4] }
brem_histories = { values = [3] }
E_grid_line = { values = [1500.0, 2000.0] }
energy_model = "midpoint"
elastic_model = "mott"
inelastic_model = "continuous"
straggling = false
atomic_electron_deflection = "none"
bremsstrahlung_model = "bremslib"
radiative_model = "bremslib-soft-hard"
"""

_SELECTION = """
[photon_transport]
edges_eV = [1000.0, 3000.0, 10000.0]
n_samples = 32
seed = 341
"""


@pytest.fixture
def aperture_catalog(tmp_path, monkeypatch):
    catalog = tmp_path / "catalog"
    copy_full_catalog(catalog)
    (catalog / "detectors/aperture.toml").write_text(
        "distance_mm = 10.0\npolar_deg = 0.0\nsize_mm = [1.0, 1.0]\n"
    )
    (catalog / "profiles/aperture.toml").write_text(_PROFILE + _SELECTION)
    (catalog / "profiles/aperture_off.toml").write_text(_PROFILE)
    monkeypatch.setenv("PYRITE_CATALOG", str(catalog))
    return catalog


def _invoke(*args):
    return CliRunner().invoke(
        command,
        ["--catalog", os.environ["PYRITE_CATALOG"], *args],
        env={"PYRITE_MC_BACKEND": "cpu"},
    )


def _json(result):
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.stdout)["payload"]


def test_terminal_review_keeps_aperture_profiles_on_their_dedicated_runner(aperture_catalog):
    from pyrite.campaign.configuration_editor import ConfigurationEditor
    from pyrite.cli.tui.runner import RunPlan

    editor = ConfigurationEditor.open(aperture_catalog, "aperture")
    with pytest.raises(ValueError, match="separate runner"):
        RunPlan.prepare(editor)


def test_profile_photon_transport_schema(aperture_catalog):
    catalog = load_material_catalog(aperture_catalog, profile="aperture")
    assert catalog.profile_photon_transports["aperture"] == pr.PhotonTransport(
        (1000, 3000, 10000), n_samples=32, seed=341
    )
    assert "aperture_off" not in catalog.profile_photon_transports
    (aperture_catalog / "profiles/aperture.toml").write_text(
        _PROFILE + _SELECTION + 'source = "characteristic"\n'
    )
    with pytest.raises(ValueError, match=r"profiles.aperture.photon_transport.*n_samples"):
        load_material_catalog(aperture_catalog, profile="aperture")


@pytest.mark.parametrize(
    ("profile", "args", "message"),
    [
        ("aperture", ["--remote"], "local singleton"),
        ("aperture", ["--workers", "1"], "local singleton"),
        ("aperture", ["--detector", "typo"], "unpixelated physical detector"),
        ("aperture", ["--photon-edges-ev", "3000,1000"], "strictly increasing"),
        ("aperture", ["--photon-source", "none", "--photon-seed", "9"], "cannot be combined"),
        ("aperture_off", ["--photon-source", "brem"], "edges_eV"),
    ],
)
def test_invalid_photon_cli_combinations(aperture_catalog, profile, args, message):
    result = _invoke("run", profile, "-m", "silicon", *args)
    assert result.exit_code != 0, result.output
    assert message in result.output


def test_mode_off_uses_existing_run(aperture_catalog, monkeypatch, tmp_path):
    from pyrite import materials
    from pyrite.runs import scan

    monkeypatch.setattr(materials, "CATALOG", load_material_catalog(aperture_catalog))
    calls = []
    monkeypatch.setattr(scan, "run", lambda args: calls.append(args.catalog_profile))
    result = _invoke("run", "aperture_off", "-m", "silicon", "--checkpoint-dir", str(tmp_path))
    assert result.exit_code == 0, (result.output, result.exception)
    disabled = _invoke("run", "aperture", "-m", "silicon", "--photon-source", "none")
    assert disabled.exit_code == 0, (disabled.output, disabled.exception)
    assert calls == ["aperture_off", "aperture"]
    assert not list(tmp_path.glob("**/photon.h5"))


def test_python_catalog_and_cli_checkpoint_parity(
    aperture_catalog, synthetic_si_tables, monkeypatch, tmp_path
):
    from pyrite.campaign.single_scene import compose_pixel_scene, resolve_pixel_scene

    catalog = load_material_catalog(aperture_catalog, profile="aperture")
    selection = pr.PhotonTransport((1000, 3000, 10000), n_samples=32, seed=341)
    configured = compose_pixel_scene(
        resolve_pixel_scene(catalog, "silicon", "aperture", photon_transport=selection)
    )
    geometry = pr.detectors.PlanarDetector(
        pr.detectors.PlanarPose.from_observation(10.0, 0.0), size_mm=(1.0, 1.0)
    )
    assert configured.scene.detector == geometry
    monkeypatch.setattr(case_tables, "case_table_markers", lambda case: {"bremslib:Si": "0" * 64})
    monkeypatch.setattr(photon_aperture, "case_table_markers", case_tables.case_table_markers)
    scene = pr.Scene(
        configured.scene.beam,
        configured.scene.target,
        geometry,
        physics=configured.physics,
        numerics=configured.numerics,
    )
    python_case = api.build_case(scene)
    payload = _controlled_payload(SimpleNamespace(case=python_case, config=selection), monkeypatch)
    monkeypatch.setattr(photon_aperture, "score_photon_aperture", lambda case, tp: payload)
    calls = []

    def transport(case, **kwargs):
        calls.append(case["photon_transport"])
        return {
            "segs": {"elec_id": np.array([0])},
            "E_grid": np.array([1500.0, 2000.0]),
            "E_brem": np.array([5000.0, 10000.0]),
            "n_hat": np.array([0.0, 0.0, 1.0]),
            "Ne_lines": 4,
            "Ne_brem": 3,
        }

    def spectrum(case, tp, timing):
        return {
            "E_grid": tp["E_grid"],
            "E_grid_brem": tp["E_brem"],
            "spec": np.ones(2),
            "spec_characteristic": np.zeros(2),
            "brem": np.full(2, 2.0),
            "brem_wide": np.full(2, 2.0),
            "eta": 1.0,
        }

    monkeypatch.setattr(runner, "_transport_case", transport)
    monkeypatch.setattr(runner.case_driver, "_spectrum_case_impl", spectrum)
    python = api.simulate(scene).aperture
    checkpoint_root = tmp_path / "custom-checkpoints"
    profile = _json(
        _invoke(
            "run",
            "aperture",
            "-m",
            "silicon",
            "-o",
            "json",
            "--checkpoint-dir",
            str(checkpoint_root),
        )
    )
    artifact = tmp_path / "aperture.npz"
    override = _json(
        _invoke(
            "run",
            "aperture_off",
            "-m",
            "silicon",
            "--ephemeral",
            "-o",
            "json",
            "--photon-source",
            "brem",
            "--photon-edges-ev",
            "1000,3000,10000",
            "--photon-n-samples",
            "32",
            "--photon-seed",
            "341",
            "--no-photon-charged-feedback",
            "--output-file",
            str(artifact),
        )
    )
    stem = Path(profile["checkpoint"]).name
    readback = _json(
        _invoke(
            "checkpoint", "aperture", stem, "-o", "json", "--checkpoint-dir", str(checkpoint_root)
        )
    )
    assert len(calls) == 3
    assert all(record == dict(python_case.photon_transport) for record in calls)
    aperture = profile["photon_aperture"]
    assert aperture == override["photon_aperture"] == readback["records"][0]["photon_aperture"]
    assert aperture["observation_identity_digest"] == python.observation_identity_digest
    np.testing.assert_array_equal(aperture["total_per_electron_eV"], python.total_per_primary_eV)
    assert (checkpoint_root / stem / "photon.h5").is_file()
    with np.load(artifact) as saved:
        np.testing.assert_array_equal(saved["edges_eV"], python.edges_eV)
