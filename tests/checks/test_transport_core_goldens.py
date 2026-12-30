"""Check the #66 comparison contract with tiny, independent fixture files."""

import json
from itertools import product

import numpy as np
import pytest

from checks import transport_core_goldens as probe
from pyrite.montecarlo.transport import MottTableUnavailableError


def test_original_matrix_uses_mott_on_all_five_cpu_paths(monkeypatch):
    calls = []

    def simulate(energy, ne, thickness, **kwargs):
        assert (energy, ne, thickness) == (30.0, 300, 30000.0)
        assert kwargs["composition"] == [("C", 0.1136)]
        assert (kwargs["seed"], kwargs["E_cut_keV"]) == (66, 5.0)
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(probe, "simulate_trajectories", simulate)
    runs = list(probe._iter_runs())
    assert len(runs) == 20
    for (name, _, _), call in zip(runs, calls, strict=True):
        kernel, model, variant = name.rsplit("_", 2)
        # The current ELSEPA default bypasses the LUT, duplicating eight cases.
        assert call.get("elastic_model") == "mott"
        assert call["radiative_model"] == "uncoupled"
        assert call["transport_core"] == (
            "per-electron" if kernel.startswith("perelectron") else "lockstep"
        )
        assert call["transport_lut_config"].enabled is kernel.endswith("_lut")
        assert ("groove" in call) is (kernel == "grooved")
        assert call["energy_model"] == model
        assert call["max_dE_frac"] == (0.05 if model == "midpoint" else 0.0)
        assert call["straggling"] is (variant == "straggle")


def test_missing_carbon_table_cannot_silently_change_the_model(monkeypatch, tmp_path):
    monkeypatch.setenv("PYRITE_MOTT_TABLES_DIR", str(tmp_path))
    with pytest.raises(MottTableUnavailableError, match=r"DisplayCalcTCSTableForC\.csv"):
        probe._run("lockstep_lut", "frozen", False, ne=1)


@pytest.fixture
def matrix(tmp_path, monkeypatch):
    cores = ("lockstep", "lockstep_lut", "grooved", "perelectron", "perelectron_lut")
    models = ("frozen", "midpoint")
    for core, model, variant in product(cores, models, ("nostraggle", "straggle")):
        stem = tmp_path / f"{core}_{model}_{variant}"
        np.savez(stem.with_suffix(".npz"), L_ang=np.array([0.0, 1.0]))
        stem.with_suffix(".json").write_text(json.dumps({"n_stopped": 1}))

    def run(*args):
        return {"L_ang": np.array([0.0, 1.0]), "n_stopped": 1}, 0.1

    monkeypatch.setattr(probe, "_run", run)
    return tmp_path


def test_all_twenty_comparisons_are_required(matrix):
    assert probe.check(matrix) == 0
    timings = json.loads((matrix / "timings_check.json").read_text())
    assert set(timings) == {file.stem for file in matrix.glob("*.npz")}
    assert len(timings) == 20


@pytest.mark.parametrize(
    "replacement",
    [
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([-0.0, 1.0]),
        np.array([[0.0, 1.0]]),
        np.array([0.0, 1.1]),
    ],
)
def test_shape_dtype_and_exact_bits_must_match(matrix, replacement, capsys):
    name = "grooved_midpoint_straggle"
    np.savez(matrix / f"{name}.npz", L_ang=replacement)
    assert probe.check(matrix) == 1
    assert f"{name}: array L_ang" in capsys.readouterr().err


@pytest.mark.parametrize(
    "counters",
    [{}, {"n_stopped": 0}, {"n_stopped": True}, {"n_stopped": 1.0}, {"n_stopped": 1, "other": 0}],
)
def test_missing_extra_or_changed_counter_fails(matrix, counters, capsys):
    name = "perelectron_lut_frozen_nostraggle"
    (matrix / f"{name}.json").write_text(json.dumps(counters))
    assert probe.check(matrix) == 1
    assert f"{name}: scalar" in capsys.readouterr().err


def test_capture_serializes_numpy_counters(tmp_path, monkeypatch):
    def run(*args):
        return {"n_stopped": np.int64(4), "L_ang": np.array([1.0])}, 0.1

    monkeypatch.setattr(probe, "_run", run)
    probe.capture(tmp_path)
    assert json.loads((tmp_path / "lockstep_midpoint_straggle.json").read_text()) == {
        "n_stopped": 4
    }
    assert probe.check(tmp_path) == 0


def test_layout_is_irrelevant_but_nan_payloads_are_not():
    first = np.array([[0.5, np.nan], [0.0, 1.0]])
    second = np.asfortranarray(first)
    assert probe._same_bits(first, second)
    second.view(np.uint64)[0, 1] ^= np.uint64(1)
    assert np.isnan(second[0, 1])
    assert not probe._same_bits(first, second)
