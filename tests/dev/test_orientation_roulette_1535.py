"""Seed pairing and conditional error diagnostics for the CPU pilot."""

import json
import sys
from contextlib import nullcontext

import pytest

from checks import orientation_roulette_1535 as pilot
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override
from tests.helpers.runner import interpreted_cpu


@pytest.mark.parametrize("first", [1, 17])
def test_paired_seed_window(monkeypatch, tmp_path, first):
    out = tmp_path / "pilot.json"
    argv = [
        "pilot",
        "--energy-keV",
        "30",
        "--route",
        "joint",
        "--sha",
        "test",
        "--seeds",
        "2",
        "--out",
        str(out),
    ]
    if first != 1:
        argv.extend(["--first-seed", str(first)])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(pilot, "scene", lambda *_: {})
    calls = []

    def measure(base, arm, seed, *, families, lines):
        assert not families and not lines
        calls.append((seed, arm))
        row = dict(arm=arm, seed=seed, seconds=1, yield_band=seed, centroid_eV=1, rms_width_eV=2)
        if arm in ("roulette", "combined"):
            row.update(mass_error=seed - first, predicted_variance=0.25)
        return row

    monkeypatch.setattr(pilot, "measure", measure)
    pilot.main()
    data = json.loads(out.read_text())
    assert data["config"]["first_seed"] == first
    assert calls[:4] == [(0, arm) for arm in pilot.ARMS]
    assert calls[4:] == [(r["seed"], r["arm"]) for r in data["rows"]]
    assert sorted(calls[4:]) == sorted(
        (seed, arm) for seed in (first, first + 1) for arm in pilot.ARMS
    )
    for arm in ("roulette", "combined"):
        assert data["metrics"][arm]["whole_profile_roulette"] == pytest.approx(
            dict(
                mean_error=0.5,
                mean_error_se=0.5,
                mean_squared_error=0.5,
                mean_predicted_variance=0.25,
                second_moment_delta=0.25,
                second_moment_se=0.5,
            )
        )


@pytest.mark.slow
@pytest.mark.parametrize("route", ["fiber-mc", "joint", "fiber", "roll"])
@pytest.mark.parametrize("arm", pilot.ARMS)
def test_family_replay_keeps_full_screen(route, arm):
    base = pilot.scene(30, route, 16)
    with bin_reduction_override("pairs"):
        full = pilot.measure(base, arm, 1)
        replay = pilot.measure(base, arm, 1, families=True)
    assert replay["copies"] == full["copies"]
    assert (replay["copies"] > 0) == (arm in ("split", "combined"))
    assert replay["at_floor"] == full["at_floor"]
    if arm in ("roulette", "combined"):
        assert replay["at_floor"] > 0
        assert replay["mass_error"] == full["mass_error"]
    assert replay["spectrum"] == full["spectrum"]
    assert all(h[:2] == (0, 0) for h in replay["basal_hkls"])
    assert all(h[:2] != (0, 0) for h in replay["nonbasal_hkls"])
    assert replay["family_peak_residual"] < 1e-10
    assert replay["basal_yield"] > 0
    assert replay["nonbasal_yield"] > 0
    dbr_yield = 10 * sum(replay["dbr_spectrum"])
    assert (dbr_yield > 0) == (route in ("fiber", "roll"))
    assert replay["basal_yield"] + replay["nonbasal_yield"] + dbr_yield == pytest.approx(
        full["yield_band"], rel=1e-10, abs=0
    )


@pytest.mark.slow
@pytest.mark.parametrize("energy,route", [(30, "fiber"), (300, "joint")])
def test_individual_lines_reconstruct_families(energy, route):
    base = pilot.scene(energy, route, 16)
    # This checks regrouping with one common bin scorer. As in the family
    # replay, avoid interpreted Fourier loops. Keep the default when compiled.
    with bin_reduction_override("pairs") if interpreted_cpu() else nullcontext():
        grouped = pilot.measure(base, "combined", 1, families=True)
        lines = pilot.measure(base, "combined", 1, families=True, lines=True)
    assert lines["at_floor"] > 0
    if energy == 30:
        assert lines["copies"] > 0
    for key in ("spectrum", "copies", "at_floor", "mass_error", "dbr_spectrum"):
        assert grouped[key] == lines[key]
    for family, labels in (("basal", ("002", "004")), ("nonbasal", ("100", "101", "102"))):
        assert sorted(h for label in labels for h in lines[f"{label}_hkls"]) == sorted(
            grouped[f"{family}_hkls"]
        )
        for metric in ("yield", "centroid_eV", "rms_eV"):
            key = f"{family}_{metric}"
            assert lines[key] == pytest.approx(grouped[key], rel=1e-8, abs=0)
        assert sum(lines[f"{label}_yield"] for label in labels) == pytest.approx(
            grouped[f"{family}_yield"], rel=1e-8, abs=0
        )
