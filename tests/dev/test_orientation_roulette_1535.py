"""Seed pairing and conditional error diagnostics for the CPU pilot."""

import json
import sys

import pytest

from checks import orientation_roulette_1535 as pilot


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

    def measure(base, arm, seed):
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
