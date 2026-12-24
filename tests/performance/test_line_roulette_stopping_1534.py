"""Empirical mass replay checks for the adaptive roulette diagnostics."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from pyrite._line_roulette import LineRoulette
from pyrite._precision import Precision


@pytest.fixture(scope="module")
def probe():
    return runpy.run_path(str(Path(__file__).parents[2] / "checks/line_roulette_stopping_1534.py"))


def test_unseen_tail_is_not_treated_as_a_zero_error(probe):
    # A constant prefix can satisfy every analog guard before the outlier.
    mass = np.ones(512)
    mass[-1] = 513.0
    settings = Precision(target_rse=0.1, min_histories=128, max_histories=512)
    policy = LineRoulette(pilot_histories=16, floor=0.25)
    run = probe["trial"](mass, settings, policy, 7)
    assert run["converged"] and run["count"] < 512
    assert run["estimate"] == 1.0 and run["se"] == 0
    summary = probe["summarize"]([run], mass)
    assert summary["converged"]["missed_maximum"] == 1
    assert summary["converged"]["relative_rmse"] == 0.5
    assert summary["converged"]["within_1_96_se"] == 0
    assert summary["limited"]["count"] == 0


def test_weighted_stop_charges_conditional_variance_without_using_draws(probe):
    # Pilot [1.1,1.1], then 126 entire primaries at p=.25. At the cap,
    # analog RSE passes but the combined error misses the 10% target.
    mass = np.r_[1.1, 1.1, np.ones(126)]
    settings = Precision(target_rse=0.1, min_histories=128, max_histories=128, stability_checks=0)
    policy = LineRoulette(pilot_histories=2, floor=0.25)
    analog = probe["trial"](mass, settings, None, 1)
    first, second = [probe["trial"](mass, settings, policy, seed) for seed in (1, 2)]
    assert analog["converged"]
    assert not first["converged"] and not second["converged"]
    assert first["count"] == second["count"] == 128
    assert first["estimate"] != second["estimate"]
    assert first["se"] == second["se"]
    assert first["se"] ** 2 == pytest.approx(analog["se"] ** 2 + 3 * 126 / 128**2)
    summary = probe["summarize"]([first, second], mass)
    assert summary["converged"]["count"] == 0
    assert summary["limited"]["count"] == 2


def test_constant_population_and_floor_one_pair_exactly(probe):
    settings = Precision(target_rse=0.05, min_histories=100, max_histories=256)
    report = probe["replay"](np.ones(8), settings, LineRoulette(floor=1.0), repeats=3, seed=1534)
    assert report["analog"] == report["roulette"]
    assert report["analog"]["converged"]["within_1_96_se"] == 3
    assert report["analog"]["converged"]["relative_rmse"] == 0


@pytest.mark.parametrize("mass", [[0.0, 0.0], [np.nan, 1.0], [1.0, -1.0], [[1.0, 2.0]]])
def test_reject_invalid_population(probe, mass):
    settings = Precision(target_rse=0.1, max_histories=256)
    with pytest.raises(ValueError, match="mass"):
        probe["replay"](np.array(mass), settings, LineRoulette(floor=0.25), repeats=2, seed=1)


def test_missed_signal_at_cap_has_no_estimated_error_bar(probe):
    settings = Precision(target_rse=0.05, min_histories=100, max_histories=256)
    run = probe["trial"](np.zeros(256), settings, LineRoulette(floor=0.25), 7)
    assert not run["converged"] and run["se"] is None
    limited = probe["summarize"]([run], np.array([0.0, 1.0]))["limited"]
    assert limited["undefined_se"] == limited["missed_maximum"] == 1
    assert limited["within_1_96_se"] == 0
    assert limited["rms_se_over_reference"] is None
