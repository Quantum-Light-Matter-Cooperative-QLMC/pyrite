"""Pilot-aware adaptive line roulette and final-screen reconciliation.

Validation: line-scoring-roulette, adaptive-sample-size-stopping
"""

import numpy as np
import pytest

from pyrite._line_roulette import ADAPTIVE_ROULETTE_MODEL, LineRoulette
from pyrite._precision import Precision
from pyrite.montecarlo.runner.adaptive import StoppingMonitor
from pyrite.montecarlo.runner.adaptive_roulette import (
    PilotRouletteVariance,
    reconcile_roulette_precision,
)
from pyrite.montecarlo.runner.line_roulette import LineScreen


@pytest.mark.parametrize("floor", [0.05, 0.25, 1.0])
@pytest.mark.parametrize("count", [3, 5, 6, 21])
@pytest.mark.parametrize("block", [1, 4, 100])
def test_fold_matches_production_screen(floor, count, block):
    policy = LineRoulette(floor=floor, pilot_histories=5, keep_fraction=0.4)
    masses = np.array([0, 1, 2, 5, 10, 0, 2, 5, 10, 1, 4] * 2, dtype=float)[:count]
    state = PilotRouletteVariance(policy, count)
    for start in range(0, count, block):
        state.fold(masses[start : start + block])
    screen = LineScreen({"line_roulette": policy.to_dict(), "seed": 7}, count)
    screen.mass[:] = masses
    screen._select(np.arange(count))
    record = screen.record()
    analog = record["mass_rse_analog"]
    assert state.threshold == record["threshold"]
    assert state.at_floor == record["primaries_at_floor"]
    assert state.added_variance == pytest.approx(record["added_mass_variance"])
    assert state.relative_se(analog, float(masses.sum())) == pytest.approx(
        record["mass_rse_combined"]
    )


def test_decision_folds_ignore_speculative_and_replayed_rows():
    settings = Precision(
        target_rse=1e-6,
        min_histories=4,
        max_histories=8,
        decision_growth=1.0,
        stability_checks=0,
    )
    policy = LineRoulette(floor=0.25, pilot_histories=5)
    masses = np.array([1, 2, 3, 4, 5, 1, 0, 2], dtype=float)

    def measure(start, stop, block):
        return {"cxr": block.get("mass", masses[start:stop])}

    monitor = StoppingMonitor(settings, measure, roulette_policy=policy)
    monitor.on_block(0, 8, {"mass": np.r_[masses[:4], [1e9] * 4]})
    assert not monitor.should_stop(4)
    assert monitor.roulette is not None
    assert monitor.roulette.threshold is None
    monitor.truncate(4)
    monitor.on_block(4, 8, {})
    assert monitor.should_stop(8)
    expected = monitor.observable_status("cxr")
    # Restart from zero, changing the chunking, and compare the final record.
    monitor.on_block(0, 3, {})
    assert not monitor.should_stop(3)
    monitor.on_block(3, 8, {})
    assert monitor.should_stop(8)
    assert monitor.observable_status("cxr") == expected
    assert monitor.roulette.threshold == pytest.approx(np.quantile(masses[:5], 0.9))


@pytest.mark.parametrize("actual, passed", [(0.05, True), (0.2, False), (None, False)])
def test_final_production_precision_is_checked_without_rewriting_stop(actual, passed):
    sampling = {
        "target_rse": 0.1,
        "stop_reason": "converged",
        "statistics_limited": False,
        "statistics": {
            "cxr": {"adaptive_roulette_model": ADAPTIVE_ROULETTE_MODEL, "relative_se": 0.05},
            "brem": {"relative_se": 0.01},
        },
    }
    result = reconcile_roulette_precision(
        sampling, {"line_roulette": {"mass_rse_combined": actual}}
    )
    assert result["stop_reason"] == "converged"
    assert result["statistics_limited"] is not passed
    cxr = result["statistics"]["cxr"]
    assert cxr["relative_se"] == 0.05
    assert cxr["production_relative_se"] == actual
    assert cxr["production_precision_passes"] is passed
    assert result["statistics"]["brem"] == sampling["statistics"]["brem"]
    assert "production_relative_se" not in sampling["statistics"]["cxr"]


def test_analog_provenance_is_unchanged():
    sampling = {"statistics": {"cxr": {"relative_se": 0.1}}}
    assert reconcile_roulette_precision(sampling, {}) is sampling
