"""Keep the two CPU audit trials isolated without running a timed simulation."""

import csv
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from checks.cpu_algorithms import explore, standard
from checks.cpu_algorithms.fast import scoring
from pyrite._math_mode import math_mode_scope
from pyrite.montecarlo.runner.stream_sizing import HOST_MIN_CHUNK, AdaptiveChunkPlan


def test_first_block_respects_independent_stability_and_existing_caps():
    def monitor(minimum):
        return SimpleNamespace(
            settings=SimpleNamespace(
                min_histories=minimum,
                max_histories=2048,
                decision_growth=0.1,
                stability_checks=3,
                min_effective_histories=100.0,
                pilot_histories=None,
            )
        )

    shared = monitor(100)
    independent = monitor(100)
    independent.brem = monitor(200)
    policy = standard.Standard()

    def stop(active, **limits):
        plan = AdaptiveChunkPlan(HOST_MIN_CHUNK, **limits)
        return policy.stop(plan, None, 0, 100, 2048, monitor=active)

    assert stop(shared) == 134
    assert stop(independent) == 267
    assert stop(independent, monitor_limit=111) == 111
    assert stop(shared, block_limit=301) == 301
    shared.settings.pilot_histories = 192
    assert stop(shared) == HOST_MIN_CHUNK


def test_band_keeps_bracketing_nodes_and_interior_zeros():
    weights = np.array([0.0, 0.2, 0.0, 0.8, 0.0])
    grid = np.arange(len(weights))
    matrix = np.ones((1, len(weights)))
    policy = standard.Standard()
    with patch.object(standard, "_original_band") as reduce:
        policy.band(None, matrix, weights, grid, matrix, None, None, True, 0)
        args = reduce.call_args.args
        assert args[-1] == 1
        np.testing.assert_array_equal(args[2][args[-1] :], [0.2, 0.0, 0.8])
        np.testing.assert_array_equal(args[3], grid[:4])
        assert args[4].shape == (1, 4)
        policy.band(None, matrix, weights, grid, matrix, None, None, False, 0)
        assert reduce.call_args.args[2] is weights
        policy.band(None, matrix, weights * 0, grid, matrix, None, None, True, 0)
        assert reduce.call_count == 2


@pytest.mark.parametrize("mode", ["reproducible", "fast"])
def test_fast_overrides_only_inside_final_scoring(mode):
    policy = scoring.FastMath(coarse="short")
    lines = scoring.nw.accumulate_sincsq_windowed
    photons = scoring.ap.final_continuum_pruning
    original = scoring.ap.final_lines
    fused = standard.fused
    tiles = fused._spectrum_photon_tiles
    with math_mode_scope(mode), policy.active():
        assert scoring.nw.accumulate_sincsq_windowed is lines
        with scoring.ap.final_lines():
            expected = policy.rows if mode == "fast" else lines
            assert scoring.nw.accumulate_sincsq_windowed == expected
        assert scoring.nw.accumulate_sincsq_windowed is lines
        with scoring.ap.final_continuum_pruning({}, None):
            expected = policy.continuum.photon if mode == "fast" else tiles
            assert fused._spectrum_photon_tiles == expected
        assert fused._spectrum_photon_tiles is tiles
    assert scoring.ap.final_lines is original
    assert scoring.ap.final_continuum_pruning is photons


@pytest.mark.parametrize("table", ["standard-production", "fast-math"])
def test_paired_measurements_are_recomputable(table):
    data = Path(__file__).parents[2] / "checks" / "cpu_algorithms" / "data"
    with (data / f"{table}.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            base = list(map(float, row["base_samples_ms"].split()))
            trial = list(map(float, row["trial_samples_ms"].split()))
            assert len(base) == len(trial) == int(row["pairs"])
            assert sum(b < a for a, b in zip(base, trial, strict=True)) == int(row["wins"])
            assert round(median(base), 6) == float(row["base_ms"])
            assert round(median(trial), 6) == float(row["trial_ms"])
            assert round(median(base) / median(trial), 6) == float(row["ratio"])


def test_viewer_keeps_the_weak_bin_in_the_fast_panel():
    payload = explore.render().split('type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    assert {r["track"] for r in data["timings"]} == {"standard", "fast"}
    options = data["observations"]["h"]
    plain = next(r for r in options if r["label"] == "100 rad, original sine")
    _, raw = plain["records"][0]
    worst, energy, over, total = raw[explore.FLOORS.index("1e-06")]
    assert worst == pytest.approx(1.413, abs=0.001)
    assert energy == pytest.approx(6904.8, abs=0.1)
    assert (over, total) == (5, 266)
    assert raw[explore.FLOORS.index("0.001")][0] < 0.013
