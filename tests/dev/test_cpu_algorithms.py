"""Keep the two CPU audit trials isolated without running a timed simulation."""

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from checks.cpu_algorithms import explore, standard
from checks.cpu_algorithms.fast import scoring
from pyrite._math_mode import math_mode_scope
from pyrite._precision import Precision


def test_standard_benchmark_only_disables_work_limits_in_baseline():
    policy = standard.Standard()
    settings = Precision(target_rse=0.1, min_histories=100, max_histories=512)
    q = np.array([0.0, 0.2, 0.0, 0.8, 0.0])

    def limits():
        return standard.stream_sizing._first_stop(settings, 512), standard.fused._band_window(q, 0)

    production = limits()
    assert production == (134, (1, 4))
    with policy.scope("base"):
        assert limits() == (512, (0, 5))
    with policy.scope("trial"):
        assert limits() == production
    assert limits() == production
    assert policy.work() == {"first_blocks": [(512, 134)], "band_windows": [(5, 1, 4)]}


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


@pytest.mark.parametrize("table", ["production-checks", "standard-production", "fast-math"])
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
    production = [r for r in data["timings"] if r["variant"] == "production"]
    assert production and all(r["track"] == "standard" for r in production)
    options = data["observations"]["h"]
    plain = next(r for r in options if r["label"] == "100 rad, original sine")
    _, raw = plain["records"][0]
    worst, energy, over, total = raw[explore.FLOORS.index("1e-06")]
    assert worst == pytest.approx(1.413, abs=0.001)
    assert energy == pytest.approx(6904.8, abs=0.1)
    assert (over, total) == (5, 266)
    assert raw[explore.FLOORS.index("0.001")][0] < 0.013
