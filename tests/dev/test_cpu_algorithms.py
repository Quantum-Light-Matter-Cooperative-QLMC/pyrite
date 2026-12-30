"""Keep the two CPU audit trials isolated without running a timed simulation."""

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from checks.cpu_algorithms import explore, standard
from checks.cpu_algorithms.fast import scoring
from pyrite._backend import REAL, xp
from pyrite._math_mode import math_mode_scope
from pyrite._precision import Precision
from pyrite.montecarlo.runner import absorption_pruning as pruning
from pyrite.montecarlo.spectrum import _fast_scoring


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
def test_fast_benchmark_only_disables_final_approximations_in_baseline(mode):
    policy = scoring.FastMath()
    cpu_fast = mode == "fast" and xp is np and REAL == np.float64
    device_lines = mode == "fast" and getattr(xp, "__name__", "") == "cupy"
    original = _fast_scoring.enabled
    with math_mode_scope(mode):
        with policy.scope("base"), pruning.final_lines():
            assert not _fast_scoring.enabled("lines")
        with policy.scope("trial"):
            assert _fast_scoring.enabled is original
            assert not original("lines")
            with pruning.final_lines():
                assert original("lines") == (cpu_fast or device_lines)
                assert not original("continuum")
            with pruning.final_continuum_pruning({}, None):
                assert original("continuum") == cpu_fast
                assert not original("lines")
        assert _fast_scoring.enabled is original
        assert not original("continuum")


def test_audit_options_leave_the_production_configuration_unchanged():
    policy = scoring.FastMath(coarse="short", order="tight", continuum="original")
    original = scoring.photons.try_spectrum
    with policy.scope("trial"):
        assert scoring.lines._WING == (25.0, 0.0)
        assert scoring.dense._BLOCK[0] == 24
        assert not scoring.photons.try_spectrum()
    assert scoring.lines._WING == (100.0, 0.5)
    assert scoring.dense._BLOCK[0] == 12
    assert scoring.photons.try_spectrum is original


@pytest.mark.parametrize(
    "table", ["production-checks", "standard-production", "fast-production", "fast-math"]
)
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


@pytest.mark.parametrize("threads", ["1", "4"])
def test_production_fast_comparisons_share_a_trial_and_match_the_standard_reference(threads):
    rows = [r for r in explore.read_table("fast-production") if r["threads"] == threads]
    assert len(rows) == 2
    assert {r["baseline"] for r in rows} == {"Previous fast", "Reproducible"}
    for key in (
        "revision",
        "seed",
        "cpus",
        "segments",
        "line_nodes",
        "continuum_nodes",
        "trial_digest",
    ):
        assert rows[0][key] == rows[1][key]
    reference = next(
        r
        for r in explore.read_table("production-checks")
        if r["scope"] == "HOPG case" and r["threads"] == threads
    )
    modes = next(r for r in rows if r["baseline"] == "Reproducible")
    assert modes["base_digest"] == reference["scientific_digest"]
    for row in rows:
        assert row["base_digest"] != row["trial_digest"]
        assert 0 < int(row["dense_eligible"]) <= int(row["dense_rows"])
        assert 0 < int(row["continuum_samples"]) < int(row["continuum_nodes"])
        assert float(row["combined_strong"]) <= float(row["combined_active"])
        assert float(row["combined_peak_shift_eV"]) == 0.0
        assert int(row["combined_negatives"]) == 0


def test_viewer_keeps_the_weak_bin_in_the_fast_panel():
    payload = explore.render().split('type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    assert {r["track"] for r in data["timings"]} == {"standard", "fast"}
    production = [r for r in data["timings"] if r["variant"] == "production"]
    assert {r["track"] for r in production} == {"standard", "fast"}
    options = data["observations"]["h"]
    plain = next(r for r in options if r["label"] == "100 rad, original sine")
    _, raw = plain["records"][0]
    worst, energy, over, total = raw[explore.FLOORS.index("1e-06")]
    assert worst == pytest.approx(1.413, abs=0.001)
    assert energy == pytest.approx(6904.8, abs=0.1)
    assert (over, total) == (5, 266)
    assert raw[explore.FLOORS.index("0.001")][0] < 0.013
