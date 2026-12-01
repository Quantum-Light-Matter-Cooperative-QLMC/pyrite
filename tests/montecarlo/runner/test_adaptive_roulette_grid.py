"""Invariant-band automatic grids for adaptive line roulette.

Validation: line-scoring-roulette
"""

import numpy as np
import pytest

from pyrite._cxr_grid_policy import resolve_cxr_grid_policy
from pyrite._line_roulette import (
    ADAPTIVE_ROULETTE_MODEL,
    LineRoulette,
    adaptive_roulette_floor,
    adaptive_roulette_grid_band,
)
from pyrite._precision import Precision
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.adaptive_roulette import reconcile_roulette_precision
from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
from tests.montecarlo.runner.test_reflection_selection_spectrum import _transported
from tests.montecarlo.spectrum.test_line_roulette import SUM_RTOL, _assert_same_selection

BAND = (500.0, 8000.0)


def _policy():
    return resolve_cxr_grid_policy(
        start_eV=BAND[0], stop_eV=BAND[1], bandwidth_policy="kinematic-ceiling"
    ).payload()


def _settings():
    return Precision(target_rse=1e-9, min_histories=8, max_histories=8)


def test_admit_non_windowed_kinematic_grid():
    case = {"line_roulette": LineRoulette(floor=0.25).to_dict(), "line_grid_policy": _policy()}
    assert adaptive_roulette_grid_band(case) == BAND
    assert adaptive_roulette_floor(case, _settings()) == 0.25


@pytest.mark.parametrize("band", [list(BAND), [500.0, 7999.0], None])
def test_screen_band_reconciliation(band):
    sampling = {
        "target_rse": 0.1,
        "stop_reason": "converged",
        "statistics_limited": False,
        "statistics": {"cxr": {"adaptive_roulette_model": ADAPTIVE_ROULETTE_MODEL}},
    }
    output = {"line_roulette": {"mass_rse_combined": 0.05, "screen_band_eV": band}}
    result = reconcile_roulette_precision(sampling, output, case={"line_grid_policy": _policy()})
    status = result["statistics"]["cxr"]
    matches = band == list(BAND)
    assert status["monitor_screen_band_eV"] == list(BAND)
    assert status["production_screen_band_eV"] == band
    assert status["production_screen_band_matches"] is matches
    assert status["production_precision_passes"]
    assert result["statistics_limited"] is not matches
    assert result["stop_reason"] == "converged"


def _automatic_case():
    base, _ = _transported()
    return {
        **base,
        "Ne": 8,
        "Ne_brem": 8,
        "line_grid_policy": _policy(),
        "line_roulette": LineRoulette(floor=0.5, pilot_histories=2).to_dict(),
        "adaptive_precision": _settings().to_dict(),
    }


def _assert_monitor_matches_screen(out):
    status = out["adaptive_sampling"]["statistics"]["cxr"]
    screen = out["line_roulette"]
    assert screen["screen_band_eV"] == list(BAND)
    assert status["production_screen_band_matches"]
    assert status["production_relative_se"] == screen["mass_rse_combined"]
    assert screen["line_mass_analog"] > 0.0
    assert status["relative_se_analog"] == pytest.approx(screen["mass_rse_analog"], rel=SUM_RTOL)
    assert status["relative_se_roulette"] == pytest.approx(
        screen["mass_rse_roulette"], rel=SUM_RTOL
    )


def _assert_roulette_spectrum(candidate, reference, *, streamed):
    np.testing.assert_array_equal(candidate["E_grid"], reference["E_grid"])
    # Streaming regroups positive sinc-squared contributions into block sums.
    # Use the peak-scaled roundoff convention of the grouped line-reducer
    # tests at weak nodes, while keeping the retained tolerance unchanged.
    peak = float(np.max(reference["spec"]))
    np.testing.assert_allclose(
        candidate["spec"], reference["spec"], rtol=SUM_RTOL,
        atol=1e-13 * peak if streamed else 0,
    )  # fmt: skip


@pytest.mark.slow
def test_adaptive_kinematic_grid_retained_and_streamed_match_fixed():
    case = _automatic_case()
    transport = runner._transport_case(case, transport_core="per-electron")
    retained = runner._spectrum_case(case, transport)
    fixed = {key: value for key, value in case.items() if key != "adaptive_precision"}
    reference = runner._spectrum_case(
        fixed, runner._transport_case(fixed, transport_core="per-electron")
    )
    streamed = run_case_streamed(case, 3, transport_core="per-electron")
    for out in (retained, streamed):
        _assert_monitor_matches_screen(out)
        _assert_same_selection(out["line_roulette"], reference["line_roulette"])
        _assert_roulette_spectrum(out, reference, streamed=out is streamed)
    assert streamed["_adaptive_route"]["scoring"] == "measure"
