"""Adaptive precision for a complete weighted primary, not independent copies.

Validation: line-scoring-roulette
Validation: detector-cone-variance-reduction
Validation: adaptive-sample-size-stopping
"""

import warnings
from dataclasses import replace

import numpy as np
import pytest

from pyrite._cone_splitting import ConeSplitLowGainWarning
from pyrite._cxr_grid_policy import CxrYieldStatisticsWarning
from pyrite._line_roulette import (
    ADAPTIVE_ROULETTE_MODEL,
    LineRoulette,
    adaptive_roulette_policy,
)
from pyrite._precision import Precision
from pyrite.config import VarianceReduction
from pyrite.montecarlo import runner
from pyrite.montecarlo.case import Case
from pyrite.montecarlo.runner.adaptive import StoppingMonitor, split_history_values
from pyrite.montecarlo.runner.adaptive_roulette import reconcile_roulette_precision
from pyrite.montecarlo.runner.line_roulette import LineScreen
from tests.montecarlo.runner.test_adaptive_stopping import _case
from tests.montecarlo.runner.test_cone_split_option import POLICY
from tests.montecarlo.runner.test_split_line_roulette import _frozen, _policy
from tests.montecarlo.runner.test_split_line_roulette_grid import BAND, _grid_policy
from tests.montecarlo.spectrum.test_line_roulette import SUM_RTOL


def _settings(**extra):
    return Precision(
        **{
            "target_rse": 1e-6,
            "min_histories": 4,
            "max_histories": 8,
            "max_history_share": 1.0,
            "min_effective_histories": 0.0,
            "max_variance_of_variance": 1.0,
            "stability_checks": 0,
            **extra,
        }
    )


@pytest.mark.parametrize("bandwidth", [None, "kinematic-ceiling", "resonance-population"])
def test_adaptive_policy_and_refusals(bandwidth):
    case, _ = _frozen(0.25)
    if bandwidth is not None:
        case["line_grid_policy"] = _grid_policy(bandwidth)
    assert adaptive_roulette_policy(case, _settings()) == LineRoulette.from_dict(
        case["line_roulette"]
    )
    with pytest.raises(ValueError, match="default monitor band"):
        adaptive_roulette_policy(case, _settings(band_eV=(500.0, 1000.0)))
    with pytest.raises(ValueError, match="batch-means"):
        adaptive_roulette_policy(case, _settings(batch_means_band_eV=(500.0, 1000.0)))
    with pytest.raises(ValueError, match="requires cone_split"):
        adaptive_roulette_policy({k: v for k, v in case.items() if k != "cone_split"}, _settings())
    legacy = {**case, "line_roulette": LineRoulette(floor=0.25).to_dict()}
    if bandwidth != "resonance-population":
        with pytest.raises(ValueError, match="analog transport"):
            adaptive_roulette_policy(legacy, _settings())


@pytest.mark.parametrize("floor", [0.25, 1.0])
@pytest.mark.parametrize("block", [1, 3, 8])
def test_folded_monitor_matches_complete_primary_variance(floor, block):
    case, _ = _frozen(floor)
    # Two copies of the same primary contribute cross terms to its variance.
    primary = np.array([4.0, 8.0, 0.0, 1.0, 1.0, 8.0, 0.0, 2.0])
    record = {
        "parent": np.array([3, 2, 0, 3, 5, 4]),
        "weight": np.array([0.5, 0.25, 0.5, 0.25, 0.5, 0.5]),
        "copies": {"mass": np.array([2.0, 8.0, 4.0, 4.0, 2.0, 2.0])},
    }
    values = split_history_values(
        {"cxr": primary}, record, lambda _n, rows: {"cxr": rows["mass"]}, 8
    )["cxr"]
    np.testing.assert_array_equal(values, [6.0, 8.0, 2.0, 3.0, 2.0, 9.0, 0.0, 2.0])
    policy = adaptive_roulette_policy(case, _settings())
    monitor = StoppingMonitor(
        _settings(), lambda start, stop, _: {"cxr": values[start:stop]}, roulette_policy=policy
    )
    for start in range(0, 8, block):
        stop = min(start + block, 8)
        monitor.on_block(start, stop, {})
        if monitor.should_stop(stop):
            break
    status = monitor.observable_status("cxr")
    screen = LineScreen(case, 8)
    screen.mass[:] = values
    screen._select(np.arange(8))
    expected = screen.record()
    assert monitor.record()["realized_electrons"] == 8
    assert status["adaptive_roulette_model"] == ADAPTIVE_ROULETTE_MODEL
    assert status["roulette_added_mass_variance"] == pytest.approx(expected["added_mass_variance"])
    assert status["relative_se"] == pytest.approx(expected["mass_rse_combined"])
    assert status["relative_se_analog"] == pytest.approx(expected["mass_rse_analog"])
    assert status["roulette_primaries_at_floor"] == expected["primaries_at_floor"]


@pytest.mark.parametrize(
    "reference, production, band, passes",
    [
        (0.05, 0.06, BAND, True),
        (0.05, 0.2, BAND, False),
        (0.2, 0.05, BAND, False),
        (0.05, None, BAND, False),
        (0.05, 0.06, (500.0, 7000.0), False),
    ],
)
def test_measured_combined_reconciliation(reference, production, band, passes):
    case, _ = _frozen(0.25)
    case["line_grid_policy"] = _grid_policy("resonance-population")
    sampling = {
        "target_rse": 0.1,
        "stop_reason": "converged",
        "statistics_limited": False,
        "statistics": {
            "cxr": {"adaptive_roulette_model": ADAPTIVE_ROULETTE_MODEL},
            "brem": {"relative_se": 0.01},
        },
    }
    screen = {
        "mass_rse_combined": reference,
        "production_mass_rse_combined": production,
        "screen_band_eV": list(band),
        "scoring_band_eV": [500.0, 2000.0],
    }
    result = reconcile_roulette_precision(sampling, {"line_roulette": screen}, case=case)
    status = result["statistics"]["cxr"]
    assert status["production_relative_se"] == production
    assert status["production_reference_relative_se"] == reference
    assert status["production_screen_band_matches"] == (band == BAND)
    assert result["statistics_limited"] is not passes
    assert result["stop_reason"] == sampling["stop_reason"]
    assert result["statistics"]["brem"] == sampling["statistics"]["brem"]


def test_adaptive_numerics_lower_both_policies_atomically():
    from pyrite.campaign.lowering import _with_run_options
    from pyrite.config import Numerics

    settings = _settings()
    raw = {
        **_case(n_families=2),
        "elastic_model": "elsepa",
        "mosaic_fwhm_rad": None,
        "mosaic_mc_fwhm_rad": None,
    }
    for key in ("mosaic_mc_sampling", "mosaic_route_model", "reflection_selection"):
        raw.pop(key, None)
    case = replace(Case(**raw), Ne=8, Ne_brem=8, adaptive_precision=settings.to_dict())
    policy = LineRoulette.from_dict(_policy(0.25))
    (result,) = _with_run_options(
        [case],
        Numerics(variance_reduction=VarianceReduction(line_roulette=policy, cone_split=POLICY)),
    )
    assert result["line_roulette"] == policy.to_dict()
    assert result["cone_split"] == POLICY.to_dict()


def test_independent_brem_stop_uses_no_line_roulette(monkeypatch):
    from pyrite.montecarlo.runner import independent

    def measure(_case, settings, *, characteristic=False):
        if settings.observables == ("cxr",):
            return lambda start, stop, _: {"cxr": np.where(np.arange(start, stop) < 2, 4.0, 1.0)}
        return lambda start, stop, _: {
            "brem": np.ones(stop - start),
            "characteristic": np.ones(stop - start),
        }

    monkeypatch.setattr(independent, "case_measure", measure)
    case, _ = _frozen(0.25)
    settings = _settings(
        observables=("cxr", "brem"), brem_target_rse=0.3, brem_min_histories=4, brem_max_histories=8
    )
    monitor = independent.case_stopping_monitor(case, settings)
    monitor.on_block(0, 4, {})
    assert not monitor.should_stop(4)
    assert monitor.brem_count == 4
    assert monitor.cxr.observable_status("cxr")["relative_se_roulette"] > 0.0
    brem = monitor.brem.observable_status("brem")
    assert brem["relative_se"] == 0.0
    assert "adaptive_roulette_model" not in brem


@pytest.mark.slow
@pytest.mark.parametrize("bandwidth", [None, "kinematic-ceiling", "resonance-population"])
@pytest.mark.parametrize("floor", [0.25, 1.0])
def test_physical_adaptive_matches_fixed_realized_population(bandwidth, floor):
    settings = _settings(min_histories=32, max_histories=32)
    fixed = {
        **_case(n_families=2),
        "elastic_model": "elsepa",
        "cone_split": POLICY.to_dict(),
        "line_roulette": _policy(floor),
        "Ne": 32,
        "Ne_brem": 32,
        "mosaic_fwhm_rad": None,
        "mosaic_mc_fwhm_rad": None,
    }
    for key in (
        "mosaic_mc_sampling",
        "mosaic_route_model",
        "reflection_selection",
        "line_grid_policy",
    ):
        fixed.pop(key, None)
    if bandwidth is not None:
        fixed["line_grid_policy"] = _grid_policy(bandwidth)
        if bandwidth == "resonance-population":
            fixed["line_grid_policy"]["bandwidth"]["truncation_limit"] = 0.99
    adaptive = {**fixed, "adaptive_precision": settings.to_dict()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        warnings.simplefilter("ignore", CxrYieldStatisticsWarning)
        tp = runner._transport_case(adaptive, transport_core="per-electron")
        out = runner._spectrum_case(adaptive, tp)
        ref = runner._spectrum_case(
            fixed, runner._transport_case(fixed, transport_core="per-electron")
        )
    assert out["cone_split"]["copies"] > 0
    sampling = out["adaptive_sampling"]
    assert sampling["realized_electrons"] == 32
    status = sampling["statistics"]["cxr"]
    screen = out["line_roulette"]
    assert status["relative_se_analog"] == pytest.approx(screen["mass_rse_analog"], rel=SUM_RTOL)
    assert status["relative_se_roulette"] == pytest.approx(
        screen["mass_rse_roulette"], rel=SUM_RTOL
    )
    if bandwidth == "resonance-population":
        assert status["production_relative_se"] == screen["production_mass_rse_combined"]
    else:
        assert status["production_relative_se"] == screen["mass_rse_combined"]
    for key in ("E_grid", "spec", "spec_characteristic", "brem_wide", "brem"):
        np.testing.assert_allclose(out[key], ref[key], rtol=SUM_RTOL, atol=0, err_msg=key)
    for key in ("primaries_scored", "primaries_at_floor", "rows_scored"):
        assert screen[key] == ref["line_roulette"][key]


@pytest.mark.slow
def test_physical_independent_brem_prefix_matches_fixed_realized_pair():
    """Copies outside the brem prefix cannot enter the frozen continuum tally."""
    from tests.montecarlo.runner.test_cone_split_option import _split

    settings = _settings(
        target_rse=1.0,
        min_histories=48,
        max_histories=64,
        observables=("cxr", "brem"),
        brem_target_rse=1.0,
        brem_min_histories=24,
        brem_max_histories=64,
    )
    case = {
        **_split(),
        "E_cut_lines_keV": 29.0,
        "E_cut_brem_keV": 1.0,
        "line_roulette": _policy(0.25),
        "mosaic_fwhm_rad": None,
        "mosaic_mc_fwhm_rad": None,
    }
    for key in ("mosaic_mc_sampling", "mosaic_route_model", "reflection_selection"):
        case.pop(key, None)
    requested = {
        **case,
        "Ne": settings.max_histories,
        "Ne_brem": settings.max_histories,
        "adaptive_precision": settings.to_dict(),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        warnings.simplefilter("ignore", CxrYieldStatisticsWarning)
        tp = runner._transport_case(requested, transport_core="per-electron")
        output = runner._spectrum_case(requested, tp)
        record = output["adaptive_sampling"]
        n, nb = record["realized_electrons"], record["realized_electrons_brem"]
        assert nb < n
        fixed = {**case, "Ne": n, "Ne_brem": nb}
        reference = runner._spectrum_case(
            fixed, runner._transport_case(fixed, transport_core="per-electron")
        )
    split = tp["segs"]["cone_split"]
    parents = split["electron_start"] + split["parent"]
    assert np.any(parents < nb) and np.any(parents >= nb)
    assert "adaptive_roulette_model" not in record["statistics"]["brem"]
    for key in ("spec", "spec_characteristic", "brem_wide", "brem", "E_grid"):
        np.testing.assert_allclose(output[key], reference[key], rtol=SUM_RTOL, atol=0, err_msg=key)
