"""Draw-independent stopping for fixed-domain line roulette.

Validation: line-scoring-roulette, adaptive-sample-size-stopping
"""

import numpy as np
import pytest

from pyrite._line_roulette import ADAPTIVE_ROULETTE_MODEL, LineRoulette, adaptive_roulette_floor
from pyrite._precision import Precision, _adaptive_sampling_markers
from pyrite.montecarlo.runner.adaptive import StoppingMonitor
from pyrite.montecarlo.runner.adaptive_roulette import roulette_rse_bound


def _settings(**extra):
    return Precision(
        **{
            "target_rse": 0.3,
            "min_histories": 4,
            "max_histories": 64,
            "decision_growth": 1.0,
            "max_history_share": 1.0,
            "min_effective_histories": 0.0,
            "stability_checks": 0,
            **extra,
        }
    )


def _measure(start, stop, _block):
    return {"cxr": np.ones(stop - start)}


def _monitor(floor, block, **extra):
    monitor = StoppingMonitor(_settings(**extra), _measure, roulette_floor=floor)
    for start in range(0, 64, block):
        stop = min(start + block, 64)
        monitor.on_block(start, stop, {})
        if monitor.should_stop(stop):
            break
    return monitor.record()


def test_floor_bound_covers_exact_conditional_variance():
    mass = np.array([1.0, 4.0, 2.0, 10.0])
    p = np.array([1.0, 0.25, 0.25, 1.0])
    ess = mass.sum() ** 2 / (mass @ mass)
    analog = mass.std(ddof=1) / np.sqrt(mass.size) / mass.mean()
    exact = ((1.0 / p - 1.0) @ mass**2) / mass.sum() ** 2
    bound = roulette_rse_bound(analog, ess, float(p.min()))
    assert bound is not None and bound**2 >= analog**2 + exact
    assert roulette_rse_bound(analog, ess, 1.0) == analog
    assert roulette_rse_bound(None, 0.0, 0.25) is None


@pytest.mark.parametrize("block", [1, 7, 16, 64])
def test_constant_analog_mass_still_needs_roulette_precision(block):
    analog = _monitor(None, block)
    unit = _monitor(1.0, block)
    weighted = _monitor(0.25, block)
    assert analog["realized_electrons"] == unit["realized_electrons"] == 4
    assert weighted["realized_electrons"] == 64
    assert weighted["stop_reason"] == "converged"
    status = weighted["statistics"]["cxr"]
    assert status["relative_se_analog"] == 0.0
    assert status["relative_se"] == pytest.approx(np.sqrt(3.0 / 64.0))
    assert status["adaptive_roulette_model"] == ADAPTIVE_ROULETTE_MODEL


def test_pilot_projection_includes_roulette_noise():
    record = _monitor(0.25, 7, pilot_histories=4)
    assert record["pilot"]["relative_se"]["cxr"] == pytest.approx(np.sqrt(3.0 / 4.0))
    assert record["pilot"]["projected_electrons"] == 34
    assert record["realized_electrons"] == 34


@pytest.mark.parametrize(
    "case_extra, settings_extra, match",
    [
        ({"reflection_selection": {}}, {}, "fixed counts"),
        ({"line_grid_policy": {}}, {}, "explicit line grid"),
        ({"mosaic_mc_sampling": {}}, {}, "deterministic orientations"),
        ({"cxr_fiber": {}}, {}, "non-fiber"),
        ({}, {"band_eV": (100.0, 200.0)}, "default monitor band"),
        ({}, {"batch_means_band_eV": (100.0, 200.0)}, "batch-means"),
    ],
)
def test_unqualified_adaptive_routes_refuse(case_extra, settings_extra, match):
    case = {"line_roulette": LineRoulette(floor=0.25).to_dict(), **case_extra}
    with pytest.raises(ValueError, match=match):
        adaptive_roulette_floor(case, _settings(**settings_extra))


def test_adaptive_only_identity_marker():
    settings = _settings().to_dict()
    roulette = LineRoulette(floor=0.25).to_dict()
    plain = _adaptive_sampling_markers(settings)
    assert _adaptive_sampling_markers(None, roulette) == {}
    assert _adaptive_sampling_markers(settings, roulette) == {
        **plain,
        "adaptive_roulette_model": ADAPTIVE_ROULETTE_MODEL,
    }


def test_limit_remains_visible_if_roulette_bound_cannot_pass():
    record = _monitor(0.25, 7, target_rse=0.01)
    assert record["realized_electrons"] == 64
    assert record["statistics_limited"]
    assert not record["statistics"]["cxr"]["passes"]["relative_se"]


def test_independent_brem_monitor_is_not_inflated(monkeypatch):
    from pyrite.montecarlo.runner import independent

    def measure(_case, settings):
        name = settings.observables[0]
        return lambda start, stop, _block: {name: np.ones(stop - start)}

    monkeypatch.setattr(independent, "case_measure", measure)
    settings = _settings(
        observables=("cxr", "brem"),
        brem_target_rse=0.3,
        brem_min_histories=4,
        brem_max_histories=64,
    )
    case = {"line_roulette": LineRoulette(floor=0.25).to_dict()}
    monitor = independent.case_stopping_monitor(case, settings)
    monitor.on_block(0, 4, {})
    assert not monitor.should_stop(4)
    assert monitor.brem_count == 4
    assert monitor.cxr.observable_status("cxr")["relative_se"] > settings.target_rse
    brem = monitor.brem.observable_status("brem")
    assert brem["relative_se"] == 0.0
    assert "adaptive_roulette_model" not in brem
