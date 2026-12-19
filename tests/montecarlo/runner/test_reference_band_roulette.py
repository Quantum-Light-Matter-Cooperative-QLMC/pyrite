"""Reference-domain roulette with a separately measured production domain.

Validation: line-scoring-roulette
"""

import numpy as np
import pytest

from pyrite._line_roulette import (
    ADAPTIVE_ROULETTE_MODEL,
    REFERENCE_ROULETTE_MODEL,
    LineRoulette,
    adaptive_roulette_grid_band,
    adaptive_roulette_policy,
)
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.adaptive_roulette import reconcile_roulette_precision
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from pyrite.montecarlo.runner.line_roulette import LineScreen

REFERENCE = (500.0, 8000.0)
REFERENCE_MASS = np.array([4.0, 8.0, 0.0, 2.0, 1.0, 9.0])
SHORT_MASS = np.array([3.0, 5.0, 7.0, 4.0, 2.0, 6.0])
EXTENDED_MASS = np.array([6.0, 5.0, 8.0, 7.0, 2.0, 10.0])


def _case(floor=0.25):
    return {
        "seed": 7,
        "line_roulette": LineRoulette(
            floor=floor, pilot_histories=2, keep_fraction=0.5, model=REFERENCE_ROULETTE_MODEL
        ).to_dict(),
        "line_grid_policy": {
            "bandwidth": {"policy": "resonance-population", "start_eV": 500.0, "stop_eV": 8000.0}
        },
    }


def _settings():
    from pyrite._precision import Precision

    return Precision(target_rse=0.1, min_histories=2, max_histories=6)


def test_reference_model_is_explicit():
    case = _case()
    assert adaptive_roulette_grid_band(case) == REFERENCE
    assert adaptive_roulette_policy(case, _settings()) == LineRoulette.from_dict(
        case["line_roulette"]
    )
    legacy = {**case, "line_roulette": LineRoulette(floor=0.25).to_dict()}
    assert adaptive_roulette_grid_band(legacy) is None
    with pytest.raises(ValueError, match="reference-band model"):
        adaptive_roulette_policy(legacy, _settings())


@pytest.mark.parametrize(
    "key", ["reflection_selection", "cxr_fiber", "mosaic_mc_sampling", "cone_split"]
)
def test_reference_model_rejects_unqualified_domains(key):
    with pytest.raises(ValueError, match=key):
        LineScreen({**_case(), key: {}}, 6)


def test_reference_model_rejects_windowed_grid():
    case = _case()
    case["line_grid_policy"]["windows"] = {}
    with pytest.raises(ValueError, match="non-windowed resonance-population"):
        LineScreen(case, 6)


def _mock_score(segments, grid, _case, *_args, Ne, truncation_audit=None, **_kwargs):
    ids = segments["electron_id"]
    stop = float(grid[-1])
    source = {8000.0: REFERENCE_MASS, 2000.0: SHORT_MASS, 4000.0: EXTENDED_MASS}[stop]
    mass = np.bincount(ids, weights=source[ids], minlength=Ne)
    audit = truncation_audit
    if stop != REFERENCE[1]:
        assert audit is not None and audit["ceiling_eV"] == REFERENCE[1]
    if audit is not None:
        audit["line_mass"] = float(mass.sum())
        if "n_electrons" in audit:
            audit["electron_mass"] = mass
        if audit.get("mass_only"):
            return np.zeros(len(grid))
    return np.full(len(grid), mass.sum() / Ne)


def _score(case, stop, block):
    screen = LineScreen(case, REFERENCE_MASS.size)
    grid = np.linspace(REFERENCE[0], stop, 5)
    audit = {
        "start_eV": REFERENCE[0],
        "stop_eV": stop,
        "ceiling_eV": REFERENCE[1],
        "n_electrons": 6,
    }
    total = np.zeros(grid.size)
    for start in range(0, REFERENCE_MASS.size, block):
        ids = np.arange(start, min(start + block, REFERENCE_MASS.size))
        batch = EmissionBatch(
            {"electron_id": ids, "Ne": 6},
            grid,
            case,
            None,
            electron_limit=6,
            truncation_audit=audit,
            table_cache={},
        )
        total += screen.score(batch)
    return screen, total, audit


@pytest.mark.parametrize("floor", [0.25, 1.0])
@pytest.mark.parametrize("block", [1, 3, 6])
def test_extension_keeps_reference_draws_and_production_audit(monkeypatch, floor, block):
    monkeypatch.setattr(runner, "_cxr_for_segments", _mock_score)
    case = _case(floor)
    short, spectrum, audit = _score(case, 2000.0, block)
    extended, _, extended_audit = _score(case, 4000.0, block)
    np.testing.assert_array_equal(short.probability, extended.probability)
    np.testing.assert_array_equal(short.kept, extended.kept)
    np.testing.assert_array_equal(short.mass, REFERENCE_MASS)
    assert short.threshold == extended.threshold == 6.0
    # The reference has no lines for history 2, but the production axis does.
    assert short.kept[2] and short.probability[2] == 1.0
    np.testing.assert_array_equal(audit["electron_mass"], SHORT_MASS)
    np.testing.assert_array_equal(extended_audit["electron_mass"], EXTENDED_MASS)
    assert audit["line_mass"] == float(SHORT_MASS.sum())
    assert extended_audit["line_mass"] == float(EXTENDED_MASS.sum())
    expected = float(SHORT_MASS[short.kept] @ (1.0 / short.probability[short.kept]))
    np.testing.assert_allclose(spectrum, expected / 6.0)
    record = short.record()
    added = float((1.0 / short.probability - 1.0) @ SHORT_MASS**2)
    assert record["screen_band_eV"] == list(REFERENCE)
    assert record["scoring_band_eV"] == [500.0, 2000.0]
    assert record["production_analog_mass_variance"] == pytest.approx(6 * SHORT_MASS.var(ddof=1))
    assert record["production_added_mass_variance"] == pytest.approx(added)
    assert record["production_line_mass_estimate"] == pytest.approx(expected)
    assert record["production_mass_rse_combined"] == pytest.approx(
        np.sqrt(6.0 * SHORT_MASS.var(ddof=1) + added) / SHORT_MASS.sum()
    )
    if floor == 1.0:
        np.testing.assert_allclose(spectrum, SHORT_MASS.mean())


@pytest.mark.parametrize(
    "reference, actual, passes",
    [(0.05, 0.05, True), (0.2, 0.05, False), (0.05, 0.2, False), (0.05, None, False)],
)
def test_reconciliation_requires_both_domains(reference, actual, passes):
    sampling = {
        "target_rse": 0.1,
        "stop_reason": "converged",
        "statistics_limited": False,
        "statistics": {"cxr": {"adaptive_roulette_model": ADAPTIVE_ROULETTE_MODEL}},
    }
    output = {
        "line_roulette": {
            "mass_rse_combined": reference,
            "production_mass_rse_combined": actual,
            "screen_band_eV": list(REFERENCE),
            "scoring_band_eV": [500.0, 2000.0],
        }
    }
    result = reconcile_roulette_precision(sampling, output, case=_case())
    status = result["statistics"]["cxr"]
    assert status["production_screen_band_matches"]
    assert status["production_reference_relative_se"] == reference
    assert status["production_relative_se"] == actual
    assert status["production_precision_passes"] is passes
    assert result["statistics_limited"] is not passes
    assert result["stop_reason"] == "converged"


@pytest.mark.slow
@pytest.mark.parametrize("floor", [0.5, 1.0])
def test_measured_grid_adaptive_retained_streamed_and_fixed(floor):
    """Physical mass/weight parity on a real measured-bandwidth silicon case."""
    from pyrite._cxr_grid_policy import resolve_cxr_grid_policy
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from tests.montecarlo.runner.test_adaptive_roulette_grid import (
        _assert_roulette_spectrum,
        _automatic_case,
    )
    from tests.montecarlo.spectrum.test_line_roulette import SUM_RTOL, _assert_same_selection

    case = _automatic_case()
    policy = resolve_cxr_grid_policy(
        start_eV=REFERENCE[0], stop_eV=REFERENCE[1], bandwidth_policy="resonance-population"
    ).payload()
    # The test is for estimator parity, not the bandwidth tail acceptance gate.
    policy["bandwidth"]["truncation_limit"] = 0.99
    case.update(line_grid_policy=policy, line_roulette=_case(floor)["line_roulette"])
    transport = runner._transport_case(case, transport_core="per-electron")
    retained = runner._spectrum_case(case, transport)
    fixed = {key: value for key, value in case.items() if key != "adaptive_precision"}
    fixed_transport = runner._transport_case(fixed, transport_core="per-electron")
    reference = runner._spectrum_case(fixed, fixed_transport)
    streamed = run_case_streamed(case, 3, transport_core="per-electron")
    for out in (retained, streamed):
        status = out["adaptive_sampling"]["statistics"]["cxr"]
        screen = out["line_roulette"]
        assert status["production_screen_band_matches"]
        assert status["production_relative_se"] == screen["production_mass_rse_combined"]
        assert status["production_reference_relative_se"] == screen["mass_rse_combined"]
        assert status["relative_se_analog"] == pytest.approx(
            screen["mass_rse_analog"], rel=SUM_RTOL
        )
        assert status["relative_se_roulette"] == pytest.approx(
            screen["mass_rse_roulette"], rel=SUM_RTOL
        )
        _assert_same_selection(screen, reference["line_roulette"])
        _assert_roulette_spectrum(out, reference, streamed=out is streamed)
    if floor == 1.0:
        analog = {key: value for key, value in fixed.items() if key != "line_roulette"}
        analog_out = runner._spectrum_case(analog, fixed_transport)
        np.testing.assert_allclose(reference["spec"], analog_out["spec"], rtol=SUM_RTOL, atol=0)
