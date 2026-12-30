"""Automatic axes preserve the complete weighted primary roulette estimator.

Validation: line-scoring-roulette
Validation: detector-cone-variance-reduction
Validation: line-grid-resonance-bandwidth
"""

import warnings

import numpy as np
import pytest

from pyrite._cone_splitting import ConeSplitLowGainWarning
from pyrite._cxr_grid_policy import (
    CxrGridToleranceError,
    CxrGridTruncationWarning,
    resolve_cxr_grid_policy,
)
from pyrite._line_roulette import reference_roulette_band
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.bandwidth_fallback import spectrum_with_bandwidth_fallback
from pyrite.montecarlo.runner.case_driver import case_spectrum_inputs
from pyrite.montecarlo.runner.cxr_grid import cxr_truncation_audit
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from pyrite.montecarlo.runner.line_roulette import LineScreen
from tests.helpers.runner import interpreted_cpu
from tests.montecarlo.runner.test_adaptive_stopping import _case
from tests.montecarlo.runner.test_cone_split_option import POLICY
from tests.montecarlo.runner.test_split_line_roulette import _frozen, _policy
from tests.montecarlo.runner.test_split_line_roulette import _mock_score as _fixed_score
from tests.montecarlo.spectrum.test_line_roulette import SUM_RTOL

BAND = (500.0, 8000.0)
WEIGHTED_MASS = np.array([6.0, 8.0, 2.0, 3.0, 2.0, 9.0])
REFERENCE_MASS = np.array([6.0, 8.0, 0.0, 3.0, 2.0, 9.0])


def _grid_policy(policy):
    return resolve_cxr_grid_policy(
        start_eV=BAND[0], stop_eV=BAND[1], bandwidth_policy=policy
    ).payload()


def _physical_case(bandwidth, floor=None):
    """Replay the same split population on the grid, adaptive and streamed paths."""
    # Keep all 32 parents and real split copies on both sides of a block
    # boundary. Only shorten the interpreted transport for automatic grids.
    short = bandwidth is not None and interpreted_cpu()
    case = {
        **_case(n_families=2, thickness_ang=2500.0 if short else 1e4),
        "elastic_model": "elsepa",
        "cone_split": POLICY.to_dict(),
        "Ne": 32,
        "Ne_brem": 32,
        "mosaic_fwhm_rad": None,
        "mosaic_mc_fwhm_rad": None,
    }
    if short:
        case["seed"] = 2  # split parents 5, 14, 19, 20 and 28
    if floor is not None:
        case["line_roulette"] = _policy(floor)
    for key in (
        "mosaic_mc_sampling",
        "mosaic_route_model",
        "reflection_selection",
        "line_grid_policy",
    ):
        case.pop(key, None)
    if bandwidth is not None:
        case["line_grid_policy"] = _grid_policy(bandwidth)
        if bandwidth == "resonance-population":
            # Test parity independently of truncation acceptance.
            case["line_grid_policy"]["bandwidth"]["truncation_limit"] = 0.99
    return case


def _mock_score(segments, grid, _case, *_args, Ne, truncation_audit=None, **_kwargs):
    ids = segments["electron_id"]
    stop = float(grid[-1])
    values = segments["L_ang"].copy()
    audit = truncation_audit
    if stop == BAND[1]:
        # A copy-only parent has zero reference mass but positive production mass.
        if Ne == 7:
            values[ids == 1] = 0.0
        assert audit is not None and "ceiling_eV" not in audit
    else:
        values *= {2000.0: 2.0, 4000.0: 3.0}[stop]
        assert audit is not None and audit["ceiling_eV"] == BAND[1]
    masses = np.bincount(ids, weights=values, minlength=Ne)
    total = float(masses.sum())
    if audit is not None:
        audit["line_mass"] = total
        audit["mass_above"] = total / 4.0
        audit["mass_below"] = total / 8.0
        if "n_electrons" in audit:
            audit["electron_mass"] = masses
        if "extension_stops_eV" in audit:
            audit["mass_above_extension"] = total * np.array([0.2, 0.1])
        if audit.get("mass_only"):
            return np.zeros_like(grid)
    return np.full_like(grid, total / Ne)


def _score(case, segments, stop, block_size, *, with_audit=True):
    screen = LineScreen(case, 6)
    grid = np.linspace(BAND[0], stop, 5)
    audit = None
    if with_audit:
        audit = cxr_truncation_audit(case, grid, n_electrons=6)
        audit["extension_stops_eV"] = np.array([stop + 100.0, BAND[1]])
    total = np.zeros_like(grid)
    ids = segments["electron_id"]
    for start in range(0, 6, block_size):
        end = min(start + block_size, 6)
        mask = (ids >= start) & (ids < end)
        block = {
            **segments,
            "electron_id": ids[mask],
            "L_ang": segments["L_ang"][mask],
            "cone_split": {**segments["cone_split"], "parent_range": (start, end)},
        }
        total += screen.score(EmissionBatch(block, grid, case, None, truncation_audit=audit))
    return screen, total, audit


@pytest.mark.parametrize("floor", [0.25, 1.0])
@pytest.mark.parametrize("block_size", [1, 3, 6])
def test_measured_extension_preserves_weighted_parent_draws(monkeypatch, floor, block_size):
    monkeypatch.setattr(runner, "_cxr_for_segments", _mock_score)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)
    case, segments = _frozen(floor)
    case["line_grid_policy"] = _grid_policy("resonance-population")
    assert reference_roulette_band(case) == BAND
    short, spec, audit = _score(case, segments, 2000.0, block_size)
    extended, wide, wide_audit = _score(case, segments, 4000.0, block_size)
    np.testing.assert_array_equal(short.mass, REFERENCE_MASS)
    np.testing.assert_array_equal(short.probability, extended.probability)
    np.testing.assert_array_equal(short.kept, extended.kept)
    assert short.threshold == extended.threshold
    assert short.kept[2] and short.probability[2] == 1.0
    for screen, spectrum, physical, factor in (
        (short, spec, audit, 2.0),
        (extended, wide, wide_audit, 3.0),
    ):
        masses = WEIGHTED_MASS * factor
        total = float(masses.sum())
        expected = float(masses @ (screen.kept / screen.probability))
        added = float((1.0 / screen.probability - 1.0) @ masses**2)
        np.testing.assert_array_equal(physical["electron_mass"], masses)
        assert physical["line_mass"] == total
        assert physical["mass_above"] == total / 4.0
        assert physical["mass_below"] == total / 8.0
        np.testing.assert_allclose(physical["mass_above_extension"], total * np.array([0.2, 0.1]))
        np.testing.assert_allclose(spectrum, expected / 6.0)
        record = screen.record()
        assert record["screen_band_eV"] == list(BAND)
        assert record["production_added_mass_variance"] == pytest.approx(added)
        assert record["production_line_mass_analog"] == total
        assert record["production_line_mass_estimate"] == pytest.approx(expected)
        assert record["production_mass_rse_combined"] == pytest.approx(
            np.sqrt(6 * masses.var(ddof=1) + added) / total
        )
    # An extension must allocate a fresh production screen, even with invariant draws.
    new_grid = np.linspace(BAND[0], 4000.0, 5)
    with pytest.raises(ValueError, match="fresh screen"):
        short.score(EmissionBatch(segments, new_grid, case, None))


def test_measured_reline_without_caller_audit(monkeypatch):
    monkeypatch.setattr(runner, "_cxr_for_segments", _mock_score)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)
    case, segments = _frozen(0.25)
    case["line_grid_policy"] = _grid_policy("resonance-population")
    ref, expected, _ = _score(case, segments, 2000.0, 6)
    got, actual, _ = _score(case, segments, 2000.0, 6, with_audit=False)
    np.testing.assert_array_equal(actual, expected)
    assert got.record() == ref.record()


@pytest.mark.parametrize("floor", [0.25, 1.0])
def test_kinematic_grid_uses_one_weighted_mass_domain(monkeypatch, floor):
    monkeypatch.setattr(runner, "_cxr_for_segments", _fixed_score)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)
    case, segments = _frozen(floor)
    case["line_grid_policy"] = _grid_policy("kinematic-ceiling")
    screen = LineScreen(case, 6)
    grid = np.linspace(*BAND, 5)
    result = screen.score(EmissionBatch(segments, grid, case, None))
    assert screen.reference_band is None
    assert screen.record()["screen_band_eV"] == list(BAND)
    assert "production_line_mass_analog" not in screen.record()
    np.testing.assert_array_equal(screen.mass, WEIGHTED_MASS)
    np.testing.assert_allclose(result, WEIGHTED_MASS @ (screen.kept / screen.probability) / 6)


def test_fallback_uses_fresh_screen_with_same_reference_decisions(monkeypatch):
    from pyrite.montecarlo.runner import cxr_grid

    monkeypatch.setattr(runner, "_cxr_for_segments", _mock_score)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)
    case, segments = _frozen(0.25)
    policy = _grid_policy("resonance-population")
    # Only defaulted measured policies are eligible for fallback.
    policy.get("sources", {}).pop("bandwidth", None)
    case.update(line_grid_policy=policy, name="frozen", E0_keV=30.0, _spectrum_phase_cache={})
    tp = {
        "segs": segments,
        "n_hat": None,
        "groove": None,
        "Ne_lines": 6,
        "E_grid": np.linspace(BAND[0], 2000.0, 5),
    }
    seen = []

    def resolve(fallback_case, *_args):
        band = fallback_case["line_grid_policy"]["bandwidth"]
        assert band["policy"] == "kinematic-ceiling"
        return np.linspace(band["start_eV"], band["stop_eV"], 5), {
            "bandwidth_policy": band["policy"]
        }

    def score(active_case, active_tp):
        assert active_case["line_grid_policy"]["bandwidth"]["policy"] == "resonance-population"
        cache = active_case["_spectrum_phase_cache"]
        screen = cache.setdefault("line_screen", LineScreen(active_case, 6))
        grid = active_tp["E_grid"]
        result = screen.score(EmissionBatch(segments, grid, active_case, None))
        seen.append(screen)
        if len(seen) == 1:
            error = CxrGridToleranceError("injected measured bandwidth refusal")
            error.truncation_record = {
                "start_eV": BAND[0],
                "stop_eV": 2000.0,
                "upper_fraction_bound": 0.25,
                "truncation_limit": 0.01,
                "extension_stop_eV": 4000.0,
            }
            raise error
        return result

    monkeypatch.setattr(cxr_grid, "resolve_cxr_grid", resolve)
    with pytest.warns(CxrGridTruncationWarning, match="extended axis"):
        result, _, final_tp = spectrum_with_bandwidth_fallback(score, case, tp)
    assert len(seen) == 2 and seen[0] is not seen[1]
    np.testing.assert_array_equal(seen[0].kept, seen[1].kept)
    np.testing.assert_array_equal(seen[0].probability, seen[1].probability)
    assert final_tp["E_grid"][-1] == 4000.0
    expected = 3.0 * WEIGHTED_MASS @ (seen[1].kept / seen[1].probability) / 6
    np.testing.assert_allclose(result, expected)


def test_windowed_split_roulette_refused():
    case, _ = _frozen(0.5)
    case["line_grid_policy"] = {**_grid_policy("kinematic-ceiling"), "windows": {}}
    with pytest.raises(ValueError, match="non-windowed"):
        LineScreen(case, 6)


@pytest.mark.parametrize("bandwidth", ["kinematic-ceiling", "resonance-population"])
@pytest.mark.slow
def test_automatic_grid_floor_one_matches_split_only(bandwidth):
    case = _physical_case(bandwidth)
    combined = {**case, "line_roulette": _policy(1.0)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        tp = runner._transport_case(case, transport_core="per-electron")
        plain = runner._spectrum_case(case, tp)
        inputs = case_spectrum_inputs(combined, tp["segs"], 32, 32)
        result = runner._spectrum_case(combined, {**tp, **inputs})
    assert plain["cone_split"]["copies"] > 0
    np.testing.assert_array_equal(result["E_grid"], plain["E_grid"])
    for key in ("spec", "spec_characteristic", "brem_wide", "brem"):
        np.testing.assert_allclose(result[key], plain[key], rtol=SUM_RTOL, atol=0)
    record = result["line_roulette"]
    assert record["added_mass_variance"] == 0.0
    if bandwidth == "resonance-population":
        assert record["production_added_mass_variance"] == 0.0
        assert record["production_line_mass_analog"] == pytest.approx(
            record["production_line_mass_estimate"], rel=SUM_RTOL
        )
    else:
        assert "production_line_mass_analog" not in record
