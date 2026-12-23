"""Frozen weighted populations and physical parity for the combined estimator.

Validation: line-scoring-roulette
Validation: detector-cone-variance-reduction
"""

import warnings

import numpy as np
import pytest

from pyrite._cone_splitting import ConeSplitLowGainWarning
from pyrite._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from pyrite.montecarlo.runner.line_roulette import LineScreen
from pyrite.montecarlo.runner.streamed_scoring import streaming_refusal
from tests.montecarlo.runner.test_adaptive_stopping import _case
from tests.montecarlo.runner.test_cone_split_option import POLICY


def _policy(floor):
    return LineRoulette(floor=floor, pilot_histories=2, model=SPLIT_ROULETTE_MODEL).to_dict()


def _frozen(floor):
    case = {"seed": 7, "cone_split": {}, "line_roulette": _policy(floor)}
    # Parent 2 has no primary rows. Copy IDs deliberately differ from parent IDs.
    segments = {
        "Ne": 6,
        "electron_id": np.array([0, 1, 3, 4, 5]),
        "L_ang": np.array([4.0, 8.0, 1.0, 1.0, 8.0]),
        "cone_split": {
            "electron_start": 0,
            "parent": np.array([3, 2, 0, 3, 5, 4, 6]),
            "weight": np.array([0.5, 0.25, 0.5, 0.25, 0.5, 0.5, 1.0]),
            "copies": {
                "Ne": 7,
                "electron_id": np.arange(7),
                "L_ang": np.array([2.0, 8.0, 4.0, 4.0, 2.0, 2.0, 100.0]),
            },
        },
    }
    return case, segments


def _mock_score(segments, grid, _case, *_args, Ne, truncation_audit=None, **_kwargs):
    masses = np.bincount(segments["electron_id"], weights=segments["L_ang"], minlength=Ne)
    if truncation_audit is not None:
        truncation_audit["electron_mass"] = masses
        truncation_audit["line_mass"] = float(masses.sum())
        if truncation_audit.get("mass_only"):
            return np.zeros_like(grid)
    return np.full_like(grid, masses.sum() / Ne)


@pytest.mark.parametrize("floor", [0.25, 1.0])
@pytest.mark.parametrize("block_size", [1, 2, 6])
def test_complete_parent_mass_and_shared_draw(monkeypatch, floor, block_size):
    monkeypatch.setattr(runner, "_cxr_for_segments", _mock_score)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)
    case, segments = _frozen(floor)
    screen = LineScreen(case, 6)
    grid = np.array([100.0, 200.0])
    audit = {"start_eV": 100.0, "stop_eV": 200.0, "n_electrons": 6}
    result = np.zeros_like(grid)
    ids = segments["electron_id"]
    for start in range(0, 6, block_size):
        stop = min(start + block_size, 6)
        mask = (ids >= start) & (ids < stop)
        block = {
            **segments,
            "electron_id": ids[mask],
            "L_ang": segments["L_ang"][mask],
            "cone_split": {**segments["cone_split"], "parent_range": (start, stop)},
        }
        batch = EmissionBatch(block, grid, case, None, truncation_audit=audit)
        result += screen.score(batch)
    expected = np.array([6.0, 8.0, 2.0, 3.0, 2.0, 9.0])
    np.testing.assert_array_equal(screen.mass, expected)
    np.testing.assert_array_equal(screen.rows, [2, 1, 1, 3, 2, 2])
    np.testing.assert_array_equal(audit["electron_mass"], expected)
    assert audit["line_mass"] == expected.sum()
    np.testing.assert_allclose(result, (expected @ (screen.kept / screen.probability)) / 6)
    assert screen.record()["added_mass_variance"] == pytest.approx(
        (1 / screen.probability - 1) @ expected**2
    )
    if floor == 1.0:
        np.testing.assert_allclose(result, expected.mean())


def test_split_primary_exact_joint_moments(monkeypatch):
    """Enumerate all floor draws, including a parent with two weighted descendants."""
    from itertools import product

    from pyrite.montecarlo.runner import line_roulette

    monkeypatch.setattr(runner, "_cxr_for_segments", _mock_score)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)
    case, segments = _frozen(0.5)
    batch = EmissionBatch(segments, np.array([100.0, 200.0]), case, None)
    estimates = []
    for draws in product((0.25, 0.75), repeat=3):
        monkeypatch.setattr(
            line_roulette, "roulette_uniforms", lambda seed, ids, u=draws: np.array(u)
        )
        screen = LineScreen(case, 6)
        estimates.append(screen.score(batch)[0])
        np.testing.assert_array_equal(screen.probability, [1, 1, 0.5, 0.5, 0.5, 1])
        # Parents 2, 3, 4 each contribute zero or twice their complete
        # mass. Parent 3 has 1 original + 0.5*2 + 0.25*4.
        assert screen.record()["added_mass_variance"] == 2**2 + 3**2 + 2**2
    assert np.mean(estimates) == pytest.approx(30 / 6)
    assert np.var(estimates) == pytest.approx(17 / 6**2)


def test_failed_copy_score_does_not_commit_audit(monkeypatch):
    case, segments = _frozen(0.25)
    grid = np.array([100.0, 200.0])
    audit = {"start_eV": 100.0, "stop_eV": 200.0, "n_electrons": 6}
    batch = EmissionBatch(segments, grid, case, None, truncation_audit=audit)
    screen = LineScreen(case, 6)
    monkeypatch.setattr(runner, "_segments_on_device", lambda rows: rows)

    def fail(rows, energy, selected_case, *args, **kwargs):
        if kwargs["Ne"] == 7 and not (kwargs.get("truncation_audit") or {}).get("mass_only"):
            raise RuntimeError("injected copy scoring failure")
        return _mock_score(rows, energy, selected_case, *args, **kwargs)

    monkeypatch.setattr(runner, "_cxr_for_segments", fail)
    with pytest.raises(RuntimeError, match="injected copy scoring failure"):
        screen.score(batch)
    assert "line_mass" not in audit
    monkeypatch.setattr(runner, "_cxr_for_segments", _mock_score)
    result = screen.score(batch)
    fresh = LineScreen(case, 6)
    expected = fresh.score(EmissionBatch(segments, grid, case, None))
    np.testing.assert_array_equal(result, expected)
    assert screen.record() == fresh.record()
    assert audit["line_mass"] == 30.0


@pytest.mark.parametrize(
    "key",
    [
        "line_grid_policy",
        "reflection_selection",
        "cxr_fiber",
        "mosaic_mc_sampling",
        "layer_radiators",
    ],
)
def test_unqualified_combinations_refused(key):
    case, _ = _frozen(0.5)
    with pytest.raises(ValueError, match=key):
        LineScreen({**case, key: {}}, 6)


def test_live_streaming_admitted_artifact_streaming_refused():
    case, _ = _frozen(0.5)
    assert streaming_refusal(case, live=True) is None
    assert "artifact replay" in streaming_refusal(case)


@pytest.mark.slow
def test_physical_floor_one_matches_split_only():
    case = {
        **_case(n_families=2),
        "elastic_model": "elsepa",
        "cone_split": POLICY.to_dict(),
        "Ne": 32,
        "Ne_brem": 32,
        "mosaic_fwhm_rad": None,
        "mosaic_mc_fwhm_rad": None,
    }
    for key in ("mosaic_mc_sampling", "mosaic_route_model"):
        case.pop(key, None)
    combined = {**case, "line_roulette": _policy(1.0)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
        analog = runner._spectrum_case(case, transport)
        result = runner._spectrum_case(combined, transport)
    assert analog["cone_split"]["copies"] > 0
    for key in ("spec", "spec_characteristic", "brem_wide", "brem"):
        np.testing.assert_allclose(result[key], analog[key], rtol=1e-10, atol=0)
    assert result["line_roulette"]["added_mass_variance"] == 0.0
