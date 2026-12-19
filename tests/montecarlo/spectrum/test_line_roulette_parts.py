"""One roulette draw over a partitioned incoherent line tally.

Validation: line-scoring-roulette
"""

from dataclasses import replace

import numpy as np
import pytest

from pyrite._line_roulette import LineRoulette
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from pyrite.montecarlo.runner.line_roulette import LineScreen

# The two reflection parts favor different primaries. A decision on either
# part alone would classify a nonzero contributor in the wrong stratum.
MASSES = np.array([[2.0, 1.0, 0.0, 8.0, 0.0, 1.0], [2.0, 3.0, 8.0, 0.0, 0.0, 1.0]])
N = MASSES.shape[1]
CASE = {"seed": 7, "line_roulette": LineRoulette(floor=0.5, pilot_histories=2).to_dict()}
PARTS = tuple({**CASE, "test_part": part} for part in range(2))


@pytest.fixture
def batch(monkeypatch, request):
    contributions = getattr(request, "param", MASSES)

    def score(segments, grid, case, *_args, Ne, truncation_audit=None, **_kwargs):
        part = case["test_part"]
        ids = segments["electron_id"]
        masses = np.bincount(ids, weights=contributions[part, ids], minlength=Ne)
        total = float(masses.sum())
        values = np.zeros(grid.shape)
        if truncation_audit is not None:
            truncation_audit.update(electron_mass=masses, line_mass=total)
            if "band_eV" in truncation_audit:
                truncation_audit["band_mass"] = total / 2
        else:
            values[part] = total / Ne
        return values

    monkeypatch.setattr(runner, "_cxr_for_segments", score)
    return EmissionBatch(
        {"electron_id": np.arange(N)},
        np.array([100.0, 200.0]),
        CASE,
        np.array([0.0, 0.0, 1.0]),
        electron_limit=N,
        truncation_audit={
            "start_eV": 100.0,
            "stop_eV": 200.0,
            "band_eV": (100.0, 200.0),
            "n_electrons": N,
        },
    )


def test_parts_share_one_selection_and_analog_audit(batch):
    screen = LineScreen(CASE, N)
    values = screen.score_parts(batch, PARTS)
    mass = MASSES.sum(axis=0)
    np.testing.assert_array_equal(screen.mass, mass)
    assert screen.threshold == 4.0
    np.testing.assert_array_equal(screen.probability, [1.0, 1.0, 1.0, 1.0, 1.0, 0.5])
    np.testing.assert_array_equal(screen.rows, np.ones(N, dtype=int))
    expected = MASSES @ (screen.kept / screen.probability) / N
    np.testing.assert_allclose(values, expected, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(batch.truncation_audit["electron_mass"], mass)
    assert batch.truncation_audit["line_mass"] == mass.sum()
    assert batch.truncation_audit["band_mass"] == mass.sum() / 2

    record = screen.record()
    added = (1 / screen.probability - 1) @ mass**2
    analog = N * np.var(mass, ddof=1)
    assert record["added_mass_variance"] == pytest.approx(added)
    assert record["analog_mass_variance"] == pytest.approx(analog)
    assert record["mass_units"] == "photons/sr"
    assert record["mass_normalization"] == "whole-profile sum over incident primaries"
    assert record["mass_rse_analog"] == pytest.approx(np.sqrt(analog) / mass.sum())
    assert record["mass_rse_roulette"] == pytest.approx(np.sqrt(added) / mass.sum())
    assert record["mass_rse_combined"] == pytest.approx(np.sqrt(analog + added) / mass.sum())


def test_parts_are_block_and_order_invariant(batch):
    joined = LineScreen(CASE, N)
    expected = joined.score_parts(replace(batch, truncation_audit=None), PARTS)
    streamed = LineScreen(CASE, N)
    actual = np.zeros_like(expected)
    for ids in (np.arange(2), np.arange(2, 5), np.arange(5, N)):
        block = replace(batch, segments={"electron_id": ids}, truncation_audit=None)
        actual += streamed.score_parts(block, reversed(PARTS))
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(streamed.mass, joined.mass)
    np.testing.assert_array_equal(streamed.kept, joined.kept)
    assert streamed.record() == joined.record()


def test_failed_part_does_not_commit_the_audit(batch, monkeypatch):
    score = runner._cxr_for_segments

    def fail(segments, grid, case, *args, **kwargs):
        if case["test_part"] == 1 and kwargs.get("truncation_audit") is None:
            raise RuntimeError("injected scoring failure")
        return score(segments, grid, case, *args, **kwargs)

    screen = LineScreen(CASE, N)
    monkeypatch.setattr(runner, "_cxr_for_segments", fail)
    with pytest.raises(RuntimeError, match="injected scoring failure"):
        screen.score_parts(batch, PARTS)
    assert "line_mass" not in batch.truncation_audit
    monkeypatch.setattr(runner, "_cxr_for_segments", score)
    screen.score_parts(batch, PARTS)
    assert batch.truncation_audit["line_mass"] == MASSES.sum()


def test_undefined_mass_rse_is_not_zero():
    screen = LineScreen(CASE, 1)
    record = screen.record()
    assert record["analog_mass_variance"] is None
    assert record["mass_rse_analog"] is None
    assert record["mass_rse_roulette"] is None
    assert record["mass_rse_combined"] is None
    screen.mass[0] = 1.0
    record = screen.record()
    assert record["analog_mass_variance"] is None
    assert record["mass_rse_analog"] is None
    assert record["mass_rse_roulette"] == 0.0
    assert record["mass_rse_combined"] is None


WEAK = np.array([[4.0, 4.0, 8.0, 8.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1e-7]])


@pytest.mark.parametrize("batch", [WEAK], indirect=True)
def test_weak_feature_replicates_share_the_whole_primary_draw(batch):
    # The only low-stratum primary carries a bright line and a weak satellite.
    # With p=1/2 the satellite toggles between zero and twice its mean.
    repeats = 1024
    samples = np.empty((repeats, 2))
    for seed in range(repeats):
        screen = LineScreen({**CASE, "seed": seed}, N)
        samples[seed] = screen.score_parts(replace(batch, truncation_audit=None), PARTS)
    mean = WEAK.sum(axis=1) / N
    satellite = WEAK[:, -1] / N
    # Both bins must contain exactly the same signed fluctuation.
    signs = np.where(samples[:, 1] > 0, 1, -1)
    np.testing.assert_allclose(samples, mean + signs[:, None] * satellite, rtol=1e-14, atol=0)
    # Five standard errors for a fair draw. The variance deficit for this
    # two-point population is exactly the squared sample-mean error.
    assert np.all(np.abs(samples.mean(axis=0) - mean) < 5 * satellite / np.sqrt(repeats))
    np.testing.assert_allclose(samples.var(axis=0), satellite**2, rtol=25 / repeats, atol=0)
