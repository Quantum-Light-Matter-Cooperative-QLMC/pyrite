"""Bounded spacing selection: exact-width certification and restart state."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._bounded_spacing import (
    BracketSamples,
    SpacingRefusal,
    WidthHistogram,
)


def _reference(width, weight, limit):
    order = np.argsort(width, kind="stable")
    w, t = width[order], weight[order]
    cumulative = np.cumsum(t)
    total = cumulative[-1]
    value = w[np.searchsorted(cumulative, limit * total)]
    return value, t[w < value].sum() / total, len(w)


@pytest.mark.parametrize("tied", [False, True])
def test_bounded_spacing_matches_stable_sort_across_restart(tied):
    rng = np.random.default_rng(1527)
    width = np.exp(rng.uniform(-3, 8, 30_001))
    if tied:
        width = np.round(width, 2)
    weight = np.exp(rng.uniform(-6, 4, width.size))
    limit = 0.001
    hist = WidthHistogram()
    hist.add(width[:8000], weight[:8000])
    hist = WidthHistogram.restore(hist.snapshot())
    hist.add(width[8000:], weight[8000:])
    assert hist.nbytes == 1 << 20
    plan = hist.bracket(limit)
    collector = BracketSamples(plan)
    collector.add(width[:12_345], weight[:12_345])
    collector = BracketSamples.restore(collector.snapshot())
    collector.add(width[12_345:], weight[12_345:])
    result = collector.resolve()
    expected = _reference(width, weight, limit)
    assert result[0] == expected[0]
    assert result[1] == pytest.approx(expected[1], abs=1e-13)
    assert result[2] == expected[2]
    assert collector.nbytes == 16 * plan.kept


def test_bounded_spacing_refuses_over_cap():
    hist = WidthHistogram()
    hist.add(np.ones(100), np.ones(100))
    with pytest.raises(SpacingRefusal, match="cap"):
        hist.bracket(0.001, cap=99)


def test_bounded_spacing_refuses_changed_replay():
    width = np.arange(1.0, 1000.0)
    weight = np.ones_like(width)
    hist = WidthHistogram()
    hist.add(width, weight)
    collector = BracketSamples(hist.bracket(0.001))
    collector.add(width[:-1], weight[:-1])
    with pytest.raises(SpacingRefusal, match="population changed"):
        collector.resolve()


def test_bounded_spacing_refuses_ambiguous_crossing():
    width = np.array([1.0, 2.0])
    weight = np.ones_like(width)
    hist = WidthHistogram()
    hist.add(width, weight)
    collector = BracketSamples(hist.bracket(0.5))
    collector.add(width, weight)
    with pytest.raises(SpacingRefusal, match="distinct widths"):
        collector.resolve()


def test_bounded_spacing_refuses_non_fp64():
    hist = WidthHistogram()
    with pytest.raises(SpacingRefusal, match="FP64"):
        hist.add(np.ones(4, dtype=np.float32), np.ones(4))
