"""Exact-zero support is opt-in, covered and selection-only."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._selection_zero_share import (
    selection_share_scope,
    zero_share_spectrum,
    zero_share_trial,
)


def _call(*, ddcs=None, covered=True, length=None, band=None, plasma=0.0):
    energy = np.array([10.0, 20.0])
    length = np.ones(2) if length is None else length
    path = np.ones((2, 1))
    grid = np.array([100.0, 1000.0])
    ddcs = np.zeros((2, 3, 4)) if ddcs is None else ddcs
    staged = {"C": SimpleNamespace(table=SimpleNamespace(scaled_ddcs_mb_sr=ddcs))}
    return zero_share_spectrum(
        [("C", 0.1)],
        staged,
        {"C": covered},
        rows=(energy, length, np.ones(2), path, path),
        photons=(grid, np.ones(2), []),
        options=("bremslib", plasma, band, None, 2, None),
        xp=np,
    )


def test_scope_and_exact_zero():
    assert _call() is None
    with zero_share_trial() as stats:
        assert _call() is None
        with selection_share_scope(True):
            np.testing.assert_array_equal(_call(), np.zeros(2))
        assert _call() is None
    assert stats == {"zero_support": 1}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"covered": False},
        {"ddcs": np.ones((2, 3, 4))},
        {"length": np.array([1.0, np.nan])},
        {"band": np.ones(2)},
        {"plasma": 1.0},
    ],
)
def test_refuse_without_changing_original_route(kwargs):
    with zero_share_trial() as stats, selection_share_scope(True):
        assert _call(**kwargs) is None
    assert sum(stats.values()) == 1
    assert "zero_support" not in stats
