"""Execution-only timing and unused spectral reduction removal (#1566)."""

import numpy as np
import pytest

from pyrite.montecarlo.runner import reflection_cutoff as rc
from pyrite.montecarlo.runner._selection_profile import selection_call, selection_profile


def test_mass_path_does_not_read_weights():
    class Unused:
        def __matmul__(self, other):
            pytest.fail("exact mass path must not calculate unused dot product")

    assert rc._density_yield(Unused(), None, lambda: 2.0) == 0.0
    assert rc._density_yield(np.array([1.0, 2.0]), np.array([3.0, 4.0]), None) == 11.0


def test_selection_profile_nested_scopes():
    fences = []
    with selection_profile(synchronize=lambda: fences.append(1)) as outer:
        assert selection_call("one", sum, [1, 2]) == 3
        with selection_profile() as inner:
            assert selection_call("two", sum, [3]) == 3
        assert selection_call("one", sum, [4]) == 4
    assert set(outer) == {"one"}
    assert outer["one"]["calls"] == 2
    assert inner["two"]["calls"] == 1
    assert len(fences) == 4
    selection_call("one", sum, [5])
    assert outer["one"]["calls"] == 2


def test_mass_selection_keeps_spectrum_and_decision(monkeypatch):
    shells = [(1.0, [(1, 0, 0)]), (2.0, [(2, 0, 0)]), (3.0, [(3, 0, 0)])]
    monkeypatch.setattr(rc, "iter_reflection_shells", lambda *a: iter(shells))
    case = {"crystal": "Si", "B_ang2": 0.0, "hkl_list": []}
    grid = np.array([1.0, 2.0])
    weights = np.array([1.0, 1.0])
    mass = [0.0]

    def score(pilot, axis):
        density = np.full(axis.shape, 10.0 ** (-pilot["hkl_list"][0][0]))
        mass[0] += float(density @ weights)
        return density

    reference = rc.select_case_reflections(case, score, 0.01, grid, weights)
    mass[0] = 0.0
    with selection_profile() as stats:
        candidate = rc.select_case_reflections(
            case, score, 0.01, grid, weights, shell_mass=lambda: mass[0]
        )
    assert candidate[0] == reference[0]
    assert candidate[1][0].hkl_list == reference[1][0].hkl_list
    np.testing.assert_allclose(candidate[2], reference[2], rtol=0, atol=0)
    assert stats["pilot_score"]["calls"] == 3
