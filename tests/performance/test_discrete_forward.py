"""Regression tests for split-invariant discrete workload D draws and moments."""

import runpy
from pathlib import Path

import numpy as np

from pyrite.montecarlo.transport.lineage import keyed_uniforms

_HARNESS = Path(__file__).resolve().parents[2] / "checks/geant4_performance"
_SCORER = runpy.run_path(str(_HARNESS / "discrete_forward.py"))


def test_event_draws_are_invariant_to_chunking_and_selection():
    event_keys = _SCORER["event_keys"]
    owner = np.array([0, 0, 1, 2, 3, 3])
    flight = np.array([4, 4, 4, 4, 7, 7])
    substep = np.array([1, 3, 1, 1, 0, 2])
    full = event_keys(83, 150, 4, owner, flight, substep)
    upper_rows = np.array([5, 3, 4])
    upper = event_keys(83, 152, 2, owner[upper_rows] - 2, flight[upper_rows], substep[upper_rows])
    assert np.unique(full).size == full.size
    np.testing.assert_array_equal(keyed_uniforms(full[upper_rows], 2), keyed_uniforms(upper, 2))
    assert not np.array_equal(full, event_keys(83, 0, 4, owner, flight, substep))


def test_moments_square_after_grouping_photons_by_primary():
    moments = _SCORER["Moments"](2)
    moments.add(np.array([1, 1, 2]), np.array([0, 0, 1]), np.array([11.0, 13.0, 20.0]))
    assert moments.record(5) == {
        "count_sum": [2.0, 1.0],
        "count_sumsq": [4.0, 1.0],
        "energy_keV_sum": [24.0, 20.0],
        "energy_keV_sumsq": [576.0, 400.0],
        "nonzero_primaries": [1, 1],
        "primaries": 5,
    }
