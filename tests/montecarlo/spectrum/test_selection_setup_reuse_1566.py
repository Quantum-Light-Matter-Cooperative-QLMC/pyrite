"""Bounded selection setup reuse never caches table-dependent DDCS."""

from types import SimpleNamespace

import numpy as np

from pyrite.montecarlo.spectrum._selection_setup_reuse import (
    bracket_reuse,
    geometry_reuse,
    new_selection_cache,
    selection_setup_scope,
    selection_setup_trial,
)


def _cache(source):
    return new_selection_cache(source, parts=None, groove=None, abs_layers=None)


def test_brackets_check_coordinates_and_axes():
    table = SimpleNamespace(
        atomic_number=6, minimum_incident_energy_keV=1.0, maximum_incident_energy_keV=100.0
    )
    staged = SimpleNamespace(
        table=table, log_incident_energy=np.array([0.0, 1.0]), theta_rad=np.array([0.0, 1.0])
    )
    energy = np.ones(2)
    cosine = np.zeros(2)
    count = 0

    def calculate():
        nonlocal count
        count += 1
        return (np.full(2, count),)

    with selection_setup_trial() as stats, selection_setup_scope(_cache({})):
        a = bracket_reuse(staged, energy, cosine, 0, calculate, np)
        b = bracket_reuse(staged, energy.copy(), cosine.copy(), 0, calculate, np)
        np.testing.assert_array_equal(a[0], b[0])
        cosine[0] = 1.0
        np.testing.assert_array_equal(bracket_reuse(staged, energy, cosine, 0, calculate, np)[0], 2)
        cosine[0] = 0.0
        staged.theta_rad = np.array([0.0, 2.0])
        np.testing.assert_array_equal(bracket_reuse(staged, energy, cosine, 0, calculate, np)[0], 3)
    assert stats["hits"] == {"brackets": 1}
    assert stats["misses"] == {"brackets": 3}


def test_geometry_rejects_different_source_and_indices():
    source = {key: np.ones(4) for key in ("r_mid", "v_hat", "L_ang")}
    source["thickness_ang"] = 10.0
    rows = np.array([0, 1])
    count = 0

    def evaluate(*args, **kwargs):
        nonlocal count
        count += 1
        return (np.full(2, count),)

    def score(segments, indices):
        return geometry_reuse(evaluate, segments, indices, (0.0, 0.0, 1.0), None, None, np)[0]

    with selection_setup_trial() as stats, selection_setup_scope(_cache(source)):
        np.testing.assert_array_equal(score(source, rows), 1)
        np.testing.assert_array_equal(score(dict(source), rows.copy()), 1)
        np.testing.assert_array_equal(score(source, np.array([2, 3])), 2)
        changed = {**source, "r_mid": source["r_mid"].copy()}
        np.testing.assert_array_equal(score(changed, rows), 3)
    assert stats["hits"] == {"geometry": 1}
    np.testing.assert_array_equal(score(source, rows), 4)


def test_budget_and_streamed_refusal():
    with selection_setup_trial(max_bytes=1) as stats:
        assert new_selection_cache({}, parts=lambda: (), groove=None, abs_layers=None) is None
        cache = _cache({})
        assert cache is not None
        for _ in range(2):
            cache.get(("test",), (np.ones(2),), lambda: (np.ones(2),), np)
    assert stats["hits"] == {}
    assert stats["refused"] == {"test": 2}
    assert stats["peak_bytes"] == 0
