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


_SPLIT = runpy.run_path(str(_HARNESS / "forward_split.py"))


def test_isotropic_cone_score_and_exact_uncollided_transmission():
    minimum = 0.94
    grid = np.array([0.0, np.pi / 3, np.pi])
    draws = np.array([[[0.0, 0.0], [0.5, 0.25], [0.9, 0.75]]])
    rays = _SPLIT["_cone_directions"](draws, minimum)
    direction = np.array([[1.0, 0.0, 0.0]])
    weight = _SPLIT["_cone_weights"](
        rays, direction, minimum, grid, np.full((1, 3), 3.0), np.array([12.0 * np.pi])
    )
    np.testing.assert_allclose(np.linalg.norm(rays, axis=2), 1.0, rtol=0, atol=2e-16)
    np.testing.assert_allclose(weight, (1.0 - minimum) / 2.0, rtol=2e-15, atol=0)
    origin = np.array([[0.0, 0.0, 3.0]])
    layers = [(0.0, 9.0, [])]
    survival = _SPLIT["_survival"](origin, rays, layers, 100.0, np.array([[0.2]]))
    np.testing.assert_allclose(survival, np.exp(-1.2 / rays[..., 2]), rtol=2e-15, atol=0)
    # A ray emitted on the exit face sees zero material path.
    vacuum = _SPLIT["_survival"](np.array([[0.0, 0.0, 9.0]]), rays, layers, 100.0, np.ones((1, 1)))
    np.testing.assert_array_equal(vacuum, np.ones_like(vacuum))


def test_weighted_moments_group_all_events_before_squaring():
    moments = _SCORER["Moments"](1)
    moments.add(
        np.array([3, 3, 4]),
        np.zeros(3, dtype=int),
        np.array([10.0, 14.0, 10.0]),
        np.array([0.25, 0.5, 0.25]),
    )
    record = moments.record(8)
    assert record["count_sum"] == [1.0]
    assert record["count_sumsq"] == [0.625]
    assert record["energy_keV_sumsq"] == [96.5]


def test_linear_polar_ddcs_matches_analytic_cone_probability():
    half_angle = 0.35
    grid = np.array([0.0, np.pi / 3, np.pi])
    minimum = np.cos(half_angle)
    intercept, slope = 2.0, 3.0
    density = intercept + slope * grid[None, :]
    total = 2.0 * np.pi * (2.0 * intercept + np.pi * slope)
    draws = np.zeros((1, 4096, 2))
    draws[0, :, 0] = (np.arange(4096) + 0.5) / 4096
    weights = _SPLIT["_cone_weights"](
        _SPLIT["_cone_directions"](draws, minimum),
        np.array([[0.0, 0.0, 1.0]]),
        minimum,
        grid,
        density,
        np.array([total]),
    )
    integral = intercept * (1.0 - minimum) + slope * (np.sin(half_angle) - half_angle * minimum)
    np.testing.assert_allclose(weights.mean(), 2.0 * np.pi * integral / total, rtol=1e-6)


def test_diagnostics_include_empty_blocks_and_group_photons(monkeypatch):
    import pytest

    from pyrite.montecarlo.transport.events import SegmentEvent as Event

    request = dict(
        fine_edges_keV=[10, 300],
        score_floor_keV=10,
        acceptance=dict(half_angle_deg=30, min_cosine=0.866),
        geometry=dict(width_x_mm=10, z_max_mm=0.1),
    )
    scorer = _SCORER["DiagnosticForward"](request, [60], [], {})

    selected = dict(
        electron_id=np.array([0, 0, 1]),
        flight_id=np.array([0, 1, 0]),
        substep_id=np.zeros(3, dtype=int),
        hard_radiative_k_eV=np.array([12000, 13000, 14000]),
        hard_radiative_direction=np.array([[0, 0, 1], [0, 0, 1], [np.sqrt(0.51), 0, 0.7]]),
        r_mid=np.zeros((3, 3)),
        L_ang=np.ones(3),
        v_hat=np.zeros((3, 3)),
    )
    blocks = iter([selected, None])
    monkeypatch.setattr(scorer, "_gather", lambda rows: next(blocks))
    namespace = _SCORER["DiscreteForward"].block.__globals__
    monkeypatch.setitem(namespace, "complete_hard_radiative_events", lambda *a, **kw: None)
    monkeypatch.setitem(
        namespace,
        "scene_first_interactions_cuda",
        lambda *a, **kw: {"layer": np.array([-1, 0, -1])},
    )
    rows = dict(
        electron_id=np.array([1, 0]),
        event_kind=np.array([Event.EXIT_TOP, Event.EXIT_BOTTOM]),
        E_end_keV=np.array([10, 200]),
    )
    scorer.start(33)
    scorer.block(rows, 0, 2)
    scorer.block(rows, 2, 2)
    assert scorer.profile()["event_counts"] == {"candidates": 3, "in_cone": 3}
    stats = scorer.record()["diagnostics"]
    assert stats["transmitted"]["mean"] == stats["backscattered"]["mean"] == 0.5
    assert stats["transmitted_energy_keV"]["mean"] == 100
    assert stats["source_yield"]["mean"] == stats["source_escape_product"]["mean"] == 0.5
    assert stats["escape_yield"]["mean"] == 0.25
    assert stats["escape_yield"]["effective_count"] == 1
    assert stats["escape_yield"]["vov"] == pytest.approx(1 / 3)
    with pytest.raises(RuntimeError, match="terminal"):
        scorer.block(dict(rows, electron_id=np.array([0, 0])), 4, 2)
