"""Energy-dependent ``resonance-local`` line spacing (issue #192).

Pins the halo rule of ``local_spacing_seeds`` -- every measured line narrower
than the backbone is resolved inside a halo whose extent bounds the line's
out-of-window mass -- and the runner's measured local grid built from
collected production lines.
"""

import numpy as np
import pytest

from pyrite._cxr_grid_policy import (
    DEFAULT_LOCAL_HALO_LIMIT,
    LOCAL_RESOLUTION_POLICY,
    RESONANCE_BANDWIDTH_POLICY,
    RESONANCE_CXR_GRID_POLICY_SCHEMA,
    CxrGridToleranceError,
    resolve_cxr_grid_policy,
)
from pyrite.montecarlo.runner.cxr_grid import _measured_cxr_grid
from pyrite.montecarlo.spectrum.cxr_seeds import (
    LOCAL_SPACING_SOURCE,
    ResonancePopulation,
    local_spacing_seeds,
)

_HALO = 1e-4


def _population(energy, width, weight=None):
    energy = np.atleast_1d(np.asarray(energy, dtype=float))
    width = np.broadcast_to(np.asarray(width, dtype=float), energy.shape).copy()
    weight = np.ones_like(energy) if weight is None else np.asarray(weight, dtype=float)
    return ResonancePopulation("(0 0 2)", energy, weight, width)


def _seeds(energies, widths, *, start=50.0, stop=20_000.0, floor=0.5, backbone=3.0):
    return local_spacing_seeds(
        [_population(energies, widths)],
        start_eV=start,
        stop_eV=stop,
        floor_spacing_eV=floor,
        max_spacing_eV=backbone,
        halo_limit=_HALO,
        bin_eV=100.0,
    )


def _halo_extent(width):
    return width / (np.pi**2 * _HALO)


def test_isolated_narrow_line_gets_a_halo_and_a_core():
    seeds, summary = _seeds([7000.0], [2.0])
    assert len(seeds) == 3 == summary["windows"]
    assert summary["narrow_lines"] == 1 == summary["cored_lines"]
    assert {seed.source for seed in seeds} == {LOCAL_SPACING_SOURCE}
    # 100 eV bins round the halo E_res +- w / (pi**2 halo_limit) outward.
    lo = 50.0 + 100.0 * np.floor((7000.0 - _halo_extent(2.0) - 50.0) / 100.0)
    hi = 50.0 + 100.0 * np.ceil((7000.0 + _halo_extent(2.0) - 50.0) / 100.0)
    assert seeds[0].centre_eV == lo
    assert seeds[-1].centre_eV + seeds[-1].above_eV == pytest.approx(hi)
    assert all(seed.below_eV == 0.0 for seed in seeds)
    # Halo no coarser than w; the core bin (E_res +- 10 w) no coarser than w / 2.
    assert [seed.spacing_eV for seed in seeds] == [2.0, 1.0, 2.0]
    core = seeds[1]
    assert core.centre_eV <= 7000.0 - 20.0 and core.centre_eV + core.above_eV >= 7000.0 + 20.0


def test_lines_as_wide_as_the_backbone_get_only_a_core():
    """#192 verification: a spacing join inside a wide line's core costs up to
    ~1e-2 of its mass, so lines below twice the backbone get an h <= w/2 core."""
    seeds, summary = _seeds([7000.0, 9000.0], [3.0, 10.0])
    assert summary["narrow_lines"] == 0
    assert summary["cored_lines"] == 1
    assert [(seed.centre_eV, seed.above_eV, seed.spacing_eV) for seed in seeds] == [
        (6950.0, 100.0, 1.0)
    ]


def test_lines_twice_the_backbone_seed_nothing():
    seeds, summary = _seeds([9000.0], [6.0])
    assert seeds == []
    assert summary["cored_lines"] == 0
    assert summary["windows"] == 0


def test_lines_narrower_than_the_floor_hold_the_floor():
    seeds, _ = _seeds([7000.0], [0.1])
    assert [seed.spacing_eV for seed in seeds] == [0.5]


def test_halos_outside_the_band_seed_nothing():
    seeds, summary = _seeds([30.0, 100_000.0], [0.01, 1.0])
    assert seeds == []
    assert summary["windows"] == 0


def test_empty_population_seeds_nothing():
    seeds, summary = local_spacing_seeds(
        [_population([], 1.0)],
        start_eV=50.0,
        stop_eV=1000.0,
        floor_spacing_eV=0.5,
        max_spacing_eV=3.0,
        halo_limit=_HALO,
    )
    assert seeds == []
    assert summary["windows"] == 0


def test_overlapping_halos_take_the_finest_level():
    seeds, _ = _seeds([7000.0, 7050.0], [2.0, 0.6])
    assert [seed.spacing_eV for seed in seeds] == [2.0, 0.5, 2.0]
    fine = seeds[1]
    assert fine.centre_eV <= 7050.0 - _halo_extent(0.6)
    assert fine.centre_eV + fine.above_eV >= 7050.0 + _halo_extent(0.6)


def test_invalid_spacing_and_halo_arguments_raise():
    with pytest.raises(ValueError, match="floor_spacing_eV"):
        _seeds([7000.0], [1.0], floor=0.0)
    with pytest.raises(ValueError, match="halo_limit"):
        local_spacing_seeds(
            [_population(7000.0, 1.0)],
            start_eV=50.0,
            stop_eV=1000.0,
            floor_spacing_eV=0.5,
            max_spacing_eV=3.0,
            halo_limit=1.0,
        )


def _local_policy(**per_call):
    return resolve_cxr_grid_policy(
        start_eV=50.0,
        stop_eV=100_000.0,
        per_call={
            "bandwidth": RESONANCE_BANDWIDTH_POLICY,
            "resolution": LOCAL_RESOLUTION_POLICY,
            "quadrature": "bin-mean",
            **per_call,
        },
    ).payload()


def test_local_policy_payload_carries_its_halo_share():
    payload = _local_policy()
    assert payload["schema"] == RESONANCE_CXR_GRID_POLICY_SCHEMA
    assert payload["resolution"]["policy"] == LOCAL_RESOLUTION_POLICY
    assert payload["resolution"]["halo_limit"] == DEFAULT_LOCAL_HALO_LIMIT
    assert payload["sources"]["resolution"] == "per-call"


def test_local_resolution_needs_the_measured_bandwidth():
    with pytest.raises(ValueError, match="needs the resonance-population bandwidth"):
        resolve_cxr_grid_policy(
            start_eV=50.0,
            stop_eV=1000.0,
            per_call={"resolution": LOCAL_RESOLUTION_POLICY, "bandwidth": "kinematic-ceiling"},
        )


def test_local_resolution_needs_bin_mean_quadrature():
    with pytest.raises(ValueError, match="needs bin-mean quadrature"):
        _local_policy(quadrature="node")


def _collecting_lines(monkeypatch, energy, width, weight):
    from pyrite.montecarlo import runner

    collected = (
        np.asarray(energy, dtype=float),
        np.asarray(width, dtype=float),
        np.asarray(weight, dtype=float),
    )

    def collect(_segments, axis, _case, _direction, _layers, _groove, **kwargs):
        kwargs["truncation_audit"]["collect"].append(collected)
        return np.zeros(axis.size)

    monkeypatch.setattr(runner, "_cxr_for_segments", collect)


def _measured_local_grid(monkeypatch, collected, *, shape_rtol=None, **per_call):
    _collecting_lines(monkeypatch, *collected)
    case = {"name": "hbn test", "E0_keV": 5000.0, "composition": [("B", 0.5), ("N", 0.5)]}
    payload = _local_policy(**per_call)
    if shape_rtol is not None:
        payload["resolution"]["_local_shape_rtol"] = shape_rtol
    return _measured_cxr_grid(payload, case, {}, (np.array([0.0, 0.0, 1.0]),), 2, 0.25, None, None)


def test_measured_local_grid_refines_only_around_narrow_lines(monkeypatch):
    grid, record, bandwidth = _measured_local_grid(monkeypatch, ([5000.0], [1.0], [1.0]))
    stop = bandwidth["stop_eV"]
    # One straight-flight line: E_res + w / (pi**2 * limit/proxy_safety), rounded up.
    assert bandwidth["kinematic"]["stop_eV"] == 7100.0
    assert grid[0] == 50.0
    assert grid[-1] == stop >= 7100.0
    steps = np.diff(grid)
    assert steps.min() == pytest.approx(0.5)  # half the line's first-zero width (core)
    assert np.all(steps[np.abs(grid[:-1] - 5000.0) <= 10.0] <= 0.5 + 1e-9)
    assert steps.max() == pytest.approx(3.0)  # the backbone
    fine_nodes = grid[:-1][steps < 3.0 - 1e-9]
    assert fine_nodes.size
    assert np.all(np.abs(fine_nodes - 5000.0) <= _halo_extent(1.0) + 100.0)
    assert record["resolution_policy"] == LOCAL_RESOLUTION_POLICY
    assert record["local_spacing"]["narrow_lines"] == 1
    assert record["local_spacing"]["windows"] >= 1


def test_measured_local_grid_over_directions_unions_lines_and_widest_stop(monkeypatch):
    from pyrite.montecarlo import runner

    # A line that moves across the detector: 5000 eV along +z, 9000 eV off-axis.
    lines = {0.0: 5000.0, 1.0: 9000.0}

    def collect(_segments, axis, _case, direction, _layers, _groove, **kwargs):
        energy = np.array([lines[float(direction[0])]])
        kwargs["truncation_audit"]["collect"].append((energy, np.ones(1), np.ones(1)))
        return np.zeros(axis.size)

    monkeypatch.setattr(runner, "_cxr_for_segments", collect)
    case = {"name": "hbn test", "E0_keV": 5000.0, "composition": [("B", 0.5), ("N", 0.5)]}
    directions = (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    grid, record, bandwidth = _measured_cxr_grid(
        _local_policy(), case, {}, directions, 2, 0.25, None, None
    )
    single = [
        _measured_cxr_grid(_local_policy(), case, {}, (direction,), 2, 0.25, None, None)
        for direction in directions
    ]
    assert bandwidth["stop_eV"] == max(one[2]["stop_eV"] for one in single) == grid[-1]
    assert [one["stop_eV"] for one in bandwidth["directions"]] == [
        one[2]["stop_eV"] for one in single
    ]
    steps = np.diff(grid)
    fine_nodes = grid[:-1][steps < 3.0 - 1e-9]
    for energy in lines.values():
        assert np.any(np.abs(fine_nodes - energy) <= 1.0)
    assert [summary["narrow_lines"] for summary in record["local_spacing"]] == [1, 1]


def test_measured_local_grid_refuses_beyond_the_point_budget(monkeypatch):
    with pytest.raises(CxrGridToleranceError, match="above the 100-point budget"):
        _measured_local_grid(monkeypatch, ([5000.0], [1.0], [1.0]), max_points=100)


def test_block_streaming_matches_one_block(monkeypatch):
    from pyrite.montecarlo.spectrum import cxr_seeds

    rng = np.random.default_rng(0)
    energy = rng.uniform(1000.0, 20_000.0, 200)
    width = rng.uniform(0.2, 5.0, 200)
    weight = rng.uniform(0.0, 1.0, 200)
    weight[:5] = [0.0, np.nan, -1.0, np.inf, 0.0]
    whole = [_population(energy, width, weight)]
    split = [
        _population(energy[:77], width[:77], weight[:77]),
        _population(energy[77:], width[77:], weight[77:]),
    ]
    kwargs = dict(
        start_eV=50.0,
        stop_eV=40_000.0,
        floor_spacing_eV=0.5,
        max_spacing_eV=3.0,
        halo_limit=_HALO,
        bin_eV=100.0,
    )
    expected = local_spacing_seeds(whole, **kwargs)
    expected_stop = cxr_seeds.resonance_population_stop_eV(
        whole, ceiling_eV=1e6, truncation_limit=1e-4
    )
    monkeypatch.setattr(cxr_seeds, "_POPULATION_BLOCK_SIZE", 7)
    assert local_spacing_seeds(split, **kwargs) == expected
    stop, summary = cxr_seeds.resonance_population_stop_eV(
        split, ceiling_eV=1e6, truncation_limit=1e-4
    )
    assert stop == expected_stop[0]
    assert summary == pytest.approx(expected_stop[1])


def _join_population(width, offset, seed=7):
    """A concentrated population ``offset`` eV above the join a narrow-line
    window lays at 20 000 eV -- the fresh-context verifier's adversarial case."""
    rng = np.random.default_rng(seed)
    energy = np.r_[20_000.0 + offset + rng.normal(0.0, 3.0, 400), np.full(10, 19_550.0)]
    width = np.r_[np.full(400, width) * np.exp(rng.normal(0.0, 0.01, 400)), np.full(10, 0.4)]
    weight = rng.uniform(0.0, 1.0, energy.size)
    return energy, width, weight


def _local_axis(energy, width, weight, **core):
    from pyrite._cxr_windows import build_window_plan

    seeds, _ = local_spacing_seeds(
        [ResonancePopulation("t", energy, weight, width)],
        start_eV=100.0,
        stop_eV=60_000.0,
        floor_spacing_eV=0.25,
        max_spacing_eV=3.0,
        halo_limit=_HALO,
        **core,
    )
    return build_window_plan(100.0, 60_000.0, 3.0, seeds).coordinates()


def _yield_error(energy, width, weight, *, bin_mean, **core):
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_axis, sincsq_bin_lineshape

    grid = _local_axis(energy, width, weight, **core)
    edges, inv_width = bin_axis(grid)
    edges = np.asarray(edges)
    widths = np.diff(edges)
    if bin_mean:
        shape = np.asarray(sincsq_bin_lineshape(np.pi / width, energy, edges, inv_width))
    else:
        shape = np.sinc((grid[None, :] - energy[:, None]) / width[:, None]) ** 2
    return float(np.sum(weight[:, None] * shape * widths) / np.sum(weight * width) - 1.0)


def test_core_reduces_but_does_not_bound_node_error_near_a_join():
    """w ~ 3.1 eV, 3 eV below a join: node quadrature loses 6.3e-3 without the
    core and 1.1e-3 with it -- still over budget, hence bin-mean is required."""
    population = _join_population(3.1, -3.0)
    without = _yield_error(*population, bin_mean=False, core_fraction=1e9)
    cored = _yield_error(*population, bin_mean=False)
    assert abs(without) > 3e-3
    assert abs(cored) < abs(without) / 4
    assert abs(_yield_error(*population, bin_mean=True)) < 1e-4


def test_narrow_line_halos_survive_without_cores():
    """No cored lines (core_fraction > 1) must not drop the narrow lines' halos."""
    energy, width, weight = np.array([20_000.0]), np.array([1.0]), np.array([1.0])
    seeds, summary = local_spacing_seeds(
        [ResonancePopulation("t", energy, weight, width)],
        start_eV=100.0,
        stop_eV=60_000.0,
        floor_spacing_eV=0.25,
        max_spacing_eV=3.0,
        halo_limit=_HALO,
        core_fraction=1e9,
    )
    assert summary["cored_lines"] == 0 and summary["narrow_lines"] == 1
    assert seeds and max(seed.spacing_eV for seed in seeds) <= 1.0


@pytest.mark.parametrize("core", [{"core_fraction": 0.0}, {"core_widths": -1.0}])
def test_core_parameters_must_be_positive(core):
    with pytest.raises(ValueError, match="must be positive"):
        _local_axis(np.array([20_000.0]), np.array([1.0]), np.array([1.0]), **core)


def test_bin_mean_yield_is_exact_across_joins_in_wide_line_cores():
    """w = 8 eV straddling a join: node quadrature loses ~1e-2, bin-mean keeps the
    yield to the band-edge tail truncation (high_energy selects bin-mean)."""
    population = _join_population(8.0, -3.0)
    assert abs(_yield_error(*population, bin_mean=False)) > 1e-3
    assert abs(_yield_error(*population, bin_mean=True)) < 1e-4


def test_prototype_shape_tolerance_refines_cores_without_refining_empty_regions():
    lines = _population([5000.0, 10000.0], [1.0, 8.0], [1.0, 1e-8])

    def plan(tolerance):
        from pyrite._cxr_windows import build_window_plan

        seeds, _ = local_spacing_seeds(
            [lines],
            start_eV=50.0,
            stop_eV=20_000.0,
            floor_spacing_eV=0.5,
            max_spacing_eV=3.0,
            halo_limit=_HALO,
            shape_rtol=tolerance,
        )
        return build_window_plan(50.0, 20_000.0, 3.0, seeds).coordinates()

    def local_step(grid, energy):
        idx = np.searchsorted(grid, energy)
        return grid[idx] - grid[idx - 1]

    loose, tight = plan(0.01), plan(0.0025)
    assert tight[0] == loose[0] == 50.0
    assert tight[-1] == loose[-1] == 20_000.0
    for centre, width in zip(lines.energy_eV, lines.width_eV, strict=True):
        assert local_step(tight, centre) < local_step(loose, centre)
        assert local_step(tight, centre) <= width * 3 / np.pi * np.sqrt(0.0025)
    assert local_step(loose, 15_000.0) == pytest.approx(3.0, rel=0.01)
    assert local_step(tight, 15_000.0) == pytest.approx(local_step(loose, 15_000.0))


def test_prototype_preserves_measured_bandwidth_and_bin_mean_mass(monkeypatch):
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_axis, sincsq_bin_masses

    lines = ([5000.0, 5001.0], [1.0, 0.2], [1.0, 4.0])
    baseline, _, baseline_band = _measured_local_grid(monkeypatch, lines)
    prototype, record, band = _measured_local_grid(monkeypatch, lines, shape_rtol=0.01)
    assert record["local_spacing"]["shape_rtol"] == 0.01
    assert band["stop_eV"] == baseline_band["stop_eV"]
    assert np.array_equal(prototype[[0, -1]], baseline[[0, -1]])

    centres, weights, widths = map(np.asarray, lines)

    def area(grid):
        edges = np.asarray(bin_axis(grid)[0])
        edges[[0, -1]] = grid[[0, -1]]  # Same physical boundary cells on both axes.
        return float(weights @ sincsq_bin_masses(np.pi / widths, centres, edges).sum(axis=1))

    assert area(prototype) == pytest.approx(area(baseline), rel=1e-10)
