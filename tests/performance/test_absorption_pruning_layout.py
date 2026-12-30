"""The #1939 calibration prices work and never chooses a production route."""

import math
from itertools import combinations

import numpy as np
import pytest

from checks import absorption_pruning_layout_1939 as layout
from pyrite.montecarlo.spectrum._escape_pruning import piece_keep


def _sample():
    # Paths include repeated depths, a surface piece, and both sides of the
    # rounded optical-depth cut. Energies include grid ties and an empty support.
    cut = (-math.log(1e-9) * 1.00001 + 1e-8) / 3
    return (
        np.arange(1.0, 10.0) * 1e3,
        np.array([0.0, 9.0, 3.0, 4.0, 0.3, 10.0, 5.0, 3.0, 4.0]),
        np.array([9.0, 3, 7, 1, 2, 0.5, 10]),
        np.array([100, np.nextafter(cut, np.inf), cut, np.nextafter(cut, 0), 0, 2, 2]),
    )


def test_histogram_matches_direct_masks_and_pair_counts_on_every_candidate():
    grid, mu, energy, path = _sample()
    costs = layout.price_slices(grid, mu, energy, path, stride=2, width=4)
    ends = (0, 2, 4, 6, 8, 9)
    assert set(costs) == {(a, b) for a, b in combinations(ends, 2) if b - a <= 4}
    for (a, b), item in costs.items():
        keep = piece_keep(path[:, None], path[:, None], mu[None, a:b], 1e-9)
        pairs = energy[keep, None] * 1000 >= grid[None, a:b]
        assert item.retained == int(keep.sum())
        assert item.cells == pairs.size
        assert item.supported == int(pairs.sum())
        assert item.cost == 100 * pairs.sum() + 7 * (pairs.size - pairs.sum()) + 1200 * keep.sum()


def test_fit_matches_exhaustive_cost_including_irregular_last_slice():
    costs = layout.price_slices(*_sample(), stride=2, width=4)
    best = layout.fit(costs, 9, 3)
    exhaustive = []
    for cuts in combinations((2, 4, 6, 8), 2):
        ends = (0, *cuts, 9)
        edges = list(zip(ends[:-1], ends[1:], strict=True))
        if all(edge in costs for edge in edges):
            exhaustive.append((sum(costs[e].cost for e in edges), ends[1:]))
    assert best == min(exhaustive)[1]
    with pytest.raises(ValueError, match="partition"):
        layout.fit(costs, 9, 2)


def test_equal_costs_break_ties_by_earliest_cut():
    grid, mu, energy, path = _sample()
    costs = layout.price_slices(grid, np.zeros_like(mu), energy, path, stride=2, width=6)
    assert layout.fit(costs, 9, 2) == (4, 9)


def test_fast_grid_work_counts_both_sides_of_cutoffs_and_grid_ties():
    grid = np.arange(1000.0, 1129.0)
    # Below, above, first, tied interior (twice), and just below a node.
    kinetic = np.array([0.5, 2.0, 1.0, 1.037, 1.037, 1.0605])
    spectrum = 1.0 / grid
    work = layout.fast_grid_work(grid, np.ones_like(grid), kinetic, spectrum)
    supported = grid[None, :] <= 1000.0 * kinetic[:, None]
    touched = {0, 1, 37, 38, 60, 61, 128}
    initial = sorted(touched.union(range(0, 129, 8)))
    assert work["cutoff_nodes"] == len(touched)
    assert work["initial_nodes"] == len(initial)
    assert work["initial_pairs"] == int(supported[:, initial].sum())
    assert work["supported_pairs"] == int(supported.sum())
    assert work["spacing_ratio"] == 1.0
    assert len(initial) < work["refined_nodes"] < len(grid)
    assert work["initial_pairs"] < work["refined_pairs"] < work["supported_pairs"]


def test_fast_grid_work_has_no_savings_when_cutoffs_span_the_axis():
    grid, mu, _, _ = _sample()
    work = layout.fast_grid_work(grid, mu, grid / 1000.0, np.ones_like(grid))
    assert work["cutoff_nodes"] == work["refined_nodes"] == len(grid)
    assert work["refined_pairs"] == work["supported_pairs"] == 45


def test_check_sweeps_binds_every_width_and_retained_count():
    prices = layout.price_slices(*_sample(), stride=2, width=6)
    p = layout.describe(prices, (6, 9))
    f = layout.describe(prices, (4, 8, 9))
    layouts = dict(standard=p, fitted=f)
    row = {}
    for k in "PCLB":
        widths, counts = ([6, 3], p["retained"]) if k in "PC" else ([4, 4, 1], f["retained"])
        blocks = [[w, 6, 7, n] for w, n in zip(widths, counts, strict=True)]
        row[k] = dict(n_segments=6, setup=dict(blocks=blocks))
    layout.check_sweeps(layouts, [row], 7)
    for k, field in zip("PCLB", range(4), strict=True):
        row[k]["setup"]["blocks"][-1][field] -= 1
        with pytest.raises(ValueError, match="compaction"):
            layout.check_sweeps(layouts, [row], 7)
        row[k]["setup"]["blocks"][-1][field] += 1


@pytest.mark.parametrize("column", range(4))
def test_reject_invalid_inputs_to_monotone_search(column):
    arrays = _sample()
    arrays[column][1] = np.nan
    with pytest.raises(ValueError, match="population"):
        layout.price_slices(*arrays)


def test_reject_unsorted_grid_or_overflow_that_breaks_monotonicity():
    grid, mu, energy, path = _sample()
    with pytest.raises(ValueError, match="population"):
        layout.price_slices(grid[::-1], mu, energy, path)
    path[0] = np.finfo(float).max
    with pytest.raises(ValueError, match="population"):
        layout.price_slices(grid, mu, energy, path)


def test_require_the_archived_calibration_population_before_loading(tmp_path):
    path = tmp_path / "population.npz"
    path.write_bytes(b"unregistered population")
    with pytest.raises(ValueError, match="calibration"):
        layout.replay(path)
