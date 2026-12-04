"""The bucketed host bracket search returns NumPy's left insertion index (#1446)."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cxr import _bracket_search as bs
from pyrite.montecarlo.spectrum.cxr._kernels import _interp_index


def _grid(rng):
    # Nonuniform like the line tabulation mesh: dense low edge, a duplicated node.
    g = np.unique(np.concatenate((np.geomspace(1.0, 2.4e4, 3000), rng.uniform(5e3, 9e3, 400))))
    return np.insert(g, 1500, g[1500])


def _keys(rng, g):
    near = np.concatenate((g, np.nextafter(g, -np.inf), np.nextafter(g, np.inf)))
    special = np.array([np.nan, -np.inf, np.inf, 0.0, -1.0, g[0], g[-1], 3e4])
    bulk = rng.uniform(-10.0, 2.5e4, 20000)
    return rng.permutation(np.concatenate((near, special, bulk, np.geomspace(0.5, 3e4, 5000))))


def test_matches_numpy_on_nodes_neighbours_and_specials():
    rng = np.random.default_rng(1446)
    g = _grid(rng)
    x = _keys(rng, g)
    assert x.size >= bs.MIN_KEYS
    got = bs.searchsorted_left(g, x)
    assert got.dtype == np.searchsorted(g, x).dtype
    np.testing.assert_array_equal(got, np.searchsorted(g, x))


def test_keeps_shape_and_falls_back_off_the_fast_path():
    rng = np.random.default_rng(7)
    g = _grid(rng)
    x = _keys(rng, g)[: 64 * 100].reshape(64, 100)
    np.testing.assert_array_equal(bs.searchsorted_left(g, x), np.searchsorted(g, x))
    for grid, keys in (
        (g.astype(np.float32), x.astype(np.float32)),  # other dtype
        (g, x[:2]),  # few keys
        (g, x[:, ::-1]),  # noncontiguous queries
        (g[::-1].copy(), x),  # not ascending
        (np.where(np.arange(g.size) == 9, np.nan, g), x),  # NaN node
    ):
        np.testing.assert_array_equal(bs.searchsorted_left(grid, keys), np.searchsorted(grid, keys))


@pytest.mark.parametrize("seed", [0, 1])
def test_interp_index_unchanged(seed):
    rng = np.random.default_rng(seed)
    g = _grid(rng)
    x = _keys(rng, g)
    idx, frac, below, above = _interp_index(x, g)
    ref = np.clip(np.searchsorted(g, x), 1, g.size - 1)
    np.testing.assert_array_equal(idx, ref)
    with np.errstate(invalid="ignore"):
        ref_frac = (x - g[ref - 1]) / (g[ref] - g[ref - 1])
    np.testing.assert_array_equal(frac, ref_frac)
    np.testing.assert_array_equal(below, x <= g[0])
    np.testing.assert_array_equal(above, x >= g[-1])


@pytest.mark.parametrize(
    "grid",
    [
        np.array([-1.7e308, 0.0, 1.7e308]),
        np.array([0.0, 1e-310]),
        np.r_[np.linspace(0.0, 1e-9, 1000), 1.0],
    ],
)
def test_matches_numpy_for_extreme_and_clustered_grids(grid):
    keys = np.resize(np.r_[grid, np.nextafter(grid, np.inf)], bs.MIN_KEYS)
    np.testing.assert_array_equal(bs.searchsorted_left(grid, keys), np.searchsorted(grid, keys))
