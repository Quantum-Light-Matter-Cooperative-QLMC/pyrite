"""Experimental cross-pass tables, tail lattice and explicit tile controls."""

import numpy as np
import pytest

from pyrite._backend import xp
from pyrite.montecarlo.runner.fiber_emission import _history_pass_cache, history_pass_tables
from pyrite.montecarlo.spectrum._lattice_tail import _device_stop_sums
from pyrite.montecarlo.spectrum.cxr._history_geometry_gpu import history_gpu_available
from pyrite.montecarlo.spectrum.cxr._history_tuning import history_tile_limits


def test_pass_cache_scope(monkeypatch):
    monkeypatch.setenv("PYRITE_HISTORY_PASS_CACHE", "1")
    fallback = {}
    case = {"cxr_fiber": {"roll_sampling": "history"}}
    assert _history_pass_cache(fallback) is fallback
    with history_pass_tables(case) as cache:
        assert cache is not None
        assert _history_pass_cache(fallback) is cache
        cache["key"] = (np.ones(2),)
        assert "key" in cache
        cache.evict()
        assert not cache
    assert _history_pass_cache(fallback) is fallback


def test_tile_limits(monkeypatch):
    monkeypatch.setenv("PYRITE_HISTORY_REFLECTION_TILE", "32")
    monkeypatch.setenv("PYRITE_HISTORY_PAIR_TARGET", "262144")
    assert history_tile_limits() == (32, 262144)
    monkeypatch.setenv("PYRITE_HISTORY_PAIR_TARGET", "0")
    with pytest.raises(ValueError, match="PYRITE_HISTORY_PAIR_TARGET"):
        history_tile_limits()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("size", [17, 4096, 8193])
def test_cuda_lattice_matches_reference(monkeypatch, dtype, size):
    if not history_gpu_available():
        pytest.skip("CUDA lattice test")
    rng = np.random.default_rng(52)
    energy = xp.asarray(rng.uniform(1, 3000, size), dtype=dtype)
    width = xp.asarray(rng.uniform(0.01, 100, size), dtype=dtype)
    weight = xp.asarray(rng.uniform(0, 1e-8, size), dtype=dtype)
    weight[0] = 0
    weight[1] = xp.nan
    stops = np.arange(0.0, 5100.0, 100.0)
    monkeypatch.setenv("PYRITE_HISTORY_TAIL_KERNEL", "0")
    expected = _device_stop_sums(xp, energy, weight, width, stops)
    monkeypatch.setenv("PYRITE_HISTORY_TAIL_KERNEL", "1")
    actual = _device_stop_sums(xp, energy, weight, width, stops)
    np.testing.assert_allclose(xp.asnumpy(actual), xp.asnumpy(expected), rtol=2e-13, atol=1e-25)
