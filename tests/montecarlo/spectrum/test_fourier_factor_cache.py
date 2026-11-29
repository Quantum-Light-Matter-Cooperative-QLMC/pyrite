"""Bounded host ES factor reuse (#1500)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pyrite.montecarlo.spectrum.cxr import _fourier_host as host


def test_factor_cache_retention_and_eviction(monkeypatch):
    calls = []

    def build(xp, modes, n_fine, width):
        calls.append((modes, n_fine, width))
        return xp.full(modes, n_fine + width, dtype=xp.float64)

    monkeypatch.setattr(host, "_deconvolution", build)
    cache = host._HostFactorCache(64)
    first = cache.get(4, 8, 5)
    second = cache.get(4, 9, 5)
    assert cache.get(4, 8, 5) is first
    third = cache.get(4, 8, 6)
    assert not first.flags.writeable
    assert not third.flags.writeable
    assert cache._bytes == 64
    assert cache.get(4, 8, 5) is first
    assert cache.get(4, 9, 5) is not second
    assert len(calls) == 4
    oversized = cache.get(9, 18, 5)
    assert cache.get(9, 18, 5) is not oversized
    assert not oversized.flags.writeable
    assert cache._bytes == 64
    np.testing.assert_array_equal(second, np.full(4, 14.0))


def test_factor_cache_preserves_actual_factors():
    """Validation: cxr-line-fourier-reduction"""
    cache = host._HostFactorCache(4096)
    for modes, n_fine, width in [(37, 74, 13), (37, 75, 13), (37, 75, 10)]:
        want = host._deconvolution(np, modes, n_fine, width)
        got = cache.get(modes, n_fine, width)
        np.testing.assert_array_equal(got, want)
        assert cache.get(modes, n_fine, width) is got


def test_factor_cache_concurrent_access(monkeypatch):
    def build(xp, modes, n_fine, width):
        return xp.full(modes, n_fine + width, dtype=xp.float64)

    monkeypatch.setattr(host, "_deconvolution", build)
    cache = host._HostFactorCache(128)
    keys = [(4, 8 + j % 5, 13) for j in range(40)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda key: cache.get(*key), keys))
    for result, (modes, n_fine, width) in zip(results, keys, strict=True):
        np.testing.assert_array_equal(result, np.full(modes, n_fine + width))
        assert not result.flags.writeable
    assert cache._bytes == sum(v.nbytes for v in cache._items.values())
    assert cache._bytes <= 128
