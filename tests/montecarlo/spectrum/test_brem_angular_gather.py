"""Compare fused angular gathers to the existing array interpolation."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_angular_gather import (
    angular_gather_override,
    gather_angular_values,
)


def _fixture(xp, dtype):
    rng = np.random.default_rng(1564)
    return (
        xp.asarray(rng.uniform(0, 100, (9, 11, 18)), dtype=dtype),
        xp.asarray(rng.integers(0, 8, 4096)),
        xp.asarray(rng.integers(0, 10, 4096)),
        xp.asarray(rng.uniform(0, 1, (4096, 1)), dtype=dtype),
    )


def test_cpu_fallback_preserves_values():
    args = _fixture(np, np.float64)
    expected = gather_angular_values(np, *args)
    with angular_gather_override() as stats:
        result = gather_angular_values(np, *args)
    for got, want in zip(result, expected, strict=True):
        np.testing.assert_array_equal(got, want)
    assert stats == {"calls": 0, "rows": 0, "fallbacks": 1}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_gather_keeps_table_and_separate_rounding(dtype):
    table, row, cell, weight = _fixture(np, dtype)
    table.setflags(write=False)
    weight[:2, 0] = [0, 1]
    lower, upper = gather_angular_values(np, table, row, cell, weight)
    for incident, actual in ((row, lower), (row + 1, upper)):
        left, right = table[incident, cell], table[incident, cell + 1]
        np.testing.assert_array_equal(actual, left + weight * (right - left), strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cuda_fusion_preserves_separate_rounding(dtype):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.is_hip or not cp.cuda.is_available():
        pytest.skip("Experimental CUDA-only angular gather")
    args = _fixture(cp, dtype)
    expected = gather_angular_values(cp, *args)
    with angular_gather_override() as stats:
        result = gather_angular_values(cp, *args)
    for got, want in zip(result, expected, strict=True):
        np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(want))
    assert stats == {"calls": 1, "rows": 4096, "fallbacks": 0}
