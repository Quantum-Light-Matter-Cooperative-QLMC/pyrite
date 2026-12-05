"""Bitwise parity of the Rust PCG64 generator with NumPy's default RNG."""

import numpy as np
import pytest

from pyrite import _native
from tests.helpers.native_parity import assert_same_bits

SEEDS = (0, 1, 12345, 2**62 + 7, 2**63 - 1, 2**64 - 1, 2**200 + 2**64 + 3)


@pytest.mark.parametrize("seed", SEEDS)
def test_raw_and_state_match(seed):
    got = _native.NumpyGenerator(seed)
    want = np.random.default_rng(seed).bit_generator
    assert got.state() == want.state["state"]
    for n in (0, 1, 257):
        raw = got.random_raw(n)
        assert raw.dtype == np.uint64
        assert raw.shape == (n,)
        assert (raw == want.random_raw(n)).all()
        assert got.state() == want.state["state"]


@pytest.mark.parametrize("seed", SEEDS)
def test_random_scalar_and_array_match(seed):
    got = _native.NumpyGenerator(seed)
    want = np.random.default_rng(seed)
    scalar = got.random()
    assert isinstance(scalar, float)
    assert_same_bits(scalar, want.random())
    for n in (0, 1, 1024):
        values = got.random(n)
        assert values.dtype == np.float64
        assert_same_bits(values, want.random(n))
    assert got.state() == want.bit_generator.state["state"]


def test_standard_normal_matches_through_wedge_and_tail():
    got = _native.NumpyGenerator(0)
    want = np.random.default_rng(0)
    scalar = got.standard_normal()
    assert isinstance(scalar, float)
    assert_same_bits(scalar, want.standard_normal())
    values = got.standard_normal(1_000_000)
    assert values.dtype == np.float64
    assert_same_bits(values, want.standard_normal(1_000_000))
    assert got.state() == want.bit_generator.state["state"]


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (-10, -9),
        (-1024, -1017),
        (0, 2**16),
        (-10, 2**31 - 9),
        (0, 2**32 - 1),
        (-10, 2**32 - 10),
        (0, 2**32 + 1),
        (-(2**40), 0),
        (0, 2**63),
        (-1, 2**63),
        (-(2**63), 2**63 - 1),
        (-(2**63), 2**63),
    ],
)
def test_integers_scalar_and_array_match(low, high):
    got = _native.NumpyGenerator(12345)
    want = np.random.default_rng(12345)
    for _ in range(3):
        value = got.integers(low, high)
        assert isinstance(value, int)
        assert value == want.integers(low, high)
    for n in (0, 1, 513):
        values = got.integers(low, high, n)
        assert values.dtype == np.int64
        assert values.shape == (n,)
        assert (values == want.integers(low, high, n)).all()
    assert got.state() == want.bit_generator.state["state"]


def test_interleaved_calls_preserve_uint32_buffer():
    got = _native.NumpyGenerator(7)
    want = np.random.default_rng(7)
    # Exactly one uint32 draw leaves its partner buffered across the other methods.
    for _ in range(32):
        assert got.integers(0, 2**32) == want.integers(0, 2**32)
        assert_same_bits(got.random(), want.random())
        assert_same_bits(got.standard_normal(15), want.standard_normal(15))
        assert (got.random_raw(2) == want.bit_generator.random_raw(2)).all()
        assert got.integers(-1, 2**63) == want.integers(-1, 2**63)
        assert (got.integers(0, 2**32, 1) == want.integers(0, 2**32, 1)).all()
        assert_same_bits(got.random(7), want.random(7))
        assert_same_bits(got.standard_normal(), want.standard_normal())
        assert (got.integers(-5, 10, 3) == want.integers(-5, 10, 3)).all()
        assert got.integers(-5, 10) == want.integers(-5, 10)
        assert got.state() == want.bit_generator.state["state"]


def test_empty_and_invalid_integer_calls_do_not_advance_state():
    got = _native.NumpyGenerator(0)
    want = np.random.default_rng(0)
    assert_same_bits(got.standard_normal(0), want.standard_normal(0))
    assert got.integers(5, 5, 0).shape == want.integers(5, 5, 0).shape == (0,)
    with pytest.raises(ValueError, match="low >= high"):
        got.integers(5, 5)
    with pytest.raises(ValueError, match="high is out of bounds"):
        got.integers(0, 2**63 + 1, 1)
    assert got.state() == want.bit_generator.state["state"]


def test_negative_seed_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        _native.NumpyGenerator(-1)
