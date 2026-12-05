"""Bitwise parity of native Philox and choice with NumPy 2.5.x."""

import numpy as np
import pytest

from pyrite import _native
from tests.helpers.native_parity import assert_same_bits


def assert_philox_state(got, want):
    assert got.keys() == want.keys()
    assert got["state"].keys() == want["state"].keys()
    for name in ("counter", "key"):
        assert got["state"][name].dtype == np.uint64
        assert got["state"][name].shape == want["state"][name].shape
        assert (got["state"][name] == want["state"][name]).all()
    assert got["buffer"].dtype == np.uint64
    assert got["buffer"].shape == (4,)
    assert (got["buffer"] == want["buffer"]).all()
    for name in ("bit_generator", "buffer_pos", "has_uint32", "uinteger"):
        assert got[name] == want[name]


@pytest.fixture(params=["pcg64", "philox"])
def generators(request):
    if request.param == "pcg64":
        return _native.NumpyGenerator(7), np.random.default_rng(7)
    return _native.NumpyGenerator.philox(seed=7), np.random.Generator(np.random.Philox(7))


@pytest.mark.parametrize(
    ("argument", "value"),
    [("seed", 0), ("seed", 2**200 + 2**64 + 3), ("key", 0), ("key", 2**128 - 1)],
)
def test_philox_draws_match(argument, value):
    kwargs = {argument: value}
    got = _native.NumpyGenerator.philox(**kwargs)
    want = np.random.Generator(np.random.Philox(**kwargs))
    assert_philox_state(got.state(), want.bit_generator.state)
    for n in (0, 1, 4, 257):
        raw = got.random_raw(n)
        assert raw.dtype == np.uint64
        assert raw.shape == (n,)
        assert (raw == want.bit_generator.random_raw(n)).all()
        assert_same_bits(got.random(n), want.random(n))
    assert_same_bits(got.random(), want.random())
    for low, high in (
        (-6, 19),
        (0, 2**32),
        (-3, 2**32),
        (-(2**63), 2**63 - 1),
        (-(2**63), 2**63),
    ):
        assert got.integers(low, high) == want.integers(low, high)
        values = got.integers(low, high, 513)
        assert values.dtype == np.int64
        assert (values == want.integers(low, high, 513)).all()
    assert_philox_state(got.state(), want.bit_generator.state)


@pytest.mark.parametrize("kwargs", [{"seed": 91}, {"key": 2**110 + 23}])
def test_philox_standard_normal_wedges_and_tails(kwargs):
    got = _native.NumpyGenerator.philox(**kwargs)
    want = np.random.Generator(np.random.Philox(**kwargs))
    assert_same_bits(got.standard_normal(), want.standard_normal())
    assert_same_bits(got.standard_normal(1_000_000), want.standard_normal(1_000_000))
    assert_philox_state(got.state(), want.bit_generator.state)


@pytest.mark.parametrize("uniform_offset", [-2, -1, 0, 1, 2])
def test_philox_standard_normal_wedge_contraction(uniform_offset):
    want = np.random.Generator(np.random.Philox(0))
    state = want.bit_generator.state
    state["buffer_pos"] = 1
    # The middle uniform accepts the wedge on the locked macOS arm64 NumPy
    # build. Separate multiply and add reject it and consume the zero word.
    state["buffer"][:] = [
        0,
        0x1EE0972F0FFB9AFF,
        0x8BCEFF42234DB000 + (uniform_offset << 11),
        0,
    ]
    want.bit_generator.state = state
    got = _native.NumpyGenerator.philox_from_state(state)
    assert_same_bits(got.standard_normal(), want.standard_normal())
    assert_philox_state(got.state(), want.bit_generator.state)


def test_restore_a_partially_consumed_philox_block_and_uint32():
    # The next refill carries through all four words and wraps to zero.
    want = np.random.Generator(np.random.Philox(counter=2**256 - 2, key=2**87 + 3))
    want.integers(0, 2**32)
    want.random(2)
    state = want.bit_generator.state
    assert state["buffer_pos"] == 3
    assert state["has_uint32"] == 1
    got = _native.NumpyGenerator.philox_from_state(state)
    assert_philox_state(got.state(), state)
    assert_same_bits(got.random(6), want.random(6))
    assert got.integers(0, 2**32) == want.integers(0, 2**32)
    assert_philox_state(got.state(), want.bit_generator.state)
    want.bit_generator.state = got.state()
    assert (got.random_raw(200) == want.bit_generator.random_raw(200)).all()


@pytest.mark.parametrize("kwargs", [{}, {"seed": 0, "key": 0}])
def test_philox_requires_exactly_one_seed_or_key(kwargs):
    with pytest.raises(ValueError, match="exactly one"):
        _native.NumpyGenerator.philox(**kwargs)


@pytest.mark.parametrize("key", [-1, 2**128])
def test_philox_rejects_keys_outside_uint128(key):
    with pytest.raises(ValueError, match="less than"):
        _native.NumpyGenerator.philox(key=key)


@pytest.mark.parametrize("size", [None, 0, 1, 5, 1200])
def test_weighted_integer_population(generators, size):
    got, want = generators
    # NumPy accepts this sum, then renormalizes its CDF.
    p = [0.0, 0.25, 0.0, 0.5, 0.25 + 2**-28]
    actual = got.choice(5, size=size, p=p)
    expected = want.choice(5, size=size, p=p)
    if size is None:
        assert type(actual) is type(expected)
        assert actual == expected
    else:
        assert actual.shape == (size,)
        assert actual.dtype == np.int64
        assert (actual == expected).all()


def test_weighted_choice_renormalizes_and_searches_to_the_right():
    p = np.array([0.0, 0.5, 0.0, 0.5 + 2**-28, 0.0])
    boundary = 0.5 / p.sum()
    want = np.random.Generator(np.random.Philox(0))
    state = want.bit_generator.state
    # Inject uniforms at zero, just below the unnormalized boundary, and at
    # the normalized boundary itself (with an intermediate zero probability).
    draws = (0.0, 0.5 - 2**-30, boundary)
    state["buffer_pos"] = 1
    state["buffer"][1:] = [int(draw * 2**53) << 11 for draw in draws]
    want.bit_generator.state = state
    got = _native.NumpyGenerator.philox_from_state(state)
    expected = want.choice(p.size, size=3, p=p)
    assert (expected == [1, 3, 3]).all()
    assert (got.choice(p.size, size=3, p=p) == expected).all()


def test_weighted_choice_accumulates_cdf_sequentially():
    p = np.array([0.5, 2**-55, 2**-55, 2**-55, 2**-55, 0.5])
    want = np.random.Generator(np.random.Philox(0))
    state = want.bit_generator.state
    # Each small weight rounds away when added to 0.5 in isolation.
    state["buffer_pos"] = 1
    state["buffer"][1] = 2**63
    want.bit_generator.state = state
    got = _native.NumpyGenerator.philox_from_state(state)
    expected = want.choice(p.size, p=p)
    assert expected == 5
    assert got.choice(p.size, p=p) == expected


@pytest.mark.parametrize("size", [0, 1, 6, 200])
def test_weighted_array_with_replacement(generators, size):
    got, want = generators
    a = np.array([-0.0, 17, 2.75, 9, -4, 13, np.nan, 8, 12, 0, 6, 1])[::2]
    # Float32 uses a larger sum tolerance than float64 in NumPy.
    p = np.array([0, 0.125, 0.125, 0.25, 0, 0.50001], dtype=np.float32)[::-1]
    actual = got.choice(a, size=size, replace=True, p=p)
    assert actual.dtype == np.float64
    assert_same_bits(actual, want.choice(a, size=size, replace=True, p=p))


@pytest.mark.parametrize("bit_generator", [np.random.PCG64, np.random.Philox])
@pytest.mark.parametrize(
    ("seed", "p", "size"),
    [
        (0, [0.2, 0.3, 0.5], 2),
        (1, [0.0, 0.125, 0.0, 0.375, 0.5], 3),
        (12, [0.875, 0.0, 0.0625, 0.0625], 3),
        (99, [0.0, 1.0], None),
        (17, [0.25, 0.0, 0.75], 0),
    ],
)
def test_weighted_choice_without_replacement(bit_generator, seed, p, size):
    want = np.random.Generator(bit_generator(seed))
    if bit_generator is np.random.Philox:
        got = _native.NumpyGenerator.philox(seed=seed)
    else:
        got = _native.NumpyGenerator(seed)
    for population in (len(p), np.arange(len(p), dtype=np.float64)[::-1]):
        np.testing.assert_array_equal(
            got.choice(population, size, replace=False, p=p),
            want.choice(population, size, replace=False, p=p),
        )
        if bit_generator is np.random.Philox:
            assert_philox_state(got.state(), want.bit_generator.state)
        else:
            assert got.state(full=True) == want.bit_generator.state


@pytest.mark.parametrize(
    ("size", "message"),
    [(3, "Fewer non-zero entries"), (4, "larger sample than population")],
)
def test_weighted_choice_without_replacement_rejects_impossible_sample(generators, size, message):
    got, want = generators
    for rng in (got, want):
        with pytest.raises(ValueError, match=message):
            rng.choice(3, size, replace=False, p=[0.0, 0.75, 0.25])
    assert (got.random_raw(3) == want.bit_generator.random_raw(3)).all()


@pytest.mark.parametrize("population", [0, 1, 19, 2**32, 2**32 + 1, 2**63])
def test_uniform_with_replacement_uses_integers(generators, population):
    got, want = generators
    size = 600 if population else 0
    actual = got.choice(population, size)
    assert actual.dtype == np.int64
    assert (actual == want.choice(population, size)).all()
    assert (got.random_raw(9) == want.bit_generator.random_raw(9)).all()


@pytest.mark.parametrize(
    ("population", "size"),
    [
        (0, 0),
        (1, 1),
        (15, 0),
        (15, 1),
        (15, 15),
        (10_000, 503),
        (10_050, 201),
        (10_050, 202),
        (10_050, 10_050),
    ],
)
def test_array_without_replacement(generators, population, size):
    got, want = generators
    a = np.arange(population, dtype=np.int64)[::-1] * 3 - 7
    actual = got.choice(a, size, replace=False)
    assert actual.dtype == np.int64
    assert (actual == want.choice(a, size, replace=False)).all()
    # The 10,050 cases straddle the Floyd / tail-shuffle cutoff.
    assert (got.random_raw(9) == want.bit_generator.random_raw(9)).all()


@pytest.mark.parametrize(
    ("p", "message"),
    [
        ([0.5, 0.5], "a and p must have same size"),
        ([[0.5, 0.25, 0.25]], "p must be 1-dimensional"),
        ([np.nan, -1.0, 1.0], "Probabilities contain NaN"),
        ([np.inf, 0.0, 0.0], "Probabilities contain NaN"),
        ([-0.25, 0.5, 0.75], "Probabilities are not non-negative"),
        ([0.0, 0.0, 1.0 + 2**-25], "Probabilities do not sum to 1"),
    ],
)
def test_choice_validates_probabilities_even_without_draws(generators, p, message):
    got, want = generators
    for rng in (got, want):
        with pytest.raises(ValueError, match=message):
            rng.choice(3, 0, p=p)
    assert (got.random_raw(3) == want.bit_generator.random_raw(3)).all()


def test_interleaved_choice_and_distribution_draws(generators):
    got, want = generators
    a = np.arange(41, dtype=np.int64)
    p = np.array([0.125, 0.25, 0.0, 0.625])
    for _ in range(21):
        assert got.integers(0, 2**32) == want.integers(0, 2**32)
        assert got.choice(4, p=p) == want.choice(4, p=p)
        assert (got.choice(4, 3, replace=False, p=p) == want.choice(4, 3, replace=False, p=p)).all()
        assert (got.choice(a, 4, replace=False) == want.choice(a, 4, replace=False)).all()
        assert_same_bits(got.standard_normal(13), want.standard_normal(13))
        assert got.choice(29) == want.choice(29)
        assert_same_bits(got.random(3), want.random(3))
        assert (got.random_raw(2) == want.bit_generator.random_raw(2)).all()
        assert got.integers(-10, 17) == want.integers(-10, 17)
        if isinstance(want.bit_generator, np.random.Philox):
            assert_philox_state(got.state(), want.bit_generator.state)
        else:
            assert got.state(full=True) == want.bit_generator.state
