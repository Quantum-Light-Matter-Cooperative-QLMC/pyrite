"""Bit-exact parity of the Rust RNG (``pyrite._native``) with the Numba and NumPy streams.

ADR-0024, P0 spike. The counter streams are integer arithmetic plus exact
integer-to-float conversions, so any difference from
``montecarlo/transport/kinematics.py``, ``lineage.py`` or the straggling keys is
a porting bug, never rounding. ``SeedSequence`` is compared with NumPy itself.
"""

import subprocess
import sys

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.transport import kinematics, lineage, straggling
from tests.helpers.native_parity import assert_same_bits

U64 = np.uint64
SEEDS = (0, 1, 12345, 2**31 - 1, 2**62 + 7, 2**63 - 1, 2**64 - 1)
INT64_VALUES = (0, 1, 7, 12345, 2**32 + 3, 2**63 - 1, -1, -5, -(2**63))
PROCESSES = (
    lineage.PROCESS_SHELL,
    lineage.PROCESS_PAIR_PHOTON,
    lineage.PROCESS_PAIR_ELECTRON,
    lineage.PROCESS_PAIR_POSITRON,
    lineage.PROCESS_ANNIHILATION_IN_FLIGHT,
    lineage.PROCESS_ANNIHILATION_EMISSION,
    lineage.PROCESS_HARD_PHOTON_DIRECTION,
)


def _keys(n: int = 64) -> np.ndarray:
    return kinematics.stream_keys(20_261_126, n)


def test_splitmix64_matches_numba():
    inputs = [0, 1, 2**32, 2**63, 2**64 - 1, *map(int, _keys(256))]
    for x in inputs:
        assert _native.splitmix64(x) == int(kinematics._splitmix64(U64(x)))


@pytest.mark.parametrize("seed", INT64_VALUES)
def test_stream_key_scalar_matches_numba_bit_patterns(seed):
    for elec_id in INT64_VALUES:
        assert _native.stream_key(seed, elec_id) == int(
            kinematics._stream_key_scalar(seed, elec_id)
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_stream_keys_match_and_slice(seed):
    expected = kinematics.stream_keys(seed, 300, start=1_000)
    got = _native.stream_keys(seed, 300, start=1_000)
    assert got.dtype == np.uint64
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(_native.stream_keys(seed, 1_300)[1_000:], got)


def test_stream_uniform_matches_numba():
    counters = [0, 1, 2, 3, 1_000, 2**32, 2**63, 2**64 - 1]
    for key in map(int, _keys()):
        got = [_native.stream_uniform(key, c) for c in counters]
        want = [kinematics._stream_uniform_scalar(U64(key), U64(c)) for c in counters]
        assert_same_bits(got, want)


@pytest.mark.parametrize("start", [0, 5, 2**40])
def test_counter_uniforms_match(start):
    for root in (0, 12345, 2**64 - 1):
        want = kinematics.counter_uniforms(root, 33, 6, start=start)
        got = _native.counter_uniforms(root, 33, 6, start=start)
        assert got.shape == want.shape == (33, 6)
        assert_same_bits(got, want)


def test_last_uint64_electron_and_wrap():
    last = 2**64 - 1
    assert_same_bits(
        _native.counter_uniforms(0, 2, 1, start=last),
        kinematics.counter_uniforms(0, 2, 1, start=last),
    )
    for start, n in ((last, 1), (last - 1, 2), (last - 1, 3)):
        np.testing.assert_array_equal(
            _native.stream_keys(0, n, start=start), kinematics.stream_keys(0, n, start=start)
        )
    # arange converts its second element before it starts wrapping.
    for stream_keys in (_native.stream_keys, kinematics.stream_keys):
        with pytest.raises(OverflowError):
            stream_keys(0, 2, start=last)


@pytest.mark.parametrize(
    "call",
    [
        "counter_uniforms(0, 1, 2**61)",
        "counter_uniforms(0, 0, 2**61)",
        "keyed_uniforms(np.array([0], dtype=np.uint64), 2**61)",
        "stream_keys(0, 2**61)",
        "seed_sequence_state(0, 2**62)",
    ],
)
def test_rng_array_byte_capacity(call):
    # An oversized zero-length shape previously crashed the interpreter.
    script = f"""\
import numpy as np
from pyrite import _native
try:
    _native.{call}
except (MemoryError, ValueError):
    pass
else:
    raise AssertionError("expected a Python capacity error")
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_keyed_uniforms_match():
    keys = _keys(129)
    assert_same_bits(_native.keyed_uniforms(keys, 7), lineage.keyed_uniforms(keys, 7))


@pytest.mark.parametrize("process", PROCESSES)
def test_daughter_keys_match(process):
    parents = _keys(97)
    ordinals = np.arange(97, dtype=np.uint64) * U64(3)
    want = lineage.daughter_keys(parents, process, ordinals)
    np.testing.assert_array_equal(_native.daughter_keys(parents, int(process), ordinals), want)


@pytest.mark.parametrize(
    ("entropy", "spawn_key"),
    [
        (0, []),
        (1, []),
        (12345, []),
        (2**32, []),
        (2**64 - 1, []),
        (12345, [0]),
        (12345, [2]),
        (7, [1, 4]),
        (2**33, [2**32 + 1]),
        (99, [0, 1, 2, 3, 4, 5]),
    ],
)
def test_seed_sequence_matches_numpy(entropy, spawn_key):
    reference = np.random.SeedSequence(entropy, spawn_key=tuple(spawn_key))
    for n_words in (1, 4, 9):
        np.testing.assert_array_equal(
            _native.seed_sequence_state(entropy, n_words, spawn_key=spawn_key),
            reference.generate_state(n_words),
        )


@pytest.mark.parametrize("seed", [0, 1, 1_000, 2**40 + 1, 2**64 - 1])
def test_child_stream_root_matches(seed):
    for n_children in (2, 3, 4, 5, 6, 8):
        index = n_children - 1
        assert _native.child_stream_root(seed, n_children, index) == (
            kinematics.child_stream_root(seed, n_children, index)
        )
    with pytest.raises(IndexError):
        _native.child_stream_root(seed, 2, 2)


def test_urban_keys_match():
    flights = [(0, 0), (3, 2), (2**31, 0), (2**32 - 1, 2**32 - 1), (-1, 0), (7, -3)]
    for key in map(int, _keys()):
        urban = _native.urban_stream_key(key)
        assert urban == int(straggling._urban_stream_key_scalar(U64(key)))
        for flight, substep in flights:
            assert _native.urban_flight_key(urban, flight, substep) == int(
                straggling._urban_flight_key_scalar(U64(urban), flight, substep)
            )


def test_array_arguments_are_checked():
    with pytest.raises(ValueError, match="ordinal has length"):
        _native.daughter_keys(_keys(3), int(lineage.PROCESS_SHELL), np.zeros(2, np.uint64))
    with pytest.raises(TypeError):
        _native.keyed_uniforms(_keys(3).astype(np.int64), 2)
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.keyed_uniforms(_keys(8)[::2], 2)


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)
