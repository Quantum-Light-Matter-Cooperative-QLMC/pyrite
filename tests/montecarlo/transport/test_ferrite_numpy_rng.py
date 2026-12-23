"""Ferrite's NumPy SeedSequence, PCG64 and Philox generators match NumPy bit for bit."""

import numpy as np
import pytest

from pyrite.montecarlo.transport import kinematics
from tests.helpers.backend import ON_DEVICE

_SEEDS = [0, 7, 20261126, 2**64 - 1, 2**70 + 12345]
_PHILOX_KEYS = [0, 1, 2**64 + 3, 2**128 - 1]


@pytest.fixture(scope="module")
def native():
    if ON_DEVICE:
        pytest.skip("Ferrite NumPy generators are a CPU qualification path")
    from pyrite import _native_cpu

    module = pytest.importorskip(_native_cpu._NATIVE_MODULE)
    if not hasattr(module, "NumpyGenerator"):
        pytest.skip("installed pyrite-ferrite wheel predates the NumPy generators")
    return module


def _pcg_pair(native, seed):
    return native.NumpyGenerator(seed), np.random.Generator(np.random.PCG64(seed))


def _philox_pairs(native):
    for seed in _SEEDS:
        yield native.NumpyGenerator.philox(seed=seed), np.random.Generator(np.random.Philox(seed))
    for key in _PHILOX_KEYS:
        yield (
            native.NumpyGenerator.philox(key=key),
            np.random.Generator(np.random.Philox(key=key)),
        )


@pytest.mark.parametrize("entropy", [0, 1, 2**32, 2**64 - 1])
@pytest.mark.parametrize("spawn_key", [(), (3,), (6, 2**40, 1)])
@pytest.mark.parametrize("n_words", [0, 1, 4, 9])
def test_seed_sequence_state_matches_numpy(native, entropy, spawn_key, n_words):
    expected = np.random.SeedSequence(entropy, spawn_key=spawn_key).generate_state(
        n_words, np.uint32
    )
    got = native.seed_sequence_state(entropy, n_words, spawn_key=list(spawn_key))
    assert got.dtype == np.uint32
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(("n_children", "index"), [(1, 0), (4, 3), (8, 7), (100, 42)])
@pytest.mark.parametrize("seed", [0, 7, 2**64 - 1])
def test_child_stream_root_matches_kinematics(native, seed, n_children, index):
    assert native.child_stream_root(seed, n_children, index) == kinematics.child_stream_root(
        seed, n_children, index
    )


def test_child_stream_root_rejects_an_out_of_range_child(native):
    with pytest.raises(IndexError):
        native.child_stream_root(7, 3, 3)


@pytest.mark.parametrize("seed", _SEEDS)
def test_pcg64_float_and_raw_streams_match_numpy(native, seed):
    ours, ref = _pcg_pair(native, seed)
    np.testing.assert_array_equal(ours.random_raw(257), ref.bit_generator.random_raw(257))
    assert ours.state() == ref.bit_generator.state["state"]
    assert ours.state(full=True) == ref.bit_generator.state
    # Scalar and array draws share one stream.
    assert ours.random() == ref.random()
    np.testing.assert_array_equal(ours.random(1001), ref.random(1001))
    assert ours.standard_normal() == ref.standard_normal()
    np.testing.assert_array_equal(ours.standard_normal(1001), ref.standard_normal(1001))


def test_standard_normal_covers_wedges_and_tail(native):
    # 2 M draws reach the ziggurat wedge test about 25 000 times and the
    # tail sampler about 600 times; one differing decision desyncs the rest.
    ours, ref = _pcg_pair(native, 20261126)
    got = ours.standard_normal(2_000_000)
    expected = ref.standard_normal(2_000_000)
    assert np.abs(expected).max() > 3.6541528853610088
    np.testing.assert_array_equal(got, expected)
    assert ours.random_raw(4).tolist() == ref.bit_generator.random_raw(4).tolist()


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (0, 1),
        (0, 2),
        (-10, 7),
        (0, 2**31),
        (-10, 2**31),
        (0, 2**32),
        (5, 2**32 + 9),
        (-(2**63), 2**63),
        (0, 2**63),
        (-(2**62), 2**62 + 17),
    ],
)
def test_integers_match_numpy(native, low, high):
    ours, ref = _pcg_pair(native, 11)
    assert ours.integers(low, high) == ref.integers(low, high)
    got = ours.integers(low, high, 4097)
    expected = ref.integers(low, high, 4097)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(ours.random_raw(3), ref.bit_generator.random_raw(3))


@pytest.mark.parametrize(("low", "high"), [(3, 3), (4, 3), (0, 2**63 + 1)])
def test_integers_reject_bad_bounds(native, low, high):
    with pytest.raises(ValueError, match=r"low >= high|out of bounds"):
        native.NumpyGenerator(0).integers(low, high)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"a": 10},
        {"a": 10, "size": 37},
        {"a": 1000, "size": 50, "replace": False},
        {"a": 5, "size": 5, "replace": False},
        {"a": 6, "size": 200, "p": [0.1, 0.0, 0.3, 0.2, 0.25, 0.15]},
        {"a": 6, "size": 4, "replace": False, "p": [0.1, 0.05, 0.3, 0.2, 0.25, 0.1]},
        {"a": 3, "size": 0},
    ],
)
def test_choice_matches_numpy(native, kwargs):
    ours, ref = _pcg_pair(native, 2026)
    got = ours.choice(**kwargs)
    expected = ref.choice(**kwargs)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(ours.random_raw(3), ref.bit_generator.random_raw(3))


def test_choice_takes_from_arrays(native):
    for population in (np.arange(10, 30, dtype=np.int64), np.linspace(0.0, 1.0, 13)):
        ours, ref = _pcg_pair(native, 3)
        np.testing.assert_array_equal(
            ours.choice(population, size=9), ref.choice(population, size=9)
        )
        assert ours.choice(population) == ref.choice(population)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"a": 0}, "positive integer"),
        ({"a": 3, "size": 4, "replace": False}, "larger sample"),
        ({"a": 3, "p": [0.5, 0.5]}, "same size"),
        ({"a": 2, "p": [0.7, 0.7]}, "sum to 1"),
    ],
)
def test_choice_errors_follow_numpy(native, kwargs, match):
    with pytest.raises(ValueError, match=match):
        np.random.default_rng(0).choice(**kwargs)
    with pytest.raises(ValueError, match=match):
        native.NumpyGenerator(0).choice(**kwargs)


def test_philox_streams_match_numpy(native):
    for ours, ref in _philox_pairs(native):
        np.testing.assert_array_equal(ours.random_raw(11), ref.bit_generator.random_raw(11))
        np.testing.assert_array_equal(ours.random(513), ref.random(513))
        np.testing.assert_array_equal(ours.standard_normal(513), ref.standard_normal(513))
        np.testing.assert_array_equal(ours.integers(-5, 2**40, 65), ref.integers(-5, 2**40, 65))
        state, expected = ours.state(), ref.bit_generator.state
        assert state.keys() == expected.keys()
        for name in ("counter", "key"):
            np.testing.assert_array_equal(state["state"][name], expected["state"][name])
        np.testing.assert_array_equal(state["buffer"], expected["buffer"])
        for name in ("buffer_pos", "has_uint32", "uinteger"):
            assert state[name] == expected[name]


@pytest.mark.parametrize("advance", [0, 1, 3, 4, 7])
def test_philox_resumes_from_a_numpy_state(native, advance):
    ref = np.random.Generator(np.random.Philox(key=2**64 + 9))
    ref.bit_generator.random_raw(advance)
    ours = native.NumpyGenerator.philox_from_state(ref.bit_generator.state)
    np.testing.assert_array_equal(ours.random(97), ref.random(97))
    np.testing.assert_array_equal(ours.standard_normal(97), ref.standard_normal(97))


def test_philox_rejects_bad_arguments(native):
    with pytest.raises(ValueError, match="exactly one"):
        native.NumpyGenerator.philox()
    with pytest.raises(ValueError, match="exactly one"):
        native.NumpyGenerator.philox(seed=1, key=1)
    with pytest.raises(ValueError, match="2\\*\\*128"):
        native.NumpyGenerator.philox(key=2**128)
    with pytest.raises(ValueError, match="Philox"):
        native.NumpyGenerator.philox_from_state(np.random.PCG64(0).state)
    with pytest.raises(ValueError, match="non-negative"):
        native.NumpyGenerator(-1)


@pytest.mark.parametrize("keys", [[], [0, 2**64 - 1, 17, 17]])
def test_flight_draws_continue_in_collision_order(native, keys):
    streams, draws = native.philox_flight(keys)
    assert draws.shape == (len(keys), 2)
    for key, stream, pair in zip(keys, streams, draws, strict=True):
        ref = np.random.Generator(np.random.Philox(key=key))
        np.testing.assert_array_equal(pair, ref.random(2))
        np.testing.assert_array_equal(stream.random(11), ref.random(11))


def test_photon_queue_philox_parity(native, monkeypatch):
    from pyrite.montecarlo.transport.photon_histories import track_photon_histories

    n = 96
    args = (
        np.tile([0.0, 0.0, -1.0], (n, 1)),
        np.tile([0.0, 0.0, 1.0], (n, 1)),
        np.full(n, 6e4),
        np.ones(n),
        np.arange(n)[::-1],
        np.zeros(n, dtype=int),
        [(0, 2e6, (("Cu", 0.0849),)), (2e6, 1e7, (("Si", 0.05),))],
    )
    options = dict(seed=341, photon_cutoff_eV=1e3, electron_cutoff_eV=1e3, backend="cpu")
    monkeypatch.setenv("PYRITE_FERRITE_RNG", "0")
    expected = track_photon_histories(*args, **options)
    monkeypatch.delenv("PYRITE_FERRITE_RNG", raising=False)
    actual = track_photon_histories(*args, **options)
    assert actual.exits["generation"].max() > 0
    for name in ("exits", "charged", "interactions", "ledger"):
        reference = getattr(expected, name)
        result = getattr(actual, name)
        assert result.keys() == reference.keys()
        for key, array in reference.items():
            np.testing.assert_array_equal(result[key], array, strict=True)
            assert result[key].tobytes() == array.tobytes()


def test_planar_streams_with_offset(native, monkeypatch):
    from pyrite.montecarlo.channeling.mcwf import _rng, _streams

    monkeypatch.delenv("PYRITE_FERRITE_RNG", raising=False)
    streams = _streams(7, 41, 8)
    assert len(streams) == 8
    for i, stream in enumerate(streams, 41):
        assert isinstance(stream, native.NumpyGenerator)
        np.testing.assert_array_equal(stream.random(17), _rng(7, i).random(17))


def test_philox_default_and_overrides(native, monkeypatch):
    from pyrite import _native_cpu

    monkeypatch.delenv("PYRITE_FERRITE_RNG", raising=False)
    assert _native_cpu.load_philox_cpu() is native
    assert _native_cpu.load_rng_cpu() is None
    monkeypatch.setenv("PYRITE_FERRITE_RNG", "1")
    assert _native_cpu.load_philox_cpu() is native
    monkeypatch.setenv("PYRITE_FERRITE_RNG", "0")
    assert _native_cpu.load_philox_cpu() is None


@pytest.mark.parametrize("wheel", ["missing", "bad_abi", "stale"])
def test_philox_fallback_unless_forced(monkeypatch, wheel):
    from types import SimpleNamespace

    from pyrite import _native_cpu

    def load(name):
        assert name == "_pyrite_ferrite"
        if wheel == "missing":
            raise ImportError(name)
        return SimpleNamespace(abi_version=lambda: 0 if wheel == "bad_abi" else 1)

    monkeypatch.setattr("pyrite._backend.BACKEND", SimpleNamespace(name="cpu"))
    monkeypatch.setattr(_native_cpu, "import_module", load)
    monkeypatch.delenv("PYRITE_FERRITE_RNG", raising=False)
    assert _native_cpu.load_philox_cpu() is None
    monkeypatch.setenv("PYRITE_FERRITE_RNG", "1")
    with pytest.raises(RuntimeError, match="pyrite-ferrite"):
        _native_cpu.load_philox_cpu()


def test_philox_skips_device_backend(monkeypatch):
    from types import SimpleNamespace

    from pyrite import _native_cpu

    monkeypatch.setattr("pyrite._backend.BACKEND", SimpleNamespace(name="cuda"))
    monkeypatch.setattr(_native_cpu, "import_module", lambda name: pytest.fail(name))
    monkeypatch.delenv("PYRITE_FERRITE_RNG", raising=False)
    assert _native_cpu.load_philox_cpu() is None
    monkeypatch.setenv("PYRITE_FERRITE_RNG", "1")
    assert _native_cpu.load_philox_cpu() is None


def test_planar_jump_history_parity(native, monkeypatch):
    from dataclasses import fields

    from pyrite.materials.channeling import planar_profile
    from pyrite.montecarlo.channeling import DensityMatrixSolver, MCWFSolver, tds_kernel

    profile = planar_profile("silicon", (1, 1, 0), 293.15)
    kernel = tds_kernel(profile, 17e6, n_cells=4, max_order=8)
    solver = MCWFSolver(DensityMatrixSolver(profile, 17e6, kernel, margin_eV=5.0))
    options = dict(seed=7, first_electron=41, divergence_rad=1e-3, record_every=40)
    monkeypatch.setenv("PYRITE_FERRITE_RNG", "0")
    expected = solver.run(48, 10000.0, 50.0, **options)
    monkeypatch.delenv("PYRITE_FERRITE_RNG", raising=False)
    actual = solver.run(48, 10000.0, 50.0, **options)
    assert actual.jumps > 0
    for field in fields(expected):
        reference = np.asarray(getattr(expected, field.name))
        result = np.asarray(getattr(actual, field.name))
        np.testing.assert_array_equal(result, reference, strict=True)
        assert result.tobytes() == reference.tobytes()


def test_sauter_rejection_replays_draw_counts_and_next_philox_word(native):
    from pyrite.materials.crystal import M_E_EV
    from pyrite.montecarlo.transport.photoelectric import _sauter_delta
    from pyrite.montecarlo.transport.photon_sampling import MAX_REJECTIONS, UniformDraws

    streams, _ = native.philox_flight(list(range(128)))
    rejected = False
    for key, stream in enumerate(streams):
        ref = np.random.Generator(np.random.Philox(key=key))
        ref.random(2)
        draws = UniformDraws(iter(ref.random, None))
        for kinetic in (0.0, 1e-6, 1e3, 511e3, 1e8, 1e11):
            prior = draws.count
            expected = _sauter_delta(kinetic, draws)
            delta, count = stream.sauter_delta(kinetic / M_E_EV, MAX_REJECTIONS)
            assert delta == expected
            assert count == draws.count - prior
            rejected |= count > 2
        np.testing.assert_array_equal(stream.random(5), ref.random(5))
    assert rejected
    with pytest.raises(RuntimeError, match="rejection budget"):
        streams[0].sauter_delta(1.0, 0)
