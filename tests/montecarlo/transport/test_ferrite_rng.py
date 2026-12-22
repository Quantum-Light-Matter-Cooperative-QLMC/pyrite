"""Ferrite counter streams and lineage determinism across partitions and workers."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite import _native_cpu
from pyrite.montecarlo.transport import kinematics, lineage
from tests.helpers.backend import ON_DEVICE


def test_rng_requires_the_new_wheel_only_on_cpu(monkeypatch):
    backend = SimpleNamespace(name="cpu")
    monkeypatch.setattr("pyrite._backend.BACKEND", backend)
    monkeypatch.setattr(_native_cpu, "load_native_cpu", lambda *, force: object())
    monkeypatch.delenv("PYRITE_FERRITE_RNG", raising=False)
    assert _native_cpu.load_rng_cpu() is None

    monkeypatch.setenv("PYRITE_FERRITE_RNG", "1")
    with pytest.raises(RuntimeError, match="wheel with RNG kernels"):
        _native_cpu.load_rng_cpu()
    backend.name = "cuda"
    assert _native_cpu.load_rng_cpu() is None


def test_reserved_root_keys_keep_the_accounted_path(monkeypatch):
    monkeypatch.setenv("PYRITE_FERRITE_RNG", "1")
    monkeypatch.setattr(
        "pyrite.montecarlo.transport._host_array_claims.transport_reservation_active",
        lambda: True,
    )
    reserved = np.array([5, 6], dtype=np.uint64)
    monkeypatch.setattr(kinematics, "_reserved_stream_keys", lambda *_: reserved)
    assert kinematics.stream_keys(7, 2, start=10) is reserved


@pytest.fixture
def native_rng(monkeypatch):
    if ON_DEVICE:
        pytest.skip("Ferrite RNG is a CPU qualification path")
    pytest.importorskip("_pyrite_ferrite")
    monkeypatch.setenv("PYRITE_FERRITE_RNG", "1")
    native = _native_cpu.load_rng_cpu()
    assert native is not None
    return native


def _lineage_block(seed, start, count):
    roots = kinematics.stream_keys(seed, count, start=start)
    keys = lineage.daughter_keys(roots[:, None], lineage.PROCESS_SHELL, [0, 1, 2])
    draws = lineage.keyed_uniforms(keys, 7).reshape(count, 3, 7)
    return roots, keys, draws


def _worker_block(barrier, seed, start, count):
    barrier.wait(timeout=10)
    return get_ident(), _lineage_block(seed, start, count)


@pytest.mark.parametrize("seed", [0, 20261126, 2**64 - 1])
def test_counter_streams_repeat_across_workers(native_rng, monkeypatch, seed):
    calls = []

    def record(name, kernel):
        def call(*args):
            result = kernel(*args)
            calls.append(name)
            return result

        return call

    for name in ("stream_keys", "daughter_keys", "keyed_uniforms"):
        monkeypatch.setattr(native_rng, name, record(name, getattr(native_rng, name)))

    start = 2**40 + 7
    roots, keys, draws = expected = _lineage_block(seed, start, 53)
    assert set(calls) == {"stream_keys", "daughter_keys", "keyed_uniforms"}
    assert np.unique(roots).size == roots.size
    assert np.unique(keys).size == keys.size
    assert np.all((draws >= 0.0) & (draws < 1.0))

    # The same global ranges run in reverse submission order at each budget.
    blocks = [(0, 3), (3, 17), (20, 1), (21, 32)]
    for workers in (1, 2, 4):
        barrier = Barrier(workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            queued = [
                pool.submit(_worker_block, barrier, seed, start + offset, n)
                for offset, n in reversed(blocks)
            ]
            thread_ids, parts = zip(*(job.result() for job in reversed(queued)), strict=True)
        assert len(set(thread_ids)) == workers
        for partition, whole in zip(zip(*parts, strict=True), expected, strict=True):
            np.testing.assert_array_equal(np.concatenate(partition), whole)

    permutation = np.random.default_rng(8).permutation(roots.size)
    reversed_keys = keys[permutation, ::-1]
    replay = lineage.keyed_uniforms(reversed_keys, 11).reshape(53, 3, 11)
    np.testing.assert_array_equal(replay[:, :, :7], draws[permutation, ::-1])
    assert not np.array_equal(roots, kinematics.stream_keys(seed ^ 1, 53, start=start))


def test_daughter_addresses_separate_processes_and_preserve_shapes(native_rng):
    roots = kinematics.stream_keys(9, 11)[::2]
    shell = lineage.daughter_keys(roots[:, None], lineage.PROCESS_SHELL, [0, 1])
    pair = lineage.daughter_keys(roots[:, None], lineage.PROCESS_PAIR_PHOTON, [0, 1])
    assert shell.shape == pair.shape == (6, 2)
    assert shell.dtype == pair.dtype == np.uint64
    assert np.intersect1d(shell, pair).size == 0
    scalar = lineage.daughter_keys(roots[2], lineage.PROCESS_SHELL, 1)
    assert isinstance(scalar, np.uint64) and scalar == shell[2, 1]
    assert lineage.daughter_keys(roots[:0, None], lineage.PROCESS_SHELL, [0, 1]).shape == (0, 2)
    assert lineage.keyed_uniforms(roots[:0], 7).shape == (0, 7)
    assert lineage.keyed_uniforms(roots, 0).shape == (6, 0)


def test_native_rng_rejects_invalid_shapes_and_capacity(native_rng):
    roots = np.arange(5, dtype=np.uint64)
    with pytest.raises(ValueError, match="same shape"):
        native_rng.daughter_keys(roots, 1, roots[:1])
    with pytest.raises(OverflowError, match="electron index"):
        native_rng.stream_keys(3, 2, 2**64 - 1)
    with pytest.raises(ValueError, match="too large"):
        native_rng.keyed_uniforms(roots[:0], 2**61)


def _ordered_ulps(a, b):
    """ULP distance between float64 arrays, ordered so that -0.0 == +0.0."""
    keys = [
        np.where(x.view(np.int64) < 0, np.int64(-(2**63)) - x.view(np.int64), x.view(np.int64))
        for x in (a, b)
    ]
    return np.abs(keys[0] - keys[1])


@pytest.mark.parametrize(("root", "start"), [(7, 0), (2**64 - 1, 2**40), (20261126, 123)])
def test_counter_normals_stay_within_the_scipy_budget(native_rng, root, start):
    # Qualification only: kinematics.counter_normals keeps SciPy in production.
    from scipy.special import ndtri

    uniforms = kinematics.counter_uniforms(root, 50_000, 4, start=start)
    expected = ndtri(uniforms)
    normals = native_rng.counter_normals(root, 50_000, 4, start)
    assert normals.shape == expected.shape and normals.dtype == np.float64

    # Budget: 8 ULP per draw (5 seen on macOS arm64, where SciPy contracts FMAs).
    gaps = _ordered_ulps(normals, expected)
    assert gaps.max() <= 8
    # No one-signed lean: differing draws split about evenly above and below.
    differ = normals != expected
    if differ.any():
        assert abs(np.mean(np.sign(normals[differ] - expected[differ]))) < 0.05

    # A block addresses the same draws as the matching slice of a larger run.
    block = native_rng.counter_normals(root, 17, 4, start + 1000)
    np.testing.assert_array_equal(block, normals[1000:1017])
    # Narrow beam draws must preserve the same stream across full and partial batches.
    for width in (1, 2):
        narrow = native_rng.counter_normals(root, 67, width, start + 1000)
        np.testing.assert_array_equal(narrow, normals[1000:1067, :width])
    assert native_rng.counter_normals(root, 0, 4, start).shape == (0, 4)
    assert native_rng.counter_normals(root, 3, 0, start).shape == (3, 0)
    with pytest.raises(ValueError, match="too large"):
        native_rng.counter_normals(root, 2**61, 2**61, start)
