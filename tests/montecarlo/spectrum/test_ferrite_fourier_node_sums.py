"""Ferrite qualification for the host Fourier envelope correction."""

from inspect import isbuiltin

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite._util.env import env_value
from pyrite.montecarlo.spectrum.cxr import _fourier_host as host

_FLAG = "PYRITE_FERRITE_FOURIER_NODE_SUMS"


@pytest.fixture
def native():
    if env_value(_FLAG) == "1":
        extension = load_native_cpu(force=True)
    else:
        extension = pytest.importorskip("_pyrite_ferrite")
    assert isbuiltin(getattr(extension, "spectrum_node_sum_blocks", None))
    return extension


@pytest.mark.parametrize("line_count", [0, 1, 40, host._NODE_SUM_BLOCK + 17])
@pytest.mark.parametrize("node_count", [0, 6])
def test_native_blocks_and_reduced_nodes(native, monkeypatch, line_count, node_count):
    rng = np.random.default_rng(709)
    # Scale one puts the last two nonzero nodes exactly on either side of the
    # archived series switch for the first line. The strided node view also
    # exercises staging in the Python caller.
    e = rng.uniform(-1.0, 1.0, line_count)
    e[:1] = 0.0
    q = rng.uniform(-1.0, 1.0, line_count)
    nodes = np.array([-0.61, 0, -0.13, 0, 0, 0, 0.11, 0, np.nextafter(0.2, 0), 0, 0.2, 0])
    nodes = nodes[: 2 * node_count : 2]
    contiguous_nodes = np.ascontiguousarray(nodes)
    blocks = (line_count + host._NODE_SUM_BLOCK - 1) // host._NODE_SUM_BLOCK
    expected = np.zeros((blocks, node_count))
    host._node_sum_blocks(e, q, contiguous_nodes, 1.0, expected)
    actual = native.spectrum_node_sum_blocks(e, q, contiguous_nodes, 1.0)
    assert actual.dtype == np.float64
    assert actual.shape == expected.shape

    # Near the closed-form switch, libm rounding in sine is amplified by
    # subtraction. Weight-scale absolute tolerance also covers cancellation.
    atol = 64 * np.finfo(np.float64).eps * np.abs(q).sum()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)

    monkeypatch.setenv(_FLAG, "1")
    reduced = host._host_node_sums(e, q, nodes, np.pi)
    np.testing.assert_array_equal(reduced, actual.sum(axis=0))


def test_native_cancellation_keeps_the_last_block(native, monkeypatch):
    e = np.zeros(host._NODE_SUM_BLOCK + 1)
    q = np.tile([1.0, -1.0], host._NODE_SUM_BLOCK // 2)
    q = np.append(q, 2.0**-40)
    nodes = np.array([0.0])
    partial = native.spectrum_node_sum_blocks(e, q, nodes, 1.0)
    np.testing.assert_array_equal(partial[:, 0], [0.0, q[-1] / 3.0])

    monkeypatch.setenv(_FLAG, "1")
    np.testing.assert_array_equal(host._host_node_sums(e, q, nodes, np.pi), [q[-1] / 3.0])


def test_forced_fourier_host_calls_native(native, monkeypatch):
    n = 48
    energy = np.linspace(2000.0, 2009.5, n)
    a = np.linspace(0.15, 0.7, n)
    weight = np.linspace(0.4, 1.0, n)
    axis = (2000.0, 0.5, 20)
    monkeypatch.setenv(_FLAG, "0")
    expected = host.host_fourier_bin_mean_reduce(energy, a, weight, axis)

    kernel = native.spectrum_node_sum_blocks
    calls = []

    def record_call(e, q, nodes, scale):
        calls.append((e.size, nodes.size))
        return kernel(e, q, nodes, scale)

    monkeypatch.setattr(native, "spectrum_node_sum_blocks", record_call)
    monkeypatch.setenv(_FLAG, "1")
    actual = host.host_fourier_bin_mean_reduce(energy, a, weight, axis)
    assert calls == [(n, 24)]
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0)


def test_default_uses_numba_and_stale_wheel_fails_when_forced(monkeypatch):
    monkeypatch.setenv(_FLAG, "0")

    def unexpected_load(*, force):
        pytest.fail("The default path requested a native module.")

    monkeypatch.setattr(host, "load_native_cpu", unexpected_load)
    e = np.array([0.0])
    q = np.array([1.0])
    np.testing.assert_array_equal(host._host_node_sums(e, q, e, np.pi), [1.0 / 3.0])

    monkeypatch.setenv(_FLAG, "1")
    monkeypatch.setattr(host, "load_native_cpu", lambda *, force: object())
    with pytest.raises(RuntimeError, match="wheel with the kernel"):
        host._host_node_sums(e, q, e, np.pi)
