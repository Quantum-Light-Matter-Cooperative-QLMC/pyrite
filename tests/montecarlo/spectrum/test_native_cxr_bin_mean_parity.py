"""Qualify the optional Ferrite kernel against the host bin-mean implementation.

Validation: sinc-bin-integration, sinc-bin-far-envelope
"""

import os
from functools import partial
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite import _native_cpu
from pyrite.montecarlo.spectrum.cxr import _bin_quadrature as bq
from pyrite.montecarlo.spectrum.cxr._bin_mean_jit import (
    _host_near_far_edges_reduce,
    _near_far_bins,
    host_near_far_edges_reduce,
)


@pytest.fixture(scope="module")
def native():
    forced = os.environ.get("PYRITE_TEST_FERRITE_BIN_MEAN") == "1"
    if not forced:
        pytest.importorskip("_pyrite_ferrite")
    wheel = _native_cpu.load_native_cpu(force=True)
    if not forced and not hasattr(wheel, "spectrum_near_far_bins_parallel"):
        pytest.skip("wheel predates parallel bin means")
    kernel = wheel.spectrum_near_far_bins_parallel
    module = import_module(kernel.__module__)
    assert isinstance(module.__spec__.loader, ExtensionFileLoader)
    return kernel


def _compare(native, e, a, w, edges, widths, *, inv_width=None):
    got = _host_near_far_edges_reduce(native, e, a, w, edges, inv_width, exact_widths=widths)
    numba = _host_near_far_edges_reduce(
        _near_far_bins, e, a, w, edges, inv_width, exact_widths=widths
    )
    inv_width = 1.0 / np.diff(edges) if inv_width is None else inv_width
    limit = bq.BIN_MEAN_EXACT_WIDTHS if widths is None else widths
    oracle = w @ bq._host_bin_mean(a, e, edges, inv_width, None if np.isinf(limit) else limit)
    assert got.shape == (len(edges) - 1,)
    assert got.dtype == np.float64
    scale = np.max(np.abs(oracle))
    # Allow libm differences and cancellation in differences of two near tails.
    np.testing.assert_allclose(got, numba, rtol=0, atol=1e-12 * scale)
    # Budget 1e-15 per tail endpoint for the preamble's Si accuracy and FP64
    # rounding. Inverse width amplifies both errors in the bin mean.
    oracle_atol = 1e-12 * scale + 2e-15 * np.dot(np.abs(w), np.pi / a) * inv_width
    np.testing.assert_array_less(np.abs(got - oracle), oracle_atol)
    for threads in (1, 2, 4):
        replay = _host_near_far_edges_reduce(
            partial(native, threads=threads), e, a, w, edges, inv_width, exact_widths=widths
        )
        np.testing.assert_array_equal(got.view(np.uint64), replay.view(np.uint64))
    return got


@pytest.mark.parametrize("widths", [None, np.inf, 2.0])
def test_irregular_bins_with_edge_and_off_grid_resonances(native, widths):
    rng = np.random.default_rng(1320)
    edges = np.r_[np.linspace(600.0, 800.0, 401), 800.001, 800.08, 801.0, 890.0]
    # Include signed and zero weights, an edge resonance, and very different line widths.
    e = np.r_[rng.uniform(590.0, 840.0, 400), 800.0, -50.0, 1e4]
    a = np.pi / np.exp(rng.uniform(np.log(1e-3), np.log(80.0), e.size))
    w = rng.uniform(-1.0, 1.0, e.size)
    w[::19] = 0.0
    _compare(native, e, a, w, edges, widths, inv_width=1.0 / np.diff(edges))


def test_exact_bin_mean_at_all_sine_integral_joins(native):
    joins = np.array([4.0, 8.0, 48.0]) / (2 * np.pi)
    endpoints = np.sort((joins[:, None] + np.array([-0.001, 0, 0.001])).ravel())
    edges = np.r_[-80.0, -endpoints[::-1], -0.001, 0.0, 0.001, endpoints, 80.0]
    _compare(native, np.array([0.0]), np.array([np.pi]), np.array([1.0]), edges, np.inf)


def test_float32_near_far_boundary_on_both_sides(native):
    e = np.array([1.6e6])
    a = np.array([np.pi])
    w = np.array([1.0])
    delta = 2.0**-16
    offsets = np.array([63.0, 64.0 - delta, 64.0, 64.0 + delta, 67.0])
    edges = e[0] + np.r_[-offsets[::-1], 0.0, offsets]
    far, envelope = bq._far_envelope_float32(a, e, edges, 64.0)
    np.testing.assert_array_equal(
        far[0], [True, True, False, False, False, False, False, False, True, True]
    )
    got = _compare(native, e, a, w, edges, 64.0)
    np.testing.assert_array_equal(got[far[0]].view(np.uint64), envelope[far].view(np.uint64))


@pytest.mark.parametrize(("lines", "edges"), [(0, [1.0, 2.0, 3.0]), (1, [1.0])])
def test_empty_binding_is_an_exact_noop(native, lines, edges):
    edges = np.asarray(edges)
    line = np.ones(lines)
    line32 = line.astype(np.float32)
    edge32 = edges.astype(np.float32)
    inv_width = 1.0 / np.diff(edges)
    out = np.full(inv_width.size, 2.0)
    assert (
        native(line, line, line, line32, line32, line32, edges, edge32, edge32, inv_width, 64, out)
        is None
    )
    np.testing.assert_array_equal(out, 2.0)
    np.testing.assert_array_equal(
        _host_near_far_edges_reduce(native, line, line, line, edges), np.zeros(inv_width.size)
    )


def test_binding_accumulates_and_rejects_bad_buffers(native):
    line = np.ones(1)
    line32 = line.astype(np.float32)
    edges = np.array([65.0, 66.0, 68.0])
    edge32 = edges.astype(np.float32)
    inv_width = 1.0 / np.diff(edges)
    out = np.full(2, 0.5)
    args = (
        line,
        line * np.pi,
        line,
        line32,
        np.zeros_like(line32),
        line32,
        edges,
        edge32,
        np.zeros_like(edge32),
        inv_width,
        64.0,
    )
    assert native(*args, out) is None
    _, expected = bq._far_envelope_float32(args[1], line, edges, 64.0)
    np.testing.assert_array_equal(out.view(np.uint64), (0.5 + expected[0]).view(np.uint64))
    with pytest.raises(ValueError, match="line array lengths"):
        native(line[:0], *args[1:], out)
    with pytest.raises(ValueError, match="edge array lengths"):
        native(*args[:7], edge32[:-1], *args[8:], out)
    with pytest.raises(ValueError, match="bin array lengths"):
        native(*args, out[:-1])
    with pytest.raises(ValueError, match="out must be aligned and C-contiguous"):
        native(*args, np.zeros(4)[::2])


def test_segmented_host_reuses_shared_edges_without_changing_bin_sums(native, monkeypatch):
    from pyrite.montecarlo.spectrum.cxr import _bin_mean_jit as bins
    from pyrite.montecarlo.spectrum.cxr._fourier_host import host_segmented_bin_mean_reduce

    rng = np.random.default_rng(1737)
    edges = 600 + np.r_[0, np.cumsum(rng.uniform(0.1, 0.4, 517))]
    e = edges[[0, 1, 128, 255, 256, 257, 511, 512, 517]]
    a = np.pi / np.array([0.5, 0.1, 2, 1, 10, 0.002, 1, 3, 0.6])
    w = rng.uniform(-1, 1, e.size)
    inv = 1.0 / np.diff(edges)
    monkeypatch.setenv("PYRITE_FERRITE_BIN_MEAN", "1")

    def unexpected_numba(*args):
        pytest.fail("forced host reduction used Numba")

    monkeypatch.setattr(bins, "_near_far_bins", unexpected_numba)
    got = host_segmented_bin_mean_reduce(e, a, w, edges, inv)
    # Single bins cannot reuse tails. Compare to the same native primitive
    # to isolate ordering, including at both tile seams and the short tile.
    single = np.concatenate(
        [_host_near_far_edges_reduce(native, e, a, w, edges[i : i + 2]) for i in range(inv.size)]
    )
    np.testing.assert_array_equal(got.view(np.uint64), single.view(np.uint64))


def test_default_uses_active_thread_budget_and_accepts_unaligned_inputs(native, monkeypatch):
    from pyrite.montecarlo.spectrum.cxr import _bin_mean_jit as bins

    seen = []

    def observe(*args, threads):
        seen.append(threads)
        return native(*args, threads=threads)

    monkeypatch.delenv("PYRITE_FERRITE_BIN_MEAN", raising=False)
    wheel = _native_cpu.load_native_cpu(force=True)
    monkeypatch.setattr(wheel, "spectrum_near_far_bins_parallel", observe)
    edges = np.ndarray(17, dtype=np.float64, buffer=bytearray(137), offset=1)
    edges[:] = np.arange(17)
    args = ([2.5], [1.0], [1.0], edges)
    expected = _host_near_far_edges_reduce(native, *args)
    for threads in (3, 1):
        monkeypatch.setattr(bins, "get_num_threads", lambda threads=threads: threads)
        np.testing.assert_array_equal(host_near_far_edges_reduce(*args), expected)
    assert seen == [3, 1]
    monkeypatch.setenv("PYRITE_FERRITE_BIN_MEAN", "0")
    np.testing.assert_array_equal(
        host_near_far_edges_reduce(*args), _host_near_far_edges_reduce(_near_far_bins, *args)
    )
    assert seen == [3, 1]


@pytest.mark.parametrize("wheel", [None, SimpleNamespace(spectrum_near_far_bins=lambda: None)])
def test_missing_or_serial_wheel_falls_back_unless_forced(monkeypatch, wheel):
    monkeypatch.delenv("PYRITE_FERRITE_BIN_MEAN", raising=False)
    monkeypatch.setattr(_native_cpu, "_import_native_cpu", lambda *, required: wheel)
    args = ([1.0], [1.0], [1.0], [0.0, 1.0])
    np.testing.assert_array_equal(
        host_near_far_edges_reduce(*args), _host_near_far_edges_reduce(_near_far_bins, *args)
    )
    monkeypatch.setenv("PYRITE_FERRITE_BIN_MEAN", "1")
    with pytest.raises(RuntimeError, match="spectrum_near_far_bins_parallel"):
        host_near_far_edges_reduce(*args)
