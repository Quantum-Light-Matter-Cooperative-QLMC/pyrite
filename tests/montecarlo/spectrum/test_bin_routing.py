"""Exercise the private reducer pilot without requiring a device in CI."""

import sys
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cxr import _bin_quadrature as bq
from pyrite.montecarlo.spectrum.cxr import _fourier_cuda
from pyrite.montecarlo.spectrum.cxr._bin_routing import adaptive_bin_reduction, adaptive_near_far


def _two_runs(start=50.0):
    edges = np.r_[start + np.arange(129) * 0.125, start + 16.0 + np.arange(1, 129) * 8.0]
    return edges, [(0, 128, (start + 0.0625, 0.125, 128)), (128, 256, (start + 20.0, 8.0, 128))]


def test_adaptive_near_far_ranks_spectral_work_and_leaves_dense_batches_on_fourier():
    edges, runs = _two_runs()
    energy = np.full(16, 58.0)
    narrow = np.full_like(energy, 10.0)
    broad = np.full_like(energy, np.pi / 2_000.0)
    dense = np.full(20_000, 58.0)
    with adaptive_bin_reduction() as counts:
        assert adaptive_near_far(energy, narrow, edges, runs, 64.0)
        assert not adaptive_near_far(energy, broad, edges, runs, 64.0)
        assert not adaptive_near_far(dense, np.full_like(dense, 10.0), edges, runs, 64.0)
        assert not adaptive_near_far(energy, narrow, edges, runs, None)
        assert counts == {"near_far": 1, "segmented": 3}


def test_adaptive_near_far_declines_lossy_resonance_staging():
    edges, runs = _two_runs(8_000_000.0)
    energy = np.array([8_000_008.25])
    with adaptive_bin_reduction() as counts:
        assert not adaptive_near_far(energy, np.array([10.0]), edges, runs, 64.0)
        assert counts == {"near_far": 0, "segmented": 1}


def test_rocm_matrix_cost_allows_workload_the_pairs_selector_declines():
    edges, runs = _two_runs()
    energy = np.full(128, 58.0)
    rate = np.full_like(energy, 10.0)
    with adaptive_bin_reduction():
        assert not adaptive_near_far(energy, rate, edges, runs, 64.0)
        assert adaptive_near_far(energy, rate, edges, runs, 64.0, matrix=True)


@pytest.mark.parametrize(
    ("rocm", "opt_in", "explicit", "expected"),
    [
        (True, False, False, "segmented"),
        (False, True, False, "pairs"),
        (True, True, True, "segmented"),
        (False, True, True, "segmented"),
        (True, True, False, "matrix"),
    ],
)
def test_segmented_dispatch_keeps_the_axis_and_honors_explicit_override(
    monkeypatch, rocm, opt_in, explicit, expected
):
    edges, runs = _two_runs()
    density = np.zeros(edges.size - 1)
    inv_width = 1.0 / np.diff(edges)
    energy = np.full(16, 58.0)
    rate = np.full_like(energy, 10.0)
    calls = []
    cupy = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=rocm)))
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(bq, "REAL", np.float64)

    def current_fourier(e, a, w, axes):
        calls.append("segmented")
        assert axes == [axis for _, _, axis in runs]
        return [np.ones(n) for _, _, n in axes]

    def near_far(e, a, w, actual_edges, actual_width, *, out, exact_widths, method):
        calls.append(method)
        assert actual_edges is edges
        assert actual_width is inv_width
        assert out is density
        out[:] = 1.0
        return out

    def rocm_matrix(e, a, w, actual_edges, actual_width, *, out, exact_widths, rows):
        calls.append("matrix")
        assert actual_edges is edges
        assert actual_width is inv_width
        assert out is density
        assert rows > 0
        out[:] = 1.0
        return True

    monkeypatch.setattr(_fourier_cuda, "cuda_fourier_runs_reduce", current_fourier)
    monkeypatch.setattr(bq, "run_bin_mean_reduction_kernel", near_far)
    monkeypatch.setattr(bq, "_try_adaptive_matrix", rocm_matrix)
    with ExitStack() as stack:
        if opt_in:
            stack.enter_context(adaptive_bin_reduction())
        if explicit:
            stack.enter_context(bq.bin_reduction_override("segmented"))
        result = bq._run_segmented_reduction(
            energy,
            rate,
            np.ones_like(energy),
            edges,
            inv_width,
            out=density,
            exact_widths=64.0,
            runs=runs,
        )
    assert calls == [expected]
    assert result is density
    np.testing.assert_array_equal(density, 1.0)


@pytest.mark.parametrize("fail", (False, True))
def test_adaptive_matrix_bounds_chunks_and_does_not_publish_partial_work(monkeypatch, fail):
    class OutOfMemory(Exception):
        pass

    cupy = SimpleNamespace(
        zeros_like=np.zeros_like,
        cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=OutOfMemory)),
    )
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    energy = np.arange(5.0)
    rate = np.ones(5)
    weights = np.arange(1.0, 6.0)
    edges = np.arange(4.0)
    density = np.ones(3)
    calls = []

    def matrix(aw, e, edges, inv_width, *, exact_widths):
        calls.append(len(aw))
        if fail and len(calls) == 2:
            raise OutOfMemory
        return (e[:, None] + edges[:-1]) * aw[:, None]

    monkeypatch.setattr(bq, "sincsq_bin_lineshape", matrix)
    with adaptive_bin_reduction() as counts:
        succeeded = bq._try_adaptive_matrix(
            energy, rate, weights, edges, np.ones(3), out=density, exact_widths=64.0, rows=2
        )
    assert succeeded is not fail
    if fail:
        assert calls == [2, 2]
        assert counts.get("matrix", 0) == 0
        np.testing.assert_array_equal(density, 1.0)
    else:
        assert calls == [2, 2, 1]
        assert counts["matrix"] == 1
        np.testing.assert_array_equal(density, [41.0, 56.0, 71.0])
