"""Paired host near/far bin means (#1737). Set NUMBA_NUM_THREADS for both arms."""

import os
import platform
import statistics
import tracemalloc
from functools import partial
from importlib import import_module
from time import perf_counter_ns
from unittest.mock import patch

import numba
import numpy as np

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.spectrum.cxr._bin_mean_jit import (
    _host_near_far_edges_reduce,
    _near_far_bins,
)
from pyrite.montecarlo.spectrum.cxr._fourier_host import host_segmented_bin_mean_reduce

_SEED = 1737
_REPEATS = 15
_WARMUPS = 3


def _workloads():
    rng = np.random.default_rng(_SEED)
    for lines, bins, width_range in (
        (32, 128, (0.001, 80.0)),
        (409, 900, (0.001, 80.0)),
        (2048, 512, (0.002, 0.05)),
    ):
        e = rng.uniform(590.0, 840.0, lines)
        a = np.pi / np.exp(rng.uniform(*np.log(width_range), lines))
        w = rng.uniform(-1.0, 1.0, lines)
        edges = np.linspace(600.0, 825.0, bins + 1)
        if lines == 2048:
            # Model a selected set of narrow lines arriving as strided FP32 views.
            e, a, w = (np.repeat(values.astype(np.float32), 2)[::2] for values in (e, a, w))
        yield e, a, w, edges


def _milliseconds(samples):
    return (
        f"{statistics.median(samples) / 1e6:.4f} "
        f"[{min(samples) / 1e6:.4f}, {max(samples) / 1e6:.4f}] ms"
    )


def _profile(kernel, inputs):
    kernel_times = []
    preparation_times = []

    def timed_kernel(*args):
        start = perf_counter_ns()
        kernel(*args)
        kernel_times.append(perf_counter_ns() - start)

    # Measure the call breakdown separately from the paired total timings.
    for _ in range(_REPEATS):
        start = perf_counter_ns()
        _host_near_far_edges_reduce(timed_kernel, *inputs)
        preparation_times.append(perf_counter_ns() - start - kernel_times[-1])
    return kernel_times, preparation_times


def _benchmark(inputs, kernels):
    calls = [partial(_host_near_far_edges_reduce, kernel, *inputs) for kernel in kernels]
    for _ in range(_WARMUPS):
        baseline, native = (call() for call in calls)
    error = np.max(np.abs(baseline - native))
    scale = np.max(np.abs(baseline))
    bitwise = np.array_equal(baseline.view(np.uint64), native.view(np.uint64))
    print(f"  max abs error {error:.3g}, peak-normalized {error / scale:.3g}, bitwise {bitwise}")
    np.testing.assert_allclose(native, baseline, rtol=0, atol=1e-12 * scale)

    totals = [[], []]
    for sample in range(_REPEATS):
        for index in (sample % 2, 1 - sample % 2):
            start = perf_counter_ns()
            calls[index]()
            totals[index].append(perf_counter_ns() - start)

    for name, kernel, call, total in zip(("Numba", "Ferrite"), kernels, calls, totals, strict=True):
        kernel_times, preparation_times = _profile(kernel, inputs)
        tracemalloc.start()
        try:
            call()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        print(f"  {name} total {_milliseconds(total)}, traced temporary peak {peak} B")
        print(f"    kernel + call {_milliseconds(kernel_times)}")
        print(f"    preparation {_milliseconds(preparation_times)}")


def _segmented(e, a, w, edges):
    # Alternating cell widths send the whole grid through the leftover-bin
    # route. Include segmentation, packing, dispatch and final scatter.
    edges = edges.copy()
    edges[1:-1:2] += 0.1 * (edges[1] - edges[0])
    inv = 1.0 / np.diff(edges)
    samples = [[], []]
    reference = None
    for i in range(_WARMUPS + _REPEATS):
        for j in (i % 2, 1 - i % 2):
            with patch.dict(os.environ, PYRITE_FERRITE_BIN_MEAN=str(j)):
                start = perf_counter_ns()
                got = host_segmented_bin_mean_reduce(e, a, w, edges, inv)
                elapsed = perf_counter_ns() - start
            if reference is None:
                reference = got
            np.testing.assert_allclose(
                got, reference, rtol=0, atol=1e-12 * np.max(np.abs(reference))
            )
            if i >= _WARMUPS:
                samples[j].append(elapsed)
    ratios = np.percentile(np.divide(*samples), [25, 50, 75])
    print(f"  irregular Numba {_milliseconds(samples[0])}, Ferrite {_milliseconds(samples[1])}")
    print(f"    paired speedup quartiles {ratios.round(3)}")


def main():
    if numba.config.DISABLE_JIT:
        raise SystemExit("Enable the Numba JIT for this comparison.")
    threads = numba.get_num_threads()
    native = load_native_cpu(force=True).spectrum_near_far_bins_parallel
    print(
        f"{platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}, "
        f"Numba {numba.__version__}"
    )
    print(f"Extension {import_module(native.__module__).__file__}")
    print(f"Seed {_SEED}, {_WARMUPS} warmups, {_REPEATS} alternating pairs, threads={threads}")
    for inputs in _workloads():
        e, _, _, edges = inputs
        print(
            f"{e.size} lines × {edges.size - 1} bins, {e.dtype} line inputs, stride {e.strides[0]}"
        )
        _benchmark(inputs, (_near_far_bins, partial(native, threads=threads)))
        _segmented(*inputs)


if __name__ == "__main__":
    main()
