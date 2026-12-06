"""Paired serial qualification of the Ferrite host near/far bin mean (#1737)."""

import platform
import statistics
import tracemalloc
from functools import partial
from importlib import import_module
from time import perf_counter_ns

import numba
import numpy as np

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.spectrum.cxr._bin_mean_jit import (
    _host_near_far_edges_reduce,
    _near_far_bins,
)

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


def main():
    if numba.get_num_threads() != 1 or numba.config.DISABLE_JIT:
        raise SystemExit("Use NUMBA_NUM_THREADS=1 with JIT enabled.")
    native = load_native_cpu(force=True).spectrum_near_far_bins
    print(
        f"{platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}, "
        f"Numba {numba.__version__}"
    )
    print(f"Extension {import_module(native.__module__).__file__}")
    print(f"Seed {_SEED}, {_WARMUPS} warmups, {_REPEATS} alternating pairs, one thread")
    for inputs in _workloads():
        e, _, _, edges = inputs
        print(
            f"{e.size} lines × {edges.size - 1} bins, {e.dtype} line inputs, stride {e.strides[0]}"
        )
        _benchmark(inputs, (_near_far_bins, native))


if __name__ == "__main__":
    main()
