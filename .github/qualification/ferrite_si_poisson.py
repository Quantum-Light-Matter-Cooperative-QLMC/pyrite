"""Paired CPU timings for the private Ferrite silicon Poisson expectation."""

import platform
import resource
import statistics
import sys
from functools import partial
from importlib import import_module
from timeit import Timer

import numpy as np

from pyrite._native_cpu import load_native_cpu
from pyrite.detectors._si_sensor import _poisson_expected

SEED = 341
EXPOSURE_S = 0.75
REPEATS = 10


def _native_expected(kernel, grid, density, time_s):
    return kernel(
        np.require(grid, dtype=float, requirements=("C", "A")),
        np.require(density, dtype=float, requirements=("C", "A")),
        time_s,
    )


def _paired_timings(baseline, native, calls):
    timers = [Timer(baseline), Timer(native)]
    for timer in timers:
        timer.timeit(number=calls)
    timings = [[], []]
    for repeat in range(REPEATS):
        for arm in (repeat % 2, 1 - repeat % 2):
            elapsed = timers[arm].timeit(number=calls)
            timings[arm].append(elapsed * 1e6 / calls)
    return [
        f"{statistics.median(samples):.2f} [{min(samples):.2f}, {max(samples):.2f}]"
        for samples in timings
    ]


def _strided_copy(values, dtype):
    backing = np.empty(values.size * 2, dtype=dtype)
    view = backing[::2]
    view[:] = values
    return view


def main():
    native = load_native_cpu(force=True)
    kernel = native.si_poisson_expected
    print(f"{platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}")
    print(f"Wheel extension {import_module(kernel.__module__).__file__}")
    print(f"Seed {SEED}, live time {EXPOSURE_S} s, {REPEATS} paired warm repeats")
    print("| Nodes | Grid and layout | Calls per repeat | NumPy µs | Ferrite µs |")
    print("| ---: | --- | ---: | ---: | ---: |")
    for nodes, calls in ((512, 1000), (65_536, 50)):
        density = np.random.default_rng(SEED).uniform(-0.25, 2.0, size=nodes)
        uniform = np.linspace(100.0, 30_000.0, nodes)
        graded = np.geomspace(100.0, 30_000.0, nodes)
        cases = (
            ("uniform, contiguous", uniform, density),
            ("graded, contiguous", graded, density),
            (
                "graded, strided float64 grid and float32 density",
                _strided_copy(graded, np.float64),
                _strided_copy(density, np.float32),
            ),
        )
        for label, grid, rates in cases:
            args = (grid, rates, EXPOSURE_S)
            baseline = partial(_poisson_expected, *args)
            ferrite = partial(_native_expected, kernel, *args)
            np.testing.assert_array_equal(baseline().view(np.uint64), ferrite().view(np.uint64))
            previous, candidate = _paired_timings(baseline, ferrite, calls)
            print(f"| {nodes:,} | {label} | {calls} | {previous} | {candidate} |")
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    print(
        f"Combined process peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor:.1f} MiB"
    )


if __name__ == "__main__":
    main()
