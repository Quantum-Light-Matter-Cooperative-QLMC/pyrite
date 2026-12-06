"""Pair warm CPU timings at the uniform-grid detector filter boundary."""

from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d

from pyrite._native_cpu import load_native_cpu

SEED = 1749
REPEATS = 11


def workloads():
    rng = np.random.default_rng(SEED)
    yield rng.exponential(size=64), 0.9, 200
    yield rng.exponential(size=4096), 3.2, 50
    yield rng.exponential(size=(32, 2048)), 3.2, 10
    yield rng.exponential(size=(256, 4096)), 6.5, 2
    yield rng.exponential(size=(32, 4096))[:, ::2], 3.2, 10
    yield rng.exponential(size=(32, 2048)).astype(np.float32), 3.2, 10


def scipy_filter(values, sigma):
    return gaussian_filter1d(np.asarray(values, dtype=float), sigma, mode="constant", cval=0.0)


def sample(filter_spectrum, values, sigma, calls):
    start = perf_counter()
    for _ in range(calls):
        filter_spectrum(values, sigma)
    return (perf_counter() - start) * 1e6 / calls


def main():
    native = load_native_cpu(force=True)
    assert native is not None
    compiled = import_module(native.detector_gaussian_filter.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    print(f"{compiled.__file__}\n{REPEATS} paired warm samples, alternating order, seed {SEED}")

    def ferrite_filter(values, sigma):
        return native.detector_gaussian_filter(
            np.ascontiguousarray(values, dtype=np.float64), sigma
        )

    arms = [("SciPy", scipy_filter), ("Ferrite", ferrite_filter)]
    for values, sigma, calls in workloads():
        expected = scipy_filter(values, sigma)
        actual = ferrite_filter(values, sigma)
        # Both arms have already run once on this workload before timing.
        epsilon = np.finfo(np.float64).eps
        np.testing.assert_allclose(actual, expected, rtol=64 * epsilon, atol=0)
        error = np.abs(actual - expected)
        print(
            f"\n{values.shape}, {values.dtype}, C-order={values.flags.c_contiguous}, "
            f"sigma={sigma}, {calls} calls/sample, max error "
            f"{error.max():.3g} absolute / {(error / expected).max():.3g} relative"
        )
        del actual, expected, error

        durations = {name: [] for name, _ in arms}
        for repeat in range(REPEATS):
            for name, func in arms if repeat % 2 == 0 else reversed(arms):
                durations[name].append(sample(func, values, sigma, calls))
        for name, timings in durations.items():
            print(
                f"{name:7s} {median(timings):9.2f} [{min(timings):.2f}, {max(timings):.2f}] us/call"
            )
        ratio = median(durations["Ferrite"]) / median(durations["SciPy"])
        print(f"Ferrite median change {100 * (ratio - 1):+.1f}%")
    print(f"Process peak RSS (native OS units): {getrusage(RUSAGE_SELF).ru_maxrss}")


if __name__ == "__main__":
    main()
