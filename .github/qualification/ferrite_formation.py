"""Compare the serial Ferrite wheel with NumPy on coherent formation grids."""

import platform
import resource
import sys
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from statistics import median
from time import perf_counter_ns

import numpy as np

from pyrite.montecarlo.spectrum.cxr._formation import (
    FORMATION_SERIES_W2,
    formation_argument,
    formation_coefficients,
    formation_factor,
)

REPEATS = 15
WARMUPS = 3
SEED = 1750


def _inputs(pieces, energies):
    rng = np.random.default_rng(SEED)
    grid = np.linspace(1550.0, 1800.0, energies)
    v = formation_argument(
        grid,
        1e-6 * grid / grid[0],
        rng.uniform(grid[0], grid[-1], pieces),
        rng.uniform(0.02, 0.4, pieces),
        rng.uniform(-2e3, 2e3, pieces),
    )
    tau = rng.uniform(0.0, 5.0, (2, pieces))
    # Mix transparent, uniform and endpoint-dependent attenuation.
    tau[:, ::4] = 0.0
    tau[1, 1::4] = tau[0, 1::4]
    return v, *(a[:, None] for a in formation_coefficients(*tau))


def _summary(samples):
    return f"{median(samples):.3f} [{min(samples):.3f}, {max(samples):.3f}]"


def _compare(native, args):
    v, *coefficients = args

    def numpy_call():
        # Use the same float64 arithmetic for the float32 conversion case.
        return formation_factor(np.asarray(v, dtype=np.float64), *coefficients)

    def ferrite_call():
        arrays = (np.require(arg, dtype=np.float64, requirements="A") for arg in args)
        re, im = native.spectrum_host_formation_factor(*arrays, FORMATION_SERIES_W2)
        return re + 1j * im

    for _ in range(WARMUPS):
        expected = numpy_call()
        actual = ferrite_call()
    re_error = np.max(np.abs(actual.real - expected.real))
    im_error = np.max(np.abs(actual.imag - expected.imag))
    np.testing.assert_allclose(actual.real, expected.real, rtol=1.8e-15, atol=1.8e-15)
    np.testing.assert_allclose(actual.imag, expected.imag, rtol=1.8e-15, atol=1.8e-15)
    del expected, actual

    samples = {"NumPy": [], "Ferrite": []}
    arms = [("NumPy", numpy_call), ("Ferrite", ferrite_call)]
    for i in range(REPEATS):
        ordered_arms = arms if i % 2 == 0 else reversed(arms)
        for name, call in ordered_arms:
            start = perf_counter_ns()
            result = call()
            samples[name].append((perf_counter_ns() - start) / 1e6)
            del result

    baseline, ferrite = samples["NumPy"], samples["Ferrite"]
    print(
        f"{_summary(baseline)} | {_summary(ferrite)} | "
        f"{median(baseline) / median(ferrite):.2f}x | {re_error:.2g}, {im_error:.2g}"
    )


def main():
    package = import_module("_pyrite_ferrite")
    native = import_module(package.spectrum_host_formation_factor.__module__)
    assert isinstance(native.__spec__.loader, ExtensionFileLoader)
    print(f"{platform.system()} {platform.release()} {platform.machine()}")
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, {native.__file__}")
    print(f"Seed {SEED}, {WARMUPS} warmups, {REPEATS} alternating pairs per shape")
    print("pieces x energies | layout | NumPy ms | Ferrite ms | ratio | max abs error (Re, Im)")
    for pieces, energies in ((8, 1024), (32, 2048), (128, 5000)):
        print(f"{pieces} x {energies} | float64 | ", end="", flush=True)
        _compare(native, _inputs(pieces, energies))
    v, *coefficients = _inputs(32, 4096)
    print("32 x 2048 | strided float64 | ", end="", flush=True)
    _compare(native, (v[:, ::2], *coefficients))
    print("32 x 2048 | float32 to float64 | ", end="", flush=True)
    _compare(native, (v[:, ::2].astype(np.float32), *coefficients))
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        peak_rss /= 1024
    print(f"Whole-process peak RSS {peak_rss / 1024:.1f} MiB")


if __name__ == "__main__":
    main()
