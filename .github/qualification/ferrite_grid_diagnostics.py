"""Measure the installed CPU diagnostic kernels against the NumPy path."""

import os
import platform
import resource
from statistics import median
from time import perf_counter_ns

import numpy as np

from pyrite._native_cpu import load_native_cpu
from pyrite.energy_grid import bandwidth_check as diagnostic

FLAG = "PYRITE_FERRITE_GRID_DIAGNOSTICS"
WARMUPS = 5
REPEATS = 21


def compare(label, baseline, candidate, *, dispatch=False):
    calls = (baseline, candidate)
    flags = ("0", "1" if dispatch else "0")
    for _ in range(WARMUPS):
        results = []
        for flag, call in zip(flags, calls, strict=True):
            os.environ[FLAG] = flag
            results.append(call())
    bytes_equal = 0
    for expected, actual in zip(*results, strict=True):
        expected, actual = np.asarray(expected), np.asarray(actual)
        assert expected.shape == actual.shape
        scale = float(np.max(np.abs(expected), initial=0.0))
        np.testing.assert_allclose(actual, expected, atol=8e-15 * scale, rtol=8e-15)
        bytes_equal += expected.tobytes() == actual.tobytes()

    samples = [[], []]
    for repeat in range(REPEATS):
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for i in order:
            os.environ[FLAG] = flags[i]
            start = perf_counter_ns()
            result = calls[i]()
            samples[i].append((perf_counter_ns() - start) / 1e6)
            del result

    base, native = samples
    summary = " | ".join(
        f"{median(times):.4f} [{min(times):.4f}, {max(times):.4f}]" for times in samples
    )
    print(
        f"{label} | {summary} | {median(base) / median(native):.2f}x | "
        f"{bytes_equal}/{len(results[0])}"
    )


def fixture(reference_nodes, candidate_nodes):
    def line_density(axis):
        return np.sinc((axis - 8_047.0) / 0.8) ** 2 + 0.2 * np.sinc((axis - 8_906.0) / 3.0) ** 2

    ref_axis = np.linspace(50.0, 30_000.0, reference_nodes)
    cand_axis = np.geomspace(400.0, 16_000.0, candidate_nodes)
    edges = np.arange(30.0, 30_031.0, 25.0)
    return ref_axis, line_density(ref_axis), cand_axis, line_density(cand_axis), edges


def measure(native, ref_axis, ref, cand_axis, cand, edges, quadrature):
    bin_mean = quadrature == "bin-mean"

    def histogram(values, energies):
        return diagnostic._bin_masses(energies, values, edges, quadrature=quadrature)

    def diagnostics_batch():
        intrinsic = diagnostic._intrinsic_bins(
            ref_axis, ref, cand_axis, cand, bin_eV=100.0, quadrature=quadrature
        )
        ref_bins, cand_bins = histogram(ref, ref_axis), histogram(cand, cand_axis)
        histogram_deviation = diagnostic._histogram_deviation(ref_bins, cand_bins)
        return (
            diagnostic._yield_and_centroid(ref_axis, ref),
            diagnostic._yield_and_centroid(cand_axis, cand),
            diagnostic._cells(cand_axis, quadrature),
            ref_bins,
            cand_bins,
            list(intrinsic.values()),
            list(histogram_deviation.values()),
        )

    if bin_mean:
        compare(
            "reference midpoint cells",
            lambda: (diagnostic._cells(ref_axis, quadrature),),
            lambda: (native.grid_midpoint_cells(ref_axis),),
        )
    compare(
        "reference bin masses",
        lambda: (histogram(ref, ref_axis),),
        lambda: (native.grid_bin_masses(ref_axis, ref, edges, bin_mean),),
    )
    compare(
        "reference moments",
        lambda: (diagnostic._yield_and_centroid(ref_axis, ref),),
        lambda: (native.grid_yield_and_centroid(ref_axis, ref, False),),
    )
    compare("diagnostics batch", diagnostics_batch, diagnostics_batch, dispatch=True)


def main():
    native = load_native_cpu(force=True)
    assert native is not None
    print(f"{platform.platform()} | Python {platform.python_version()} | NumPy {np.__version__}")
    print(f"{WARMUPS} warm-up pairs, {REPEATS} alternating pairs per row. Deterministic spectra.")
    print("workload | NumPy ms [min, max] | Ferrite ms [min, max] | speedup | byte-equal results")
    for reference_nodes, candidate_nodes in ((4_097, 1_367), (400_001, 13_335)):
        inputs = fixture(reference_nodes, candidate_nodes)
        for quadrature in ("node", "bin-mean"):
            print(
                f"{quadrature}, {reference_nodes:,} reference and {candidate_nodes:,} candidate nodes"
            )
            measure(native, *inputs, quadrature)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024**2 if platform.system() == "Darwin" else 1024)
    print(f"Paired process peak RSS {mib:.1f} MiB")


if __name__ == "__main__":
    main()
