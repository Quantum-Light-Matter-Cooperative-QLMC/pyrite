"""Paired timing of uncached result metrics with SciPy and the Ferrite wheel.

Run with the built wheel on PYTHONPATH and PYRITE_MC_BACKEND=cpu.
"""

import argparse
import cProfile
import platform
import pstats
import resource
import statistics
import sys
from contextlib import nullcontext
from time import perf_counter
from unittest.mock import patch

import numpy as np
import scipy

from pyrite.results import Settings, metrics
from pyrite.results._ferrite_peaks import FerritePeaks

SEED = 1738
WORKLOADS = {
    "line-scan": (3720, 400),
    "fine-strided": (256, 4096),
}


def records(workload):
    count, samples = WORKLOADS[workload]
    rng = np.random.default_rng(SEED)
    x = np.linspace(0.0, 1.0, samples)
    energy = 1000.0 + 4000.0 * x**1.2
    brem = 0.05 + 0.01 * rng.random(samples)
    for i in range(count):
        center = rng.uniform(0.15, 0.8)
        spec = (
            3.0 * np.exp(-(((x - center) / 0.012) ** 2))
            + np.exp(-(((x - center - 0.1) / 0.004) ** 2))
            + 0.02 * rng.random(samples)
        )
        if i % 4 == 0:
            spec -= 0.01
        if workload == "fine-strided":
            backing = np.empty((samples, 2), dtype=np.float64)
            backing[:, 0] = spec
            spec = backing[:, 0]
        yield {"E_grid": energy, "spec": spec, "brem": brem, "scale": 2.5}


def run(data, settings, adapter, *, profile=False):
    context = (
        nullcontext()
        if adapter is None
        else patch.multiple(metrics, find_peaks=adapter.find_peaks, peak_widths=adapter.peak_widths)
    )
    with context:
        if profile:
            profiler = cProfile.Profile()
            profiler.enable()
        start = perf_counter()
        for record in data:
            metrics.cxr_metrics(record, settings)
        elapsed = perf_counter() - start
        if profile:
            profiler.disable()
            pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(15)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--arm", choices=("paired", "scipy", "ferrite"), default="paired")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    count, samples = WORKLOADS[args.workload]
    data = list(records(args.workload))
    settings = Settings()
    adapters = {"scipy": None}
    if args.arm != "scipy":
        adapters["ferrite"] = FerritePeaks()
    arms = list(adapters) if args.arm == "paired" else [args.arm]
    runs = {arm: [] for arm in arms}
    print(
        f"{platform.machine()} Python {platform.python_version()} NumPy {np.__version__} "
        f"SciPy {scipy.__version__}, seed {SEED}, {count} x {samples}, {args.workload}"
    )
    if "ferrite" in adapters:
        print(f"Ferrite fused contour: {adapters['ferrite'].fused}")
    for arm in arms:
        run(data, settings, adapters[arm])
    for repeat in range(args.repeats):
        for arm in arms if repeat % 2 == 0 else reversed(arms):
            runs[arm].append(run(data, settings, adapters[arm]))
    for arm, values in runs.items():
        print(
            f"{arm:7s} {len(values)} repeats: {statistics.median(values) * 1000:.2f} ms "
            f"[{min(values) * 1000:.2f}, {max(values) * 1000:.2f}]"
        )
    if args.arm == "paired":
        ratios = [a / b for a, b in zip(runs["scipy"], runs["ferrite"], strict=True)]
        print(
            f"Paired speedup: {statistics.median(ratios):.3f}x [{min(ratios):.3f}, {max(ratios):.3f}]"
        )
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"Process peak RSS: {peak_rss / (2**20 if sys.platform == 'darwin' else 2**10):.1f} MiB")
    if args.profile:
        for arm in arms:
            print(f"{arm} profile")
            run(data, settings, adapters[arm], profile=True)


if __name__ == "__main__":
    main()
