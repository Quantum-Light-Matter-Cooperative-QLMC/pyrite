"""Paired CPU qualification of ordered layer attenuation on resolved rows."""

import argparse
import cProfile
import platform
import pstats
from functools import partial
from statistics import median
from time import perf_counter
from tracemalloc import get_traced_memory, start, stop
from unittest.mock import patch

import numpy as np

from pyrite.materials import attenuation

SEED = 1735
CASES = (
    ("single ray", 1, 1, 1, False, 4096),
    ("channeling grid", 32, 512, 1, False, 256),
    ("layered channeling grid (dense mu)", 64, 4096, 3, False, 8),
    ("finite exit rows", 1, 65536, 3, True, 16),
)


def workload(rng, energies, depths, count, finite):
    thickness = 2.0e4
    bounds = np.linspace(0.0, thickness, count + 1)
    z = rng.uniform(0.0, thickness, size=(1, depths))
    exit_distance = rng.uniform(0.0, thickness, size=z.shape) if finite else None
    layers = [
        (top, bottom, rng.uniform(1e-6, 1e-4, size=(energies, 1)))
        for top, bottom in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    return z, exit_distance, layers


def seconds_per_call(evaluate, loops):
    start_time = perf_counter()
    for _ in range(loops):
        evaluate()
    return (perf_counter() - start_time) / loops


def peak_allocation(evaluate):
    start()
    try:
        # NumPy output is tracked here. The Rust allocation is reported by nbytes.
        result = evaluate()
        return get_traced_memory()[1] / 1024, result.nbytes / 1024
    finally:
        stop()


def measure(evaluators, loops, repeats, profile):
    samples = {name: [] for name in evaluators}
    order = list(evaluators)
    for evaluate in evaluators.values():
        evaluate()
    for repeat in range(repeats):
        for name in order[:: -1 if repeat % 2 else 1]:
            samples[name].append(seconds_per_call(evaluators[name], loops))
    for name, timings in samples.items():
        peak, output = peak_allocation(evaluators[name])
        middle, low, high = (value * 1e6 for value in (median(timings), min(timings), max(timings)))
        print(
            f"  {name:7s} {middle:10.3f} [{low:.3f}, {high:.3f}] us/call"
            f"  traced peak={peak:.1f} KiB, output={output:.1f} KiB"
        )
        if profile:
            profiler = cProfile.Profile()
            profiler.runcall(seconds_per_call, evaluators[name], loops)
            pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(10)
    if "ferrite" in samples:
        print(
            f"  NumPy / Ferrite median: {median(samples['numpy']) / median(samples['ferrite']):.3f}x"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--repeats", type=int, default=9)
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("--repeats must be positive")
    rng = np.random.default_rng(SEED)
    print(
        f"{platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}, "
        f"seed {SEED}, {options.repeats} repeats"
    )
    # Substitute resolved rows at the existing evaluator seam outside the timing.
    with patch.object(attenuation, "_mu_total_inv_ang", lambda resolved, _energy: resolved):
        for label, energies, depths, count, finite, loops in CASES:
            z, exit_distance, layers = workload(rng, energies, depths, count, finite)
            if count > 1 and not finite:
                # The current channeling cross-section evaluator returns full grids.
                layers = [(top, bottom, mu.repeat(depths, axis=1)) for top, bottom, mu in layers]
            n_z = -0.32
            print(f"{label} ({energies}x{depths}, {count} layers, {loops} calls/repeat)")

            baseline = partial(
                attenuation._stack_tau, layers, z, n_z, None, exit_distance_ang=exit_distance
            )
            evaluators = {"numpy": baseline}
            if not options.baseline_only:
                ferrite = partial(
                    attenuation._ferrite_stack_tau, layers, z, n_z, exit_distance_ang=exit_distance
                )
                expected, actual = baseline(), ferrite()
                np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
                evaluators["ferrite"] = ferrite
            measure(evaluators, loops, options.repeats, options.profile)


if __name__ == "__main__":
    main()
