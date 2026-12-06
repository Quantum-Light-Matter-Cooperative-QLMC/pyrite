"""Measure end-to-end CPU EPDL calls with hot tables and separate memo regimes."""

import argparse
import cProfile
import platform
import pstats
from statistics import median
from time import perf_counter

import numpy as np

from pyrite.materials import attenuation
from pyrite.materials import photon_cross_sections as photon

SEED = 1764
POINTS = 4096
CALLS = 48
ALUMINA = (("Al", 0.0470), ("O", 0.0705))
# Representative borosilicate constituents at oxide-glass number densities.
GLASS = (("Si", 0.0185), ("O", 0.0438), ("B", 0.0084))


def clear_memo():
    with photon._TOTAL_MEMO_LOCK:
        photon._TOTAL_MEMO.clear()


def run_batch(evaluate, grids):
    start = perf_counter()
    for grid in grids:
        evaluate(grid)
    return 1e6 * (perf_counter() - start) / len(grids)


def measure(baseline, candidate, grids, memo, repeats, profile):
    arms = [("NumPy", baseline)]
    if candidate is not None:
        arms.append(("Ferrite", candidate))
    samples = {name: [] for name, _ in arms}
    for _, evaluate in arms:
        evaluate(grids[0])
    for repeat in range(repeats):
        for name, evaluate in arms[:: -1 if repeat % 2 else 1]:
            clear_memo()
            if name == "NumPy" and memo == "hit":
                for grid in grids:
                    evaluate(grid)
            samples[name].append(run_batch(evaluate, grids))
    for name, timings in samples.items():
        print(f"  {name:7} {median(timings):8.2f} [{min(timings):.2f}, {max(timings):.2f}] us/call")
    if candidate is not None:
        print(
            f"  paired median speedup {median(np.array(samples['NumPy']) / samples['Ferrite']):.2f}x"
        )
    if profile and memo != "hit":
        for name, evaluate in arms:
            clear_memo()
            print(f"  {name} cumulative profile")
            profiler = cProfile.Profile()
            profiler.runcall(run_batch, evaluate, grids)
            pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(7)


def check_parity(baseline, candidate, grids, *, transmission):
    num_bits = 0
    max_abs = 0.0
    max_transmission = 0.0
    for grid in grids:
        expected, actual = baseline(grid), candidate(grid)
        if isinstance(expected, dict):
            expected = np.stack(tuple(expected.values()))
            actual = np.stack(tuple(actual.values()))
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        num_bits += actual.size
        max_abs = max(max_abs, np.max(np.abs(actual - expected)))
        if transmission:
            # 0.1 mm homogeneous material, with mu in inverse Angstrom.
            max_transmission = max(
                max_transmission, np.max(np.abs(np.exp(-1e6 * actual) - np.exp(-1e6 * expected)))
            )
    print(f"  {num_bits} values byte equal, max absolute error {max_abs:g}")
    if transmission:
        print(f"  max absolute transmission error at 0.1 mm {max_transmission:g}")


def workloads():
    rng = np.random.default_rng(SEED)
    line = np.geomspace(800.0, 3.0e4, POINTS)
    xray = [line * offset for offset in rng.uniform(0.99, 1.01, size=CALLS)]
    # Shuffled broad energies, including pair thresholds, as a half-strided
    # float32 input to include the cost of dtype and layout conversion.
    hard = [
        np.exp(rng.uniform(np.log(1e3), np.log(3e7), size=8 * POINTS))
        .astype(np.float32)
        .reshape(128, 256)[:, ::2]
        for _ in range(CALLS)
    ]
    return (
        (
            "Cu channels, sorted f64 4096",
            photon.photon_cross_sections_ang2,
            photon._ferrite_photon_cross_sections_ang2,
            "Cu",
            xray,
            ("none",),
        ),
        (
            "Cu total, sorted f64 4096",
            photon.total_photon_cross_section_ang2,
            photon._ferrite_total_photon_cross_section_ang2,
            "Cu",
            xray,
            ("miss", "hit"),
        ),
        (
            "Al/O attenuation, sorted f64 4096",
            attenuation._mu_total_inv_ang,
            attenuation._ferrite_mu_total_inv_ang,
            ALUMINA,
            xray,
            ("miss", "hit"),
        ),
        (
            "Si/O/B attenuation, shuffled strided f32 128x128",
            attenuation._mu_total_inv_ang,
            attenuation._ferrite_mu_total_inv_ang,
            GLASS,
            hard,
            ("miss", "hit"),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--repeats", type=int, default=9)
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("--repeats must be positive")
    print(
        f"{platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}, "
        f"seed {SEED}, {options.repeats} repeats, {CALLS} calls/repeat"
    )
    print(f"Pinned EPDL {photon.EPDL_TABLE_SHA256}")
    from functools import partial

    for label, reference, native, argument, grids, regimes in workloads():
        print(label)
        baseline = partial(reference, argument)
        candidate = None if options.baseline_only else partial(native, argument)
        if candidate is not None:
            check_parity(baseline, candidate, grids, transmission=isinstance(argument, tuple))
        for memo in regimes:
            print(f"  production total memo: {memo}")
            measure(baseline, candidate, grids, memo, options.repeats, options.profile)


if __name__ == "__main__":
    main()
