"""Bit-exactness and paired timing of Ferrite's NumPy-compatible generators.

Checks PCG64 and Philox streams (uniform, normal, bounded integers) against
NumPy over long runs, then times array draws and the per-incident Philox
construction used by the channeling samplers.

Run with the built wheel on PYTHONPATH:
  pixi run --locked python .github/qualification/ferrite_numpy_rng.py
"""

import platform
import statistics
from time import perf_counter

import _pyrite_ferrite as ferrite
import numpy as np

PAIRS = 9
LONG = 5_000_000


def check_streams():
    for name, ours, ref in (
        ("PCG64", ferrite.NumpyGenerator(20261126), np.random.Generator(np.random.PCG64(20261126))),
        (
            "Philox",
            ferrite.NumpyGenerator.philox(key=2**64 + 9),
            np.random.Generator(np.random.Philox(key=2**64 + 9)),
        ),
    ):
        same = [
            np.array_equal(ours.random(LONG), ref.random(LONG)),
            np.array_equal(ours.standard_normal(LONG), ref.standard_normal(LONG)),
            np.array_equal(ours.integers(-7, 2**40, LONG), ref.integers(-7, 2**40, LONG)),
            np.array_equal(ours.integers(0, 6, LONG), ref.integers(0, 6, LONG)),
            np.array_equal(ours.random_raw(8), ref.bit_generator.random_raw(8)),
        ]
        print(f"{name}: {4 * LONG} draws bit-exact: {all(same)}")


def paired(label, reference, candidate, *args):
    reference(*args), candidate(*args)
    times = {reference: [], candidate: []}
    for _ in range(PAIRS):
        for arm in times:
            t0 = perf_counter()
            arm(*args)
            times[arm].append(perf_counter() - t0)
    ref_ms, cand_ms = (statistics.median(times[arm]) * 1e3 for arm in times)
    print(
        f"{label}: NumPy {ref_ms:.3f} ms, Ferrite {cand_ms:.3f} ms, speedup {ref_ms / cand_ms:.2f}x"
    )


def time_arrays():
    for n in (1_000, 100_000, 1_000_000):
        ours, ref = ferrite.NumpyGenerator(5), np.random.default_rng(5)
        paired(f"random({n})", ref.random, ours.random, n)
        paired(f"standard_normal({n})", ref.standard_normal, ours.standard_normal, n)
        paired(f"integers(0, 37, {n})", ref.integers, ours.integers, 0, 37, n)


def time_per_incident(n_incidents=2_000, n_draws=8):
    keys = [int(k) for k in np.random.default_rng(1).integers(0, 2**63, n_incidents)]

    def numpy_arm():
        for key in keys:
            np.random.Generator(np.random.Philox(key=key)).random(n_draws)

    def ferrite_arm():
        for key in keys:
            ferrite.NumpyGenerator.philox(key=key).random(n_draws)

    paired(f"{n_incidents} Philox constructions x {n_draws} draws", numpy_arm, ferrite_arm)


def main():
    print(f"{platform.machine()} {platform.python_version()} NumPy {np.__version__}")
    check_streams()
    time_arrays()
    time_per_incident()


if __name__ == "__main__":
    main()
