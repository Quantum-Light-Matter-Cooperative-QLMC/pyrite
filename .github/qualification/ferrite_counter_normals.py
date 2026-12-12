"""ULP gap and paired timing of counter normals: Numba uniforms + SciPy vs Ferrite.

Run with the built wheel on PYTHONPATH and PYRITE_MC_BACKEND=cpu:
  pixi run --locked python .github/qualification/ferrite_counter_normals.py
"""

import platform
import statistics
from time import perf_counter

import _pyrite_ferrite as ferrite
import numpy as np
import scipy
from scipy.special import ndtri

from pyrite.montecarlo.transport import kinematics

STREAMS = [(7, 1_000_000, 4, 0), (2**64 - 1, 200_000, 8, 2**40), (20261126, 500_000, 2, 123)]
SIZES = [(1_000, 2), (100_000, 2), (1_000_000, 2)]
PAIRS = 9


def ordered_ulps(a, b):
    keys = [
        np.where(x.view(np.int64) < 0, np.int64(-(2**63)) - x.view(np.int64), x.view(np.int64))
        for x in (a, b)
    ]
    return np.abs(keys[0] - keys[1])


def numba_scipy(n_electrons, n_draws):
    return ndtri(kinematics.counter_uniforms(5, n_electrons, n_draws))


def native(n_electrons, n_draws):
    return ferrite.counter_normals(5, n_electrons, n_draws, 0)


def main():
    print(
        f"{platform.machine()} {platform.python_version()} NumPy {np.__version__} SciPy {scipy.__version__}"
    )
    for root, n_electrons, n_draws, start in STREAMS:
        expected = ndtri(kinematics.counter_uniforms(root, n_electrons, n_draws, start=start))
        got = ferrite.counter_normals(root, n_electrons, n_draws, start)
        gaps = ordered_ulps(got, expected)
        differ = got != expected
        lean = float(np.mean(np.sign(got[differ] - expected[differ]))) if differ.any() else 0.0
        print(
            f"root={root} draws={got.size}: max {gaps.max()} ULP, {differ.mean():.1%} differ, lean {lean:+.4f}"
        )
    for n_electrons, n_draws in SIZES:
        numba_scipy(n_electrons, n_draws), native(n_electrons, n_draws)
        times = {numba_scipy: [], native: []}
        for _ in range(PAIRS):
            for arm in times:
                t0 = perf_counter()
                arm(n_electrons, n_draws)
                times[arm].append(perf_counter() - t0)
        reference, candidate = (statistics.median(times[arm]) * 1e3 for arm in times)
        print(
            f"Ne={n_electrons} x {n_draws}: Numba+SciPy {reference:.3f} ms, "
            f"Ferrite {candidate:.3f} ms, speedup {reference / candidate:.2f}x"
        )


if __name__ == "__main__":
    main()
