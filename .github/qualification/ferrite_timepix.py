"""Compare warm 3x3 charge splits and complete uncached Timepix matrices.

Run with a release wheel and PYRITE_MC_BACKEND=cpu:
  pixi run --locked python .github/qualification/ferrite_timepix.py
"""

import platform
import resource
from time import perf_counter

import _pyrite_ferrite as ferrite
import numpy as np
import scipy

from pyrite.detectors import timepix_response as timepix

SEED = 1952
HITS = 60_000
PAIRS = 15
ENERGIES = np.array([1500.0, 3000.0, 6000.0, 12000.0])
EDGES = np.arange(0.0, 20001.0, 50.0)
SPLITS = (timepix._split_fractions, ferrite.timepix_split_fractions)
BUILDERS = (timepix.build_response, timepix._ferrite_build_response)


def response(build):
    return build(ENERGIES, EDGES, n_mc=HITS, seed=SEED)


def paired(label, run, arms):
    times = np.empty((2, PAIRS))
    for i in range(PAIRS):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            start = perf_counter()
            run(arms[j])
            times[j, i] = (perf_counter() - start) * 1e3
    baseline, native = np.median(times, axis=1)
    ratios = np.percentile(times[0] / times[1], [25, 50, 75])
    print(
        f"{label}: SciPy {baseline:.3f} ms, Ferrite {native:.3f} ms, paired speedup quartiles {ratios.round(3)}"
    )


def main():
    print(
        f"{platform.machine()} Python {platform.python_version()} NumPy {np.__version__} SciPy {scipy.__version__}"
    )
    print(
        f"{PAIRS} warm alternating pairs, seed={SEED}, hits per energy={HITS}, energies (eV)={ENERGIES}"
    )
    pitch = timepix.PIXEL_PITCH_UM
    sigma = timepix.sigma_diffusion_um()
    x, y = np.random.default_rng(SEED).uniform(-0.5, 0.5, (2, HITS)) * pitch

    def fractions(split):
        return split(x, y, sigma, pitch, 1)

    reference, candidate = map(fractions, SPLITS)
    print(f"max absolute fraction error {np.max(np.abs(reference - candidate)):.3g}")
    np.testing.assert_allclose(candidate, reference, rtol=0, atol=8 * np.finfo(float).eps)
    del reference, candidate
    paired("charge split", fractions, SPLITS)

    reference, candidate = map(response, BUILDERS)
    for key, values in reference.items():
        if key in ("mean_rec", "fwhm_rec"):
            np.testing.assert_allclose(candidate[key], values, rtol=1e-13)
        else:
            np.testing.assert_array_equal(candidate[key], values)
    print(
        "exact response fields",
        [k for k, v in reference.items() if np.array_equal(candidate[k], v, equal_nan=True)],
    )
    paired("build_response", response, BUILDERS)
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} (KiB Linux, bytes macOS)")


if __name__ == "__main__":
    main()
