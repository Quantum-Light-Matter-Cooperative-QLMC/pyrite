"""ULP gap and paired timing of counter normals: Numba uniforms + SciPy vs Ferrite.

Run with the release extension installed and PYRITE_MC_BACKEND=cpu:
  pixi run --locked python .github/qualification/ferrite_counter_normals.py
"""

import platform
import resource
import statistics
from contextlib import contextmanager, nullcontext
from functools import partial
from time import perf_counter
from unittest.mock import patch

import _pyrite_ferrite as ferrite
import numpy as np
import scipy
from scipy.special import ndtri

from pyrite.montecarlo.transport import _simulate_trajectories, beam_entry, kinematics

STREAMS = [(7, 1_000_000, 4, 0), (2**64 - 1, 200_000, 8, 2**40), (20261126, 500_000, 2, 123)]
SIZES = [(1_000, 2), (100_000, 1), (100_000, 2), (100_000, 4), (1_000_000, 2)]
PAIRS = 15
BEAM = dict(E0_keV=30.0, seed=11, beam_fwhm_mm=0.1, bunch_length_fs=10.0, energy_spread_frac=0.01)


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


def check_streams():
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


def main():
    check_streams()
    print(f"{PAIRS} warm pairs, alternating order, seed={BEAM['seed']} for callers")
    for n_electrons, n_draws in SIZES:
        numba_scipy(n_electrons, n_draws)
        native(n_electrons, n_draws)
        paired(
            f"Ne={n_electrons} x {n_draws}",
            [(nullcontext, partial(fn, n_electrons, n_draws)) for fn in (numba_scipy, native)],
        )
    callers()
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} (KiB Linux, bytes macOS)")


def native_normals(root, n_electrons, n_draws, *, start=0):
    return ferrite.counter_normals(root, n_electrons, n_draws, start)


def entry():
    return beam_entry.sample_primary_entry(Ne=100_000, **BEAM)


def transport():
    return _simulate_trajectories(
        Ne=1024,
        **BEAM,
        element="Si",
        n_atoms_per_ang3=0.04996,
        thickness_ang=5000.0,
        transport_core="per-electron",
        radiative_model="uncoupled",
    )


def compare_outputs(reference, candidate):
    if isinstance(reference, dict):
        assert reference.keys() == candidate.keys()
        print(f"transport rows={len(reference['L_ang'])}")
        candidate = [candidate[k] for k in reference]
        reference = reference.values()
    exact = True
    for a, b in zip(reference, candidate, strict=True):
        if isinstance(a, np.ndarray) and a.dtype.kind == "f":
            exact &= np.array_equal(a, b)
            np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-8)
        else:
            np.testing.assert_equal(b, a)
    print(f"caller outputs identical={exact}")


def paired(label, arms):
    times = [[], []]
    for i in range(PAIRS):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            context, run = arms[j]
            with context():
                t0 = perf_counter()
                run()
                times[j].append((perf_counter() - t0) * 1e3)
    reference, candidate = map(statistics.median, times)
    print(
        f"{label}: Numba+SciPy {reference:.3f} ms, Ferrite {candidate:.3f} ms, "
        f"speedup {reference / candidate:.2f}x, paired speedup quartiles "
        f"{np.percentile(np.divide(*times), [25, 50, 75]).round(3)}"
    )


@contextmanager
def use_native():
    # beam_entry imports the function directly; bunch and Twiss use kinematics.
    with (
        patch.object(kinematics, "counter_normals", native_normals),
        patch.object(beam_entry, "counter_normals", native_normals),
    ):
        yield


def callers():
    for run in (entry, transport):
        reference = run()
        with (
            use_native(),
            patch.object(ferrite, "counter_normals", wraps=ferrite.counter_normals) as draws,
        ):
            candidate = run()
            assert draws.call_count == 3, "expected Gaussian spot, energy and bunch draws"
        compare_outputs(reference, candidate)
        del reference, candidate
        paired(run.__name__, [(nullcontext, run), (use_native, run)])


if __name__ == "__main__":
    main()
