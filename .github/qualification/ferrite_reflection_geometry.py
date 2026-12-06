"""Paired CPU timings for the private reflection geometry qualification."""

import json
import os
import platform
import resource
from functools import partial
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from statistics import median
from timeit import Timer

import numpy as np

from pyrite._native_cpu import load_native_cpu
from pyrite.materials import crystal

REPEATS = 9
THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
)
TOL = 16 * np.finfo(np.float64).eps


def reference_bases(lattice):
    # A cache miss in the current selector builds the direct vectors twice.
    crystal._RECIP_BASIS_CACHE.pop(tuple(sorted(lattice.items())), None)
    return np.asarray(crystal._direct_lattice_vectors(lattice)), crystal._reciprocal_basis(lattice)


def candidate_bases(native, lattice):
    lengths = tuple(lattice.get(key, 0.0) for key in ("a", "b", "c"))
    angles = tuple(lattice.get(key, 0.0) for key in ("alpha", "beta", "gamma"))
    return native.materials_lattice_bases(lattice["system"], lengths, angles)


def candidate_geometry(native, hkl, basis):
    return native.materials_reflection_geometry(np.asarray(hkl, dtype=np.float64, order="C"), basis)


def with_setup(build_bases, project, hkl):
    _, basis = build_bases()
    return project(hkl, basis)


def measure(reference, candidate, calls):
    timers = [Timer(reference), Timer(candidate)]
    samples = [[], []]
    for call in (reference, candidate):
        for _ in range(3):
            call()
    for repeat in range(REPEATS):
        for arm in (0, 1) if repeat % 2 == 0 else (1, 0):
            samples[arm].append(1e6 * timers[arm].timeit(number=calls) / calls)
    summary = {
        name: [median(times), min(times), max(times)]
        for name, times in zip(("numpy_us", "ferrite_us"), samples, strict=True)
    }
    return summary | {
        "paired_speedup": median(ref / nat for ref, nat in zip(*samples, strict=True))
    }


def equality(reference, candidate):
    return {
        "equal_bits": int(np.count_nonzero(reference.view(np.uint64) == candidate.view(np.uint64))),
        "elements": reference.size,
        "max_abs": float(np.max(np.abs(reference - candidate))),
    }


def bench(native, lattice, g_max, calls):
    ref_setup = partial(reference_bases, lattice)
    nat_setup = partial(candidate_bases, native, lattice)
    ref_geometry = crystal._reflection_geometry
    nat_geometry = partial(candidate_geometry, native)
    direct, basis = ref_setup()
    native_direct, native_basis = nat_setup()
    bounds = np.floor(g_max * np.linalg.norm(direct, axis=1) / (2 * np.pi)).astype(int)
    grid = np.meshgrid(*(np.arange(-bound, bound + 1) for bound in bounds), indexing="ij")
    hkl = np.column_stack([axis.ravel() for axis in grid]).astype(float)
    ref_vec, ref_mag = ref_geometry(hkl, basis)
    nat_vec, nat_mag = nat_geometry(hkl, native_basis)
    assert np.all(np.abs(ref_vec - nat_vec) <= TOL * (np.abs(hkl) @ np.abs(basis)))
    np.testing.assert_allclose(ref_mag, nat_mag, rtol=TOL, atol=0)
    np.testing.assert_array_equal(
        (ref_mag > 1e-9) & (ref_mag <= g_max), (nat_mag > 1e-9) & (nat_mag <= g_max)
    )

    # The same values in a padded int buffer exercise conversion/copy in both arms.
    padded = np.empty((len(hkl), 6), dtype=np.int32)
    padded[:, ::2] = hkl
    strided = padded[:, ::2]
    print(
        json.dumps(
            {
                "cell": lattice,
                "cutoff": g_max,
                "batch_size": len(hkl),
                "calls_per_repeat": calls,
                "direct": equality(direct, native_direct),
                "reciprocal": equality(basis, native_basis),
                "vectors": equality(ref_vec, nat_vec),
                "magnitudes": equality(ref_mag, nat_mag),
                "one_off_basis": measure(ref_setup, nat_setup, calls),
                "prepared_batch": measure(
                    partial(ref_geometry, hkl, basis),
                    partial(nat_geometry, hkl, native_basis),
                    calls,
                ),
                "one_off_basis_and_batch": measure(
                    partial(with_setup, ref_setup, ref_geometry, hkl),
                    partial(with_setup, nat_setup, nat_geometry, hkl),
                    calls,
                ),
                "strided_int_one_off_basis_and_batch": measure(
                    partial(with_setup, ref_setup, ref_geometry, strided),
                    partial(with_setup, nat_setup, nat_geometry, strided),
                    calls,
                ),
            }
        ),
        flush=True,
    )


def main():
    native = load_native_cpu(force=True)
    compiled = import_module(native.abi_version.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "extension": compiled.__file__,
                "abi": native.abi_version(),
                "thread_env": {name: os.environ.get(name) for name in THREAD_VARS},
                "repeats": REPEATS,
            }
        ),
        flush=True,
    )
    bench(native, dict(system="cubic", a=5.431), 3.4, 800)
    bench(native, dict(system="hexagonal", a=3.288, c=12.90), 12.2, 350)
    bench(
        native,
        dict(system="general", a=3.1, b=4.2, c=5.3, alpha=75.0, beta=109.0, gamma=112.0),
        29.1,
        40,
    )
    rss_unit = 1024**2 if platform.system() == "Darwin" else 1024
    print(
        json.dumps(
            {"process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / rss_unit}
        )
    )


if __name__ == "__main__":
    main()
