"""Compare complete warm photon queues and planar MCWF runs with the CPU RNG pilot."""

import hashlib
import os
import platform
import resource
import statistics
from dataclasses import fields
from time import perf_counter

import numpy as np

from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    MCWFSolver,
    electronic_kernel,
    tds_kernel,
)
from pyrite.montecarlo.transport.photon_histories import track_photon_histories


def photons(n, layered):
    layers = (
        [(0, 2e6, (("Cu", 0.0849),)), (2e6, 1e7, (("Si", 0.05),))]
        if layered
        else [(0, 1e4, (("Cu", 0.0849),))]
    )
    args = (
        np.tile([0.0, 0.0, -1.0], (n, 1)),
        np.tile([0.0, 0.0, 1.0], (n, 1)),
        np.full(n, 6e4 if layered else 3e4),
        np.ones(n),
        np.arange(n),
        np.zeros(n, dtype=int),
        layers,
    )
    return lambda: track_photon_histories(
        *args, seed=341, photon_cutoff_eV=1e3, electron_cutoff_eV=1e3, backend="cpu"
    )


def channel(n):
    profile = planar_profile("silicon", (1, 1, 0), 293.15)
    grid = dict(n_cells=4, max_order=8)
    kernel = tds_kernel(profile, 17e6, **grid) + electronic_kernel(profile, 17e6, **grid)
    solver = MCWFSolver(DensityMatrixSolver(profile, 17e6, kernel, margin_eV=5.0))
    return lambda: solver.run(n, 10000.0, 50.0, seed=7, divergence_rad=1e-3, record_every=40)


def digest(result):
    h = hashlib.sha256()
    for field in fields(result):
        value = getattr(result, field.name)
        for name, array in value.items() if isinstance(value, dict) else [(field.name, value)]:
            a = np.asarray(array)
            assert not a.dtype.hasobject
            h.update(str((name, a.dtype, a.shape)).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def measure(label, call):
    samples = {"numpy": [], "default": []}
    expected = None
    # One discarded warm-up per arm, then nine pairs with alternating order.
    for i in range(10):
        for arm in samples if i % 2 == 0 else reversed(samples):
            if arm == "numpy":
                os.environ["PYRITE_FERRITE_RNG"] = "0"
            else:
                os.environ.pop("PYRITE_FERRITE_RNG", None)
            start = perf_counter()
            result = call()
            ms = (perf_counter() - start) * 1e3
            actual = digest(result)
            if expected is None:
                expected = actual
            if expected != actual:
                raise AssertionError((label, arm, expected, actual))
            if i:
                samples[arm].append(ms)
    print(label, expected, flush=True)
    for arm, t in samples.items():
        print(
            arm,
            "median, min, max (ms)",
            statistics.median(t),
            min(t),
            max(t),
        )
    print(
        "paired speedup",
        statistics.median(a / b for a, b in zip(*samples.values(), strict=True)),
        flush=True,
    )


if __name__ == "__main__":
    from pyrite._native_cpu import load_philox_cpu

    os.environ.pop("PYRITE_FERRITE_RNG", None)
    if load_philox_cpu() is None:
        raise RuntimeError("Requires the CPU backend and a Ferrite build with Philox")
    print(platform.platform(), platform.python_version(), np.__version__)
    measure("thin", photons(4096, False))
    measure("layered", photons(1024, True))
    measure("planar", channel(1000))
    print("ru_maxrss", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
