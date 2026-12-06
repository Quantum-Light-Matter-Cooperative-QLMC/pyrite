"""Pair NumPy and installed Ferrite through host photon navigation."""

import json
import os
import platform
import resource
import sys
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from statistics import median
from time import perf_counter

import numpy as np

from pyrite.montecarlo.transport import photon_navigation as nav

SEED = 1770
REPEATS = 9
SWITCH = "PYRITE_FERRITE_PHOTON_NAVIGATION"
THREAD_VARS = (
    "NUMBA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def fixture(rows, strided):
    rng = np.random.default_rng(SEED)
    origins = rng.uniform(-1e6, 1e6, (rows, 3))
    origins[:, 2] *= 0.1
    directions = rng.normal(size=(rows, 3))
    directions[:, 2] = np.abs(directions[:, 2])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    energies = rng.uniform(20e3, 60e3, rows)
    draws = rng.random((rows, 2))
    # Include collisions in a layer and both boxes even in the short batch.
    origins[:3] = [[0, 0, 1e5], [0, 0, 2.5e6], [0, 0, 3.5e6]]
    directions[:3] = [0, 0, 1]
    draws[:3, 0] = 0.0
    layers = [
        (0, 2.5e5, (("Si", 0.05),)),
        (2.5e5, 5e5, ()),
        (5e5, 1e6, (("C", 0.08), ("Si", 0.04))),
    ]
    c = np.sqrt(0.5)
    axes = ((c, c, 0), (-c, c, 0), (0, 0, 1))
    boxes = (
        nav.PhotonBox((0, 0, 2.5e6), axes, (9e5, 5e5, 3e5), (("Al", 0.06),)),
        nav.PhotonBox((0, 0, 3.5e6), axes, (9e5, 5e5, 3e5), (("Cu", 0.08),)),
    )
    if strided:
        ray_storage = np.empty((2, rows, 6))
        ray_storage[0, :, :3], ray_storage[1, :, :3] = origins, directions
        origins, directions = ray_storage[:, :, :3]
    return (origins, directions, energies, draws, layers, boxes), dict(
        width_ang=2e6, height_ang=2e6
    )


def compare(expected, actual):
    np.testing.assert_array_equal(actual, expected)
    return int(np.count_nonzero(actual.view(np.uint64) != expected.view(np.uint64)))


def measure(call, calls):
    start = perf_counter()
    for _ in range(calls):
        call()
    return (perf_counter() - start) * 1e6 / calls


def summarize(samples):
    return dict(median=median(samples), min=min(samples), max=max(samples), samples=samples)


def pair(call, calls):
    # The same validated public entry point is measured in both arms. The
    # switch is set outside each sample, while its dispatch and packing stay in.
    timings = {arm: [] for arm in ("numpy", "ferrite")}
    initial_us = {}
    for arm in timings:
        os.environ[SWITCH] = str(int(arm == "ferrite"))
        initial_us[arm] = measure(call, 1)
        call()
    for i in range(REPEATS):
        for arm in timings if i % 2 == 0 else reversed(timings):
            os.environ[SWITCH] = str(int(arm == "ferrite"))
            timings[arm].append(measure(call, calls))
    return {
        "first_call_us": initial_us,
        "us_per_call": {arm: summarize(samples) for arm, samples in timings.items()},
        "paired_numpy_over_ferrite": summarize(
            [a / b for a, b in zip(timings["numpy"], timings["ferrite"], strict=True)]
        ),
    }


def run_case(rows, strided, calls):
    start = perf_counter()
    args, footprint = fixture(rows, strided)
    fixture_us = (perf_counter() - start) * 1e6
    origins, directions, _, _, layers, boxes = args

    def geometry():
        return (
            *nav.ray_layer_intervals(origins, directions, layers, **footprint),
            *nav.ray_box_intervals(origins, directions, boxes),
        )

    def scene():
        return nav.scene_first_interactions(*args, **footprint)

    def results():
        flight = scene()
        hit = np.isfinite(flight["distance_ang"])
        step = np.where(hit, flight["distance_ang"], 0.0)
        return {
            **flight,
            "hit": hit.astype(np.int64),
            "position": origins + step[:, None] * directions,
            **dict(
                zip(("layer_start", "layer_end", "box_start", "box_end"), geometry(), strict=True)
            ),
        }

    os.environ[SWITCH] = "0"
    expected = results()  # Warms the shared EPDL cache before either timed arm.
    os.environ[SWITCH] = "1"
    actual = results()
    mismatches = {key: compare(expected[key], actual[key]) for key in expected}
    return {
        "rays": rows,
        "hits": int(expected["hit"].sum()),
        "layout": "strided" if strided else "C",
        "ray_packing_bytes_per_layer_clip": origins.nbytes + directions.nbytes if strided else 0,
        "fixture_setup_us": fixture_us,
        "calls_per_sample": calls,
        "bit_mismatches": mismatches,
        "geometry": pair(geometry, calls),
        "scene": pair(scene, calls),
    }


def main():
    module = import_module("_pyrite_ferrite")
    compiled = import_module(module.photon_clip_axes.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    start = perf_counter()
    nav._coefficients((("Si", 0.05),), np.array([30e3]))
    table_setup_us = (perf_counter() - start) * 1e6
    cases = [run_case(32, False, 70), run_case(16384, False, 7), run_case(16384, True, 7)]
    print(
        json.dumps(
            dict(
                platform=platform.platform(),
                python=platform.python_version(),
                numpy=np.__version__,
                blas=np.show_config(mode="dicts")["Build Dependencies"]["blas"],
                extension=compiled.__file__,
                abi=module.abi_version(),
                seed=SEED,
                thread_budget={name: os.environ.get(name) for name in THREAD_VARS},
                affinity=sorted(os.sched_getaffinity(0))
                if hasattr(os, "sched_getaffinity")
                else None,
                shared_table_setup_us=table_setup_us,
                repeats=REPEATS,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
                cases=cases,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
