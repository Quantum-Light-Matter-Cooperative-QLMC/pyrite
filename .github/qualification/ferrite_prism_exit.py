"""Pair warmed Numba and installed Ferrite float64 prism exits.

Current spectrum callers share a direction across midpoints. Numba accepts
their stride-zero direction view and also handles varying directions, as used
by the pair-production caller. Both CPU loops are serial and allocate just
the two outputs once per call. Numba specializes and caches the loop by input
dtype and layout. The release Rust loop is ahead-of-time compiled.

The archived binding copied each C-order input into an owned flat buffer,
detached from Python and copied each buffer again into triples. This port
borrows aligned C-order triples while holding the GIL and transfers its two
output vectors to NumPy. Packing the shared direction still copies 24 bytes
per ray at the qualification boundary. Time packing inside the Ferrite arm
and also measure the prepacked binding to show the cost of that restriction.
"""

import json
import platform
import resource
import sys
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from statistics import median
from timeit import Timer

import numba
import numpy as np

from pyrite.montecarlo.geometry import _first_prism_exit_numba, first_prism_exit

SEED = 1748
REPEATS = 9
Z_MIN, Z_MAX, WIDTH, HEIGHT = -2.0, 2.0, 4.0, 6.0


def compare(native, rows, shared_direction, calls_per_sample):
    rng = np.random.default_rng(SEED)
    r = rng.uniform([-3.0, -4.0, -3.0], [3.0, 4.0, 3.0], size=(rows, 3))
    d = rng.normal(size=3 if shared_direction else (rows, 3))
    d /= np.linalg.norm(d, axis=-1, keepdims=True)

    d_view = np.broadcast_to(d, r.shape) if shared_direction else d
    d_packed = np.ascontiguousarray(d_view)
    args = (Z_MIN, Z_MAX, True, WIDTH, HEIGHT)

    def current():
        return first_prism_exit(
            r, d, z_min_ang=Z_MIN, z_max_ang=Z_MAX, width_ang=WIDTH, height_ang=HEIGHT
        )

    def numba_vector():
        return _first_prism_exit_numba(r, d_view, *args)

    def ferrite_prepacked():
        return native(r, d_packed, *args)

    def ferrite_with_conversion():
        directions = np.broadcast_to(d, r.shape) if shared_direction else d
        return native(r, np.ascontiguousarray(directions), *args)

    arms = {
        "current": current,
        "numba_vector": numba_vector,
        "ferrite_prepacked": ferrite_prepacked,
        "ferrite_with_conversion": ferrite_with_conversion,
    }
    # Each arm runs once for parity and once more before any timed sample.
    expected_distance, expected_face = current()
    for arm in arms.values():
        distance, face = arm()
        np.testing.assert_array_equal(distance.view(np.uint64), expected_distance.view(np.uint64))
        np.testing.assert_array_equal(face, expected_face)
        arm()

    timings = {name: [] for name in arms}
    timers = [(name, Timer(arm)) for name, arm in arms.items()]
    for repeat in range(REPEATS):
        order = timers if repeat % 2 == 0 else reversed(timers)
        for name, timer in order:
            timings[name].append(timer.timeit(calls_per_sample) * 1e6 / calls_per_sample)

    return {
        "rows": rows,
        "directions": "shared" if shared_direction else "varying",
        "calls_per_sample": calls_per_sample,
        "packing_bytes_per_call": 0 if np.shares_memory(d_packed, d) else d_packed.nbytes,
        "output_bytes_per_call": expected_distance.nbytes + expected_face.nbytes,
        "max_absolute_error_ang": 0.0,  # Byte equality verified above.
        "microseconds_per_call": {
            name: {"median": median(samples), "min": min(samples), "max": max(samples)}
            for name, samples in timings.items()
        },
    }


def main():
    native = import_module("_pyrite_ferrite").first_prism_exit
    extension = import_module(native.__module__)
    assert isinstance(extension.__spec__.loader, ExtensionFileLoader)
    cases = [
        compare(native, rows, shared, calls)
        for rows, calls in ((1, 30000), (32768, 40))
        for shared in (False, True)
    ]
    assert _first_prism_exit_numba.nopython_signatures
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "numba": numba.__version__,
                "extension": extension.__file__,
                "seed": SEED,
                "repeats": REPEATS,
                "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
