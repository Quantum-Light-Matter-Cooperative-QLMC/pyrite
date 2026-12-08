"""Time warmed CPU TR history sums on the matched #1881 workload.

Run each arm in a fresh process with OPENBLAS_NUM_THREADS, OMP_NUM_THREADS
and MKL_NUM_THREADS set to 1:

    pixi run --locked python -m checks.transition_radiation_cpu_benchmark numpy

Replace numpy with fused for the compiled route. Set NUMBA_NUM_THREADS=1
for the single-thread run. Process peak RSS includes imports and warm-up.
"""

import argparse
import json
import resource
from dataclasses import replace
from statistics import median
from time import perf_counter

import numba
import numpy as np

from pyrite.montecarlo.spectrum import transition_radiation_crossings as tr
from pyrite.montecarlo.spectrum.transition_radiation import composition_dielectric
from tests.montecarlo.spectrum.test_transition_radiation_crossings import _BILAYER, _run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("numpy", "fused"))
    parser.add_argument("--coherence", choices=("history", "crossing", "bunch"), default="history")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.route == "fused" and numba.config.DISABLE_JIT:
        parser.error("the fused route requires Numba JIT")
    tr._USE_JIT_TRANSITION = args.route == "fused"
    base = tr.boundary_crossings(_run(_BILAYER), _BILAYER)
    rng = np.random.default_rng(9)
    energy = np.geomspace(200.0, 4000.0, 16)[:, None]
    theta = np.linspace(0.02, 0.6, 12)
    directions = np.stack([0.6 * np.sin(theta), 0.8 * np.sin(theta), np.cos(theta)], axis=-1)[None]
    eps = [composition_dielectric(comp, energy) for _, _, comp in _BILAYER]
    print(json.dumps({**vars(args), "numba_threads": numba.get_num_threads()}), flush=True)

    for per_history in (1, 8, 32):
        count = 4096
        indices = rng.integers(0, len(base), count * per_history)
        crossings = tr._take(base, indices)
        electron_id = np.repeat(np.arange(count, dtype=crossings.electron_id.dtype), per_history)
        crossings = replace(crossings, electron_id=electron_id)
        tr.history_field_sums(crossings, energy, directions, eps, coherence=args.coherence)
        times = []
        for _ in range(args.repeats):
            start = perf_counter()
            tr.history_field_sums(crossings, energy, directions, eps, coherence=args.coherence)
            times.append(perf_counter() - start)
        print(
            json.dumps(
                dict(
                    crossings_per_history=per_history,
                    seconds=times,
                    median_seconds=median(times),
                    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
