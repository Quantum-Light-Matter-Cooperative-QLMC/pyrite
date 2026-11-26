"""Rust-core P0 spike: boundary overhead, throughput and first-call latency.

ADR-0024 moves every kernel behind ``pyrite._native``. This measures, on one
machine, what that costs and gains for the Urban straggling sampler and the
spliced stopping power, against today's Numba kernels:

* per-call overhead of the coarse batched call, from ``noop`` and a fit of
  call time against batch size;
* steady-state throughput per flight and per energy at large batches;
* first-call latency from a fresh process, with Numba's cache empty (cold) and
  filled (warm).

Both backends must agree bit for bit on every measured batch, or the check
exits 1. Timing evidence only: no physics-validation claim.

    pixi run python checks/rust_core_boundary_spike.py [--json PATH] [--quick]
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
from numba import njit

from pyrite import _native
from pyrite.montecarlo.transport import stopping, straggling
from pyrite.montecarlo.transport.kinematics import stream_keys

COMPOSITION = [("Si", 0.02656), ("O", 0.05312)]  # quartz, n_i in Angstrom^-3
BATCHES = (1, 4, 16, 64, 256, 1_024, 4_096, 16_384, 65_536)


@njit(cache=True)
def _numba_batch(Z, J, k, coeff, e_cross, delta, energies, steps, keys, counters, scale):
    losses = np.empty(energies.size)
    advanced = np.empty(energies.size, dtype=np.uint64)
    for i in range(energies.size):
        losses[i], advanced[i] = straggling._urban_sample_compound_keV(
            Z, J, k, coeff, e_cross, delta, energies[i], steps[i], keys[i], counters[i], scale
        )
    return losses, advanced


def _flights(n: int, seed: int = 11):
    rng = np.random.default_rng(seed)
    energies = np.exp(rng.uniform(np.log(1.0), np.log(300.0), n))
    steps = np.exp(rng.uniform(np.log(1.0), np.log(2_000.0), n))
    keys = stream_keys(seed, n)
    counters = np.zeros(n, dtype=np.uint64)
    return energies, steps, keys, counters


def _per_call_seconds(fn, budget_s: float, repeats: int = 5) -> float:
    """Median seconds per call, auto-ranging the loop to about ``budget_s``."""
    fn()
    loops = 1
    while True:
        start = time.perf_counter()
        for _ in range(loops):
            fn()
        elapsed = time.perf_counter() - start
        if elapsed >= budget_s / repeats or loops >= 1 << 22:
            break
        loops *= 4
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(loops):
            fn()
        samples.append((time.perf_counter() - start) / loops)
    return statistics.median(samples)


def _fit(sizes, seconds):
    """Least-squares ``t = a + b n``: per-call overhead ``a``, per-item cost ``b``."""
    slope, intercept = np.polyfit(np.asarray(sizes, float), np.asarray(seconds, float), 1)
    return float(intercept), float(slope)


def measure_batches(table, budget_s: float) -> dict:
    Z, J, k, coeff, e_cross = table
    rows = []
    for n in BATCHES:
        energies, steps, keys, counters = _flights(n)
        args = (Z, J, k, coeff, e_cross, 0.0, energies, steps, keys, counters, 1.0)
        rust = _native.urban_sample_compound_batch(*args)
        numba = _numba_batch(*args)
        if not (
            np.array_equal(rust[0].view(np.uint64), numba[0].view(np.uint64))
            and np.array_equal(rust[1], numba[1])
        ):
            raise SystemExit(f"straggling batch of {n} differs between Rust and Numba")
        rows.append(
            {
                "n": n,
                "rust_s": _per_call_seconds(
                    lambda a=args: _native.urban_sample_compound_batch(*a), budget_s
                ),
                "numba_s": _per_call_seconds(lambda a=args: _numba_batch(*a), budget_s),
            }
        )
    small = [r for r in rows if r["n"] <= 1_024]
    return {
        "rows": rows,
        "rust_fit": _fit([r["n"] for r in small], [r["rust_s"] for r in small]),
        "numba_fit": _fit([r["n"] for r in small], [r["numba_s"] for r in small]),
    }


def measure_stopping(table, budget_s: float) -> dict:
    _, J, k, coeff, e_cross = table
    energies = np.geomspace(0.1, 300.0, 100_000)
    rust = _native.stopping_spliced_compound(J, k, coeff, e_cross, 0.0, energies)
    numba = stopping._dEds_spliced_compound(J, k, coeff, e_cross, 0.0, energies)
    if not np.array_equal(rust.view(np.uint64), numba.view(np.uint64)):
        raise SystemExit("spliced stopping differs between Rust and Numba")
    return {
        "n": energies.size,
        "rust_s": _per_call_seconds(
            lambda: _native.stopping_spliced_compound(J, k, coeff, e_cross, 0.0, energies), budget_s
        ),
        "numba_s": _per_call_seconds(
            lambda: stopping._dEds_spliced_compound(J, k, coeff, e_cross, 0.0, energies), budget_s
        ),
    }


_FIRST_CALL = r"""
import json, sys, time
table = [list(map(float, column)) for column in json.loads(sys.argv[1])]
backend = sys.argv[2]
t0 = time.perf_counter()
import numpy as np
if backend == "rust":
    from pyrite import _native
else:
    from pyrite.montecarlo.transport import stopping, straggling
t1 = time.perf_counter()
Z, J, k, coeff, e_cross = (np.asarray(c) for c in table)
E = np.array([30.0])
s = np.array([100.0])
keys = np.array([12345], dtype=np.uint64)
counters = np.zeros(1, dtype=np.uint64)
def call():
    if backend == "rust":
        _native.urban_sample_compound_batch(Z, J, k, coeff, e_cross, 0.0, E, s, keys, counters)
        _native.stopping_spliced_compound(J, k, coeff, e_cross, 0.0, E)
    else:
        straggling._urban_sample_compound_keV(Z, J, k, coeff, e_cross, 0.0, 30.0, 100.0, keys[0], counters[0], 1.0)
        stopping._dEds_spliced_compound(J, k, coeff, e_cross, 0.0, E)
t2 = time.perf_counter()
call()
t3 = time.perf_counter()
call()
t4 = time.perf_counter()
print(json.dumps({"import_s": t1 - t0, "first_call_s": t3 - t2, "second_call_s": t4 - t3}))
"""


def measure_first_call(table, samples: int) -> dict:
    payload = json.dumps([column.tolist() for column in table])
    out: dict[str, list] = {"rust": [], "numba_cold": [], "numba_warm": []}
    for _ in range(samples):
        with tempfile.TemporaryDirectory() as cache:
            env = {**os.environ, "NUMBA_CACHE_DIR": cache}
            for label, backend in (
                ("numba_cold", "numba"),
                ("numba_warm", "numba"),
                ("rust", "rust"),
            ):
                done = subprocess.run(
                    [sys.executable, "-c", _FIRST_CALL, payload, backend],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                out[label].append(json.loads(done.stdout))
    return {
        label: {key: statistics.median(s[key] for s in runs) for key in runs[0]}
        for label, runs in out.items()
    }


def _environment() -> dict:
    import numba

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "native": _native.build_info(),
    }


def _report(result: dict) -> None:
    print(f"environment: {json.dumps(result['environment'])}")
    print(f"noop call: {result['noop_s'] * 1e9:.0f} ns")
    print(f"{'flights':>8} {'rust us':>10} {'numba us':>10} {'numba/rust':>10}")
    for row in result["straggling"]["rows"]:
        ratio = row["numba_s"] / row["rust_s"]
        print(
            f"{row['n']:>8} {row['rust_s'] * 1e6:>10.2f} {row['numba_s'] * 1e6:>10.2f} {ratio:>10.2f}"
        )
    for name in ("rust_fit", "numba_fit"):
        overhead, per_item = result["straggling"][name]
        print(f"{name}: overhead {overhead * 1e6:.2f} us/call, {per_item * 1e9:.1f} ns/flight")
    stop = result["stopping"]
    print(
        f"spliced stopping, {stop['n']} energies: rust {stop['rust_s'] * 1e3:.3f} ms, "
        f"numba {stop['numba_s'] * 1e3:.3f} ms"
    )
    for label, timing in result["first_call"].items():
        print(f"{label}: " + ", ".join(f"{key} {value:.3f} s" for key, value in timing.items()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="also write the result to this path")
    parser.add_argument("--quick", action="store_true", help="short budgets for a smoke run")
    args = parser.parse_args(argv)
    budget = 0.05 if args.quick else 0.5
    table = straggling.urban_element_table(COMPOSITION)
    result = {
        "environment": _environment(),
        "noop_s": _per_call_seconds(_native.noop, budget),
        "straggling": measure_batches(table, budget),
        "stopping": measure_stopping(table, budget),
        "first_call": measure_first_call(table, samples=1 if args.quick else 3),
    }
    _report(result)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
