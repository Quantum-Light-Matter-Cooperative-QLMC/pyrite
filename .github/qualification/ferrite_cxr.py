"""Measure and compare the Cu 30 keV photon case for Ferrite CXR qualification."""

import argparse
import importlib.metadata
import json
import os
import platform
import resource
import runpy
import sys
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numba
import numpy as np
from threadpoolctl import threadpool_info

from pyrite._backend import BACKEND, REAL
from pyrite._native_cpu import load_native_cpu
from pyrite.validation.check_records import current_revision

ARRAYS = {"E_grid", "spec", "spec_characteristic", "brem", "E_grid_brem", "brem_wide"}
THREAD_LIMITS = (
    "NUMBA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "PYRITE_FFT_THREADS",
)


def qualification_environment(forced):
    if BACKEND.name != "cpu" or np.dtype(REAL) != np.float64:
        raise RuntimeError("Qualification requires the float64 CPU backend")
    if os.environ.get("PYRITE_FERRITE_CXR") != str(int(forced)):
        raise RuntimeError("PYRITE_FERRITE_CXR does not match the requested arm")
    if os.environ.get("PYRITE_FERRITE_RNG") != "0":
        raise RuntimeError("Set PYRITE_FERRITE_RNG=0 for a CXR-only comparison")
    thread_limits = {key: os.environ.get(key) for key in THREAD_LIMITS}
    if numba.get_num_threads() != 1 or set(thread_limits.values()) != {"1"}:
        raise RuntimeError("Qualification requires one thread per numerical pool")

    return thread_limits


def workload(**options):
    audit = runpy.run_path("checks/native_cpu_audit.py")
    return audit["photon_case_workload"](**options)


def measure(output, *, forced):
    thread_limits = qualification_environment(forced)
    run, parameters = workload()
    native = load_native_cpu(force=True)
    real_gather = native.line_gather
    gather_calls = gather_pairs = 0

    def count_gather(*args):
        nonlocal gather_calls, gather_pairs
        result = real_gather(*args)
        gather_calls += 1
        gather_pairs += result[-1].size
        return result

    samples = []
    with patch.object(native, "line_gather", count_gather):
        for repeat in range(4):
            gather_calls = gather_pairs = 0
            start = time.perf_counter()
            result = run()
            elapsed = time.perf_counter() - start
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            samples.append(
                {
                    "wall_s": elapsed,
                    "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
                    "gather_calls": gather_calls,
                    "gather_pairs": gather_pairs,
                    **result,
                }
            )
            print(f"sample {repeat}: {elapsed:.3f} s, {gather_calls} gathers", flush=True)

    report = {
        "revision": current_revision(),
        "forced": forced,
        "parameters": parameters,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "runner_image": os.environ.get("ImageVersion"),  # noqa: SIM112
            "python": sys.version,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "numba", "scipy", "pyrite-ferrite")
            },
            "native_abi": native.abi_version(),
            "backend": BACKEND.name,
            "precision": str(np.dtype(REAL)),
            "threads": thread_limits,
            "native_pools": threadpool_info(),
            "numba_cache": os.environ.get("NUMBA_CACHE_DIR"),
        },
        "samples": samples,
    }
    output.write_text(json.dumps(report, indent=2, default=str) + "\n")


def compare(root):
    baseline, ferrite = (
        json.loads((root / f"{arm}.json").read_text()) for arm in ("baseline", "ferrite")
    )
    for field in ("revision", "parameters"):
        if baseline[field] != ferrite[field]:
            raise RuntimeError(f"The paired runs disagree on {field}")
    cache_dirs = {report["environment"]["numba_cache"] for report in (baseline, ferrite)}
    if None in cache_dirs or len(cache_dirs) != 2:
        raise RuntimeError("Each arm needs its own cold Numba cache")

    expected = baseline["samples"][0]["arrays"]
    print(f"PyRITE revision {baseline['revision']}")
    print("| CXR path | Cold (s) | Warm median [min, max] (s) | Cold peak (MiB) | Peak (MiB) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, report, forced in (("NumPy", baseline, False), ("Ferrite", ferrite, True)):
        if report["forced"] != forced or len(report["samples"]) != 4:
            raise RuntimeError(f"Invalid {name} arm or sample count")
        cold, *warm = report["samples"]
        warm_times = [sample["wall_s"] for sample in warm]
        peak = max(sample["peak_rss_bytes"] for sample in report["samples"])
        print(
            f"| {name} | {cold['wall_s']:.3f} | {median(warm_times):.3f} "
            f"[{min(warm_times):.3f}, {max(warm_times):.3f}] | "
            f"{cold['peak_rss_bytes'] / 2**20:.1f} | {peak / 2**20:.1f} |"
        )
        for index, sample in enumerate(report["samples"]):
            calls, pairs = sample["gather_calls"], sample["gather_pairs"]
            dispatched = calls > 0 and pairs > 0 if forced else calls == pairs == 0
            if not dispatched:
                raise RuntimeError(f"Unexpected native dispatch in {name} sample {index}")
            arrays = sample["arrays"]
            if arrays.keys() != ARRAYS:
                raise RuntimeError(
                    f"Unexpected output arrays in {name} sample {index}: {arrays.keys()}"
                )
            mismatches = sorted(key for key in ARRAYS if arrays[key] != expected.get(key))
            if mismatches:
                raise RuntimeError(f"Bitwise mismatch in {name} sample {index}: {mismatches}")
    print(
        "All six output arrays matched bitwise in every sample. Native gathers ran in all four Ferrite samples."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("baseline", "ferrite", "compare"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.operation == "compare":
        compare(args.directory)
    else:
        args.directory.mkdir(parents=True, exist_ok=True)
        measure(args.directory / f"{args.operation}.json", forced=args.operation == "ferrite")


if __name__ == "__main__":
    main()
