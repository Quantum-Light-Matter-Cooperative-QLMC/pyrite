"""Compare masking before bracketing with the current FP64 CXR path (#1856)."""

import argparse
import hashlib
import json
import os
import resource
import runpy
import time
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numba
import numpy as np

from pyrite._backend import BACKEND, REAL
from pyrite._native_cpu import load_cxr_cpu
from pyrite.montecarlo.spectrum.cxr import _batched, _line_interp, _pair_mask

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = ("numpy", "rayon", "survivors")
CONTROLS = {"empty": 0, "dense": 100}
POOL_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYRITE_FFT_THREADS")


def packed_payload(original, packed):
    return sum(
        value.nbytes
        for key, value in vars(packed).items()
        if isinstance(value, np.ndarray) and value is not getattr(original, key)
    )


def census(run, prep):
    """Run once outside headline timings with counters and per-stage clocks."""
    times = defaultdict(float)
    blocks, brackets, gathers = [], [], []
    digest = hashlib.sha256()

    def record_stage(fn, name, observe=None):
        @wraps(fn)
        def recorded(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            times[name] += time.perf_counter() - start
            if observe is not None:
                observe(args, result)
            return result

        return recorded

    def count_block(args, result):
        _, tables, block, *_ = args
        keep = int(np.count_nonzero(block.keep))
        packed = result is not None and result[0] is not block
        payload = 0
        if packed:
            payload = (
                packed_payload(block, result[0])
                + packed_payload(tables, result[1])
                + 2 * keep * np.dtype(np.intp).itemsize
            )
        blocks.append(
            {
                "candidates": block.keep.size,
                "kept": keep,
                "route": "empty" if result is None else ("packed" if packed else "dense"),
                "packed_payload_and_indices_bytes": payload,
            }
        )

    def count_brackets(args, result):
        brackets.append(
            {
                "pairs": args[0].size,
                "bytes": sum(array.nbytes for array in result),
                "bytes_per_pair": sum(array.itemsize for array in result),
            }
        )

    def count_gathers(args, result):
        _, bracket, rows, *_ = args
        gathers.append(result[0].size)
        for array in (*bracket, rows, *result):
            digest.update(np.ascontiguousarray(array).view(np.uint8))

    targets = (
        (_line_interp._line_kinematics, "window mask and kinematics", None),
        (_batched.block_slope_keep, "slope mask", None),
        (_pair_mask.prepare, "mask admission and packing", count_block),
        (_pair_mask.pack_pairs, "packing", None),
        (_line_interp._line_table_bracket, "bracketing", count_brackets),
        (_line_interp._gather_line_tables, "gather", count_gathers),
    )
    with ExitStack() as stack:
        for fn, name, observe in targets:
            prep["replace_aliases"](stack, fn, record_stage(fn, name, observe))
        result = run()
    return result, {
        "blocks": blocks,
        "brackets": brackets,
        "gathers": gathers,
        "gather_digest": digest.hexdigest(),
        "stage_s": times,
    }


def validate_counts(counts, arm):
    blocks, brackets, gathers = map(counts.__getitem__, ("blocks", "brackets", "gathers"))
    if not blocks:
        raise RuntimeError("case did not reach the ordinary batched CPU scorer")
    expected = [b["kept"] if b["route"] == "packed" else b["candidates"] for b in blocks]
    expected_gathers = [
        pairs for b, pairs in zip(blocks, expected, strict=True) if b["route"] != "empty"
    ]
    expected_brackets = (
        expected_gathers if arm == "survivors" else [b["candidates"] for b in blocks]
    )
    if (
        gathers != expected_gathers
        or [bracket["pairs"] for bracket in brackets] != expected_brackets
    ):
        raise RuntimeError(f"{arm} did not perform the expected bracket and gather work")
    bytes_per_pair = brackets[0]["bytes_per_pair"] if brackets else 0
    packed_bytes = [
        b["packed_payload_and_indices_bytes"] + bytes_per_pair * b["kept"]
        for b in blocks
        if b["route"] == "packed"
    ]
    return {
        "candidate_pairs": sum(b["candidates"] for b in blocks),
        "kept_pairs": sum(b["kept"] for b in blocks),
        "bracketed_pairs": sum(expected_brackets),
        "gathered_pairs": sum(gathers),
        "max_bracket_bytes": max((entry["bytes"] for entry in brackets), default=0),
        "max_packed_bytes": max(packed_bytes, default=0),
    }


def measure(args):
    if (
        BACKEND.name != "cpu"
        or REAL != np.float64
        or len(os.sched_getaffinity(0)) != 4
        or numba.get_num_threads() != args.threads
        or any(os.environ.get(name) != "1" for name in POOL_LIMITS)
        or os.environ.get("PYRITE_FERRITE_RNG") != "0"
        or os.environ.get("PYRITE_MATH") != "reproducible"
        or os.environ.get("PYRITE_MC_TRANSPORT_PRECISION") != "fp64"
    ):
        raise RuntimeError("requires FP64 CPU reproducible math, four pinned CPUs and capped pools")

    fixtures = runpy.run_path(str(ROOT / "checks/native_cpu_audit/cxr_mask_1716.py"))
    audit, prep = fixtures["AUDIT"], fixtures["PREP"]
    if args.case == "empty":
        score, parameters = fixtures["scorer_fixture"](control=True, occupancy=CONTROLS["empty"])

        def run():
            spec = score()
            if np.any(spec != 0):
                raise RuntimeError("all-rejected control produced a nonzero spectrum")
            return {"arrays": {"spec": audit["digest"](spec)}}
    else:
        name = "control" if args.case == "dense" else args.case
        run, parameters = fixtures["workload"](name, CONTROLS["dense"])

    native = args.arm != "numpy"
    flags = {
        "PYRITE_FERRITE_CXR": str(int(native)),
        "PYRITE_FERRITE_CXR_MASK": "1",
        "PYRITE_FERRITE_CXR_RAYON": str(int(native)),
        "PYRITE_FERRITE_CXR_BUCKETS": "0",
        "PYRITE_FERRITE_CXR_SPANS": "0",
        "PYRITE_FERRITE_CXR_FUSED_KINEMATICS": "0",
    }
    identity = fixtures["comparison_keys"]
    samples = []
    with (
        patch.dict(os.environ, flags),
        patch.object(_pair_mask, "BRACKET_SURVIVORS", args.arm == "survivors"),
    ):
        if native and load_cxr_cpu() is None:
            raise RuntimeError("install the Ferrite wheel before running the native arms")
        if not args.census_only:
            for repeat in range(args.repeats + 1):
                start = time.perf_counter()
                result = run()
                sample = {
                    "wall_s": time.perf_counter() - start,
                    "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    **result,
                }
                samples.append(sample)
                print(
                    f"{args.case} {args.arm} {args.threads} #{repeat}: {sample['wall_s']:.3f} s",
                    flush=True,
                )
        result, counts = census(run, prep)

    reference = identity(result)
    if any(identity(sample) != reference for sample in samples):
        raise RuntimeError("timed cases and instrumented replay differ")
    prep["save"](
        args.out,
        {
            "case": args.case,
            "arm": args.arm,
            "parameters": parameters,
            "environment": audit["environment"](),
            "identity": reference,
            "counts": {**counts, **validate_counts(counts, args.arm)},
            "samples": samples,
        },
    )


def compare(directory):
    groups = defaultdict(list)
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        groups[record["case"], record["environment"]["numba_threads"]].append(record)
    if not groups:
        raise RuntimeError(f"No results in {directory}")
    for key, records in groups.items():
        rayon = next(record for record in records if record["arm"] == "rayon")
        print(f"{key[0]}, {key[1]} lanes")
        for arm in ARMS:
            matching = [record for record in records if record["arm"] == arm]
            for record in matching:
                if record["parameters"] != rayon["parameters"]:
                    raise RuntimeError(f"inputs changed between {arm} and Rayon")
                if arm != "numpy" and (
                    record["identity"] != rayon["identity"]
                    or record["counts"]["gather_digest"] != rayon["counts"]["gather_digest"]
                ):
                    raise RuntimeError(f"{arm} changed the ordered gathers, spectra or reflections")
            warm = [sample for record in matching for sample in record["samples"][1:]]
            if warm:
                wall = [sample["wall_s"] for sample in warm]
                rss = max(sample["peak_rss_bytes"] for sample in warm) / 2**20
                print(
                    f"  {arm}: {median(wall):.3f} [{min(wall):.3f}, {max(wall):.3f}] s, {rss:.1f} MiB"
                )
            if matching:
                counts = matching[0]["counts"]
                bracketed, gathered = (
                    int(counts[name]) for name in ("bracketed_pairs", "gathered_pairs")
                )
                print(f"    {bracketed:,} bracketed, {gathered:,} gathered")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("photon-case", "layered", "empty", "dense", "compare"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="rayon")
    parser.add_argument("--threads", type=int, choices=(1, 4), default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--census-only", action="store_true")
    args = parser.parse_args()
    if args.case == "compare":
        compare(args.out)
    elif not args.census_only and args.repeats < 1:
        parser.error("--repeats must be positive")
    else:
        measure(args)


if __name__ == "__main__":
    main()
