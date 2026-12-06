"""Compare Ferrite CPU CXR gather arms on the pinned #1716 fixtures."""

import argparse
import importlib.metadata
import json
import os
import platform
import resource
import runpy
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numba
import numpy as np

from pyrite._backend import BACKEND, REAL
from pyrite._native_cpu import load_cxr_cpu
from pyrite.montecarlo.spectrum.cxr import _batched, _pair_mask

ROOT = Path(__file__).resolve().parents[2]
ARMS = {
    "dense": (False, False),
    "spans": (True, False),
    "survivors": (False, True),
    "combined": (True, True),
}
SERIAL_POOLS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYRITE_FFT_THREADS")


def packed_payload(original, packed):
    """Count newly allocated ndarray payloads in one packed block or table view."""
    return sum(
        value.nbytes
        for key, value in vars(packed).items()
        if isinstance(value, np.ndarray) and value is not getattr(original, key)
    )


class GatherProbe:
    def __init__(self, native):
        self.native = native
        self.prepare = _pair_mask.prepare
        self.blocks = []
        self.bindings = defaultdict(lambda: {"wall_s": 0.0, "calls": 0, "pairs": 0})

    def observe_prepare(self, st, bt, blk, bracket, native, limit):
        result = self.prepare(st, bt, blk, bracket, native, limit)
        candidates = blk.keep.size
        kept = int(np.count_nonzero(blk.keep))
        path = "empty"
        payload = scratch = 0
        if result is not None:
            block, tables, packed_bracket = result
            path = "dense" if block is blk else "packed"
            if path == "packed":
                if block.keep.shape != (kept, 1) or not kept <= limit * candidates:
                    raise RuntimeError("Packing exceeded reduction block admission")
                payload = (
                    packed_payload(blk, block)
                    + packed_payload(bt, tables)
                    + sum(array.nbytes for array in packed_bracket)
                )
                # np.nonzero supplies two intp index columns while packing.
                scratch = 2 * kept * np.dtype(np.intp).itemsize
        self.blocks.append(
            {
                "candidates": candidates,
                "kept": kept,
                "path": path,
                "layered_escape": bt.escape_mu is not None,
                "packed_payload_bytes": payload,
                "packed_index_scratch_bytes": scratch,
            }
        )
        return result

    def observe_binding(self, name, fn, *args):
        start = time.perf_counter()
        result = fn(*args)
        stats = self.bindings[name]
        stats["wall_s"] += time.perf_counter() - start
        stats["calls"] += 1
        stats["pairs"] += args[0].size
        return result

    def stage_pass(self, prep, run):
        prep["STAGES"].setdefault(f"{prep['CXR']}._pair_mask", {}).update(
            prepare="pair-mask preparation", pack_pairs="survivor packing"
        )
        prep["STAGES"].setdefault(f"{prep['CXR']}._row_compaction", {})["escape_mu"] = (
            "layered exact mu"
        )

        # Install the observation outside the timed prepare so occupancy and
        # payload inspection do not enter its timing.
        def observed_run():
            self.prepare = _pair_mask.prepare
            with patch.object(_pair_mask, "prepare", self.observe_prepare):
                return run()

        with ExitStack() as stack:
            for name in ("line_bracket", "line_bracket_spans", "line_gather"):
                binding = getattr(self.native, name)
                stack.enter_context(
                    patch.object(self.native, name, partial(self.observe_binding, name, binding))
                )
            return prep["stage_pass"](observed_run)


def verify_dispatch(probe, args, spans, mask):
    if not probe.blocks:
        raise RuntimeError("Workload did not use the CPU batched scorer")
    brackets = "line_bracket_spans" if spans else "line_bracket"
    expected_pairs = sum(block["candidates"] for block in probe.blocks)
    if probe.bindings[brackets]["pairs"] != expected_pairs or probe.bindings[brackets][
        "calls"
    ] != len(probe.blocks):
        raise RuntimeError("Unexpected native bracket dispatch")
    gather_pairs = 0
    for block in probe.blocks:
        candidates, kept = block["candidates"], block["kept"]
        expected = "dense"
        if mask and kept <= args.limit * candidates:
            expected = "packed" if kept else "empty"
        if block["path"] != expected:
            raise RuntimeError(f"Expected {expected} gather, found {block['path']}")
        if args.case == "control" and kept * 100 != args.occupancy * candidates:
            raise RuntimeError("Control did not achieve the requested occupancy")
        gather_pairs += candidates if expected == "dense" else kept
    if probe.bindings["line_gather"]["pairs"] != gather_pairs or probe.bindings["line_gather"][
        "calls"
    ] != sum(b["path"] != "empty" for b in probe.blocks):
        raise RuntimeError("Unexpected native gather dispatch")
    if args.case != "control" and mask and not any(b["path"] == "packed" for b in probe.blocks):
        raise RuntimeError("Complete case did not exercise survivor packing")
    if args.case == "layered" and not any(b["layered_escape"] for b in probe.blocks):
        raise RuntimeError("Layered case did not exercise batched escape")


def measure(args):
    if sys.platform != "linux" or not _batched._numpy_backend() or REAL != np.float64:
        raise RuntimeError("This probe requires Linux and the FP64 NumPy backend")
    if not args.smoke and (platform.machine() != "x86_64" or len(os.sched_getaffinity(0)) != 4):
        raise RuntimeError("Qualification requires Linux x86-64 and four pinned logical CPUs")
    if os.environ.get("PYRITE_FERRITE_RNG") != "0":
        raise RuntimeError("Set PYRITE_FERRITE_RNG=0 for a CXR-only comparison")
    if numba.get_num_threads() != args.threads:
        raise RuntimeError("The active Numba pool does not match the requested thread count")
    if not args.smoke and (
        any(os.environ.get(key) != "1" for key in SERIAL_POOLS)
        or os.environ.get("PYRITE_MATH") != "reproducible"
        or os.environ.get("PYRITE_MC_TRANSPORT_PRECISION") != "fp64"
    ):
        raise RuntimeError(
            "Qualification needs reproducible math, FP64 transport and serial BLAS/FFT"
        )

    mask_probe = runpy.run_path(str(ROOT / "checks/native_cpu_audit/cxr_mask_1716.py"))
    spans, mask = ARMS[args.arm]
    os.environ.update(
        PYRITE_FERRITE_CXR="1",
        PYRITE_FERRITE_CXR_SPANS=str(int(spans)),
        PYRITE_FERRITE_CXR_MASK=str(int(mask)),
    )
    native = load_cxr_cpu()
    run, parameters = mask_probe["workload"](args.case, args.occupancy)
    comparison_keys = mask_probe["comparison_keys"]
    samples = []
    runs = 0 if args.parity_only else args.repeats + 1
    with patch.object(_pair_mask, "MAX_KEEP_FRACTION", args.limit):
        for repeat in range(runs):
            start = time.perf_counter()
            result = run()
            samples.append(
                {
                    "wall_s": time.perf_counter() - start,
                    "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    **result,
                }
            )
            print(
                f"{args.case} {args.arm} sample {repeat}: {samples[-1]['wall_s']:.3f} s", flush=True
            )
        probe = GatherProbe(native)
        result, stages = probe.stage_pass(mask_probe["PREP"], run)

    verify_dispatch(probe, args, spans, mask)
    ref = comparison_keys(result)
    if any(comparison_keys(sample) != ref for sample in samples):
        raise RuntimeError("Stage replay or warmed results differ from the first sample")
    environment = mask_probe["AUDIT"]["environment"]()
    environment["backend"] = BACKEND.name
    environment["ferrite_version"] = importlib.metadata.version("pyrite-ferrite")
    environment["native_abi"] = native.abi_version()
    record = {
        "case": args.case,
        "arm": args.arm,
        "max_packed_occupancy": args.limit,
        "parameters": parameters,
        "environment": environment,
        "smoke": args.smoke,
        "identity": ref,
        "samples": samples,
        "peak_rss_bytes": samples[-1]["peak_rss_bytes"] if samples else None,
        "stage_pass": stages,
        "native_bindings": probe.bindings,
        "blocks": probe.blocks,
    }
    mask_probe["PREP"]["save"](args.out, record)


def compare(directory):
    groups = defaultdict(list)
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        env = record["environment"]
        key = (
            record["case"],
            record["parameters"].get("occupancy_pct"),
            env["numba_threads"],
        )
        groups[key].append(record)
    if not groups:
        raise RuntimeError(f"No sample records in {directory}")
    for key, records in groups.items():
        dense = next((record for record in records if record["arm"] == "dense"), None)
        if dense is None:
            raise RuntimeError(f"No dense reference for {key}")
        by_arm = defaultdict(list)
        peaks = defaultdict(list)
        arms = set()
        for record in records:
            if (
                record["identity"] != dense["identity"]
                or record["parameters"] != dense["parameters"]
                or record["environment"] != dense["environment"]
                or record["max_packed_occupancy"] != dense["max_packed_occupancy"]
                or record["smoke"] != dense["smoke"]
            ):
                raise RuntimeError(f"Incomparable result for {key} {record['arm']}")
            arm = record["arm"]
            arms.add(arm)
            if record["samples"]:
                by_arm[arm].extend(sample["wall_s"] for sample in record["samples"][1:])
                peaks[arm].append(record["peak_rss_bytes"] / 2**20)
        print(f"{key} complete-output parity for {', '.join(sorted(arms))}")
        for arm, warm in by_arm.items():
            print(
                f"  {arm:9} {median(warm):.3f} [{min(warm):.3f}, {max(warm):.3f}] s"
                f"  {max(peaks[arm]):.1f} MiB  n={len(warm)}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("photon-case", "layered", "control", "compare"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=ARMS, default="dense")
    parser.add_argument("--threads", type=int, choices=(1, 4), default=1)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--occupancy", type=int, choices=(45, 50, 55, 60, 65, 70, 100), default=100)
    parser.add_argument("--limit", type=float, default=_pair_mask.MAX_KEEP_FRACTION)
    parser.add_argument("--smoke", action="store_true", help="allow unqualified host or affinity")
    parser.add_argument(
        "--parity-only",
        action="store_true",
        help="run the instrumented replay without timing trials",
    )
    args = parser.parse_args()
    if args.case == "compare":
        compare(args.out)
    elif args.repeats < 1 or not 0 < args.limit <= 1:
        parser.error("measurement needs warm repeats and a packing limit in (0, 1]")
    else:
        if os.environ.get("NUMBA_NUM_THREADS") != str(args.threads):
            parser.error("set NUMBA_NUM_THREADS to --threads before launch")
        measure(args)


if __name__ == "__main__":
    main()
