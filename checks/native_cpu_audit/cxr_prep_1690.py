"""Measure fixed-case CPU CXR stages without changing the production scorer (#1690)."""

import argparse
import cProfile
import functools
import hashlib
import importlib
import json
import os
import resource
import runpy
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

CXR = "pyrite.montecarlo.spectrum.cxr"
RUNNER = "pyrite.montecarlo.runner"
STAGES = {
    f"{RUNNER}.case_driver": {
        "_line_phase": "runner line orchestration",
        "_score_line_parts": "runner line scoring",
        "_whole_case_lines": "runner layer routing and output",
        "_segments_in_layer": "layer selection and gather",
    },
    f"{RUNNER}.reflection_cutoff": {
        "_line_selection": "selection orchestration",
        "select_reflection_cutoff": "reflection selection",
    },
    f"{RUNNER}.lattice_share": {
        "layer_emission_tables": "lattice share",
        "layer_isotropic_share": "lattice share",
        "share_only_tables": "lattice share",
    },
    "pyrite.materials.crystal": {
        "_reflection_families": "lattice enumeration and ranking",
        "reflection_coupling_tables": "coupling and form factors",
    },
    f"{CXR}._spectrum": {
        "_mc_spectrum": "CXR route dispatch",
        "_prepare_spectrum": "shared setup and kinematics",
        "_finalize_spectrum": "CXR final output",
        "_accumulate_batched": "batched dispatch",
        "_accumulate_per_hkl": "per-HKL dispatch",
    },
    f"{CXR}._batched": {
        "_batched_tables": "block-invariant preparation",
        "_batched_reflection_tables": "orientation and reflection tables",
        "_batched_block": "block temporary assembly",
        "_line_bracket": "line resonance brackets",
        "block_recoil_pair": "reflection recoil kinematics",
        "block_n_dot_g": "reflection recoil kinematics",
        "_cxr_kin_core": "reflection recoil kinematics",
        "_in_medium_kinematics": "Snell solve and interpolation",
        "_interp_gather_cxr_tables": "coupling and attenuation gathers",
        "block_slope_keep": "recoil slope and selection",
        "escape_mu_tables": "attenuation table setup",
        "compact_block": "compaction and selection",
        "_batched_incoherent_block": "line masks, gathers and dispatch",
        "_line_amplitudes": "amplitudes and polarization",
        "_escape_weights": "attenuation and line weights",
        "cxr_batched_keep": "escape pruning and selection",
        "accumulate_sincsq_windowed": "window allocation and output",
        "accumulate_sincsq": "unwindowed reduction",
    },
    f"{CXR}._node_window": {
        "row_window_plan": "line support preparation",
        "_chunk_bounds": "line support partition",
        "_sincsq_window_reduce": "node-window Numba reduction",
    },
}


def replace_aliases(stack, original, replacement, namespace="pyrite"):
    for name, module in tuple(sys.modules.items()):
        if module is None or not name.startswith(namespace):
            continue
        for attr, value in tuple(vars(module).items()):
            if value is original:
                stack.enter_context(patch.object(module, attr, replacement))


def stage_pass(run):
    spans = defaultdict(Counter)
    active = []
    routes = Counter()

    def wrap(fn, stage):
        @functools.wraps(fn)
        def timed(*args, **kwargs):
            routes[fn.__name__] += 1
            frame = [0.0]
            active.append(frame)
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                active.pop()
                if active:
                    active[-1][0] += elapsed
                spans[stage].update(calls=1, inclusive_s=elapsed, exclusive_s=elapsed - frame[0])

        return timed

    targets = {}
    for module, names in STAGES.items():
        owner = importlib.import_module(module)
        for name, stage in names.items():
            targets[getattr(owner, name)] = stage
    with ExitStack() as stack:
        for original, stage in targets.items():
            replace_aliases(stack, original, wrap(original, stage))
        start = time.perf_counter()
        result = run()
        wall = time.perf_counter() - start
    return result, {"wall_s": wall, "stages": spans, "calls_by_function": routes}


def census_pass(run):
    observed = defaultdict(list)
    crystal = importlib.import_module("pyrite.materials.crystal")
    batched = importlib.import_module(f"{CXR}._batched")
    windows = importlib.import_module(f"{CXR}._node_window")

    def collect(fn, inspect):
        @functools.wraps(fn)
        def counted(*args, **kwargs):
            return inspect(fn, *args, **kwargs)

        return counted

    def coupling(fn, crystal_key, hkls, energies, b=0.0, henke=False, xp=np, **kw):
        result = fn(crystal_key, hkls, energies, b, henke, xp, **kw)
        array = np.ascontiguousarray(energies)
        key = (
            None
            if callable(b)
            else (
                crystal_key,
                tuple(map(tuple, hkls)),
                array.shape,
                array.dtype.str,
                hashlib.sha256(array).hexdigest(),
                float(b),
                bool(henke),
                xp.__name__,
                kw.get("bonding_charge", True),
            )
        )
        key_hash = None if key is None else hashlib.sha256(repr(key).encode()).hexdigest()
        observed["coupling"].append(
            {
                "key": key_hash,
                "crystal": crystal_key,
                "hkls": len(hkls),
                "energy_nodes": array.size,
                "bytes": sum(a.nbytes for a in result),
            }
        )
        return result

    def orientation(fn, state):
        cache = state.request._table_cache
        before = () if cache is None else tuple(cache.values())
        result = fn(state)
        observed["orientation"].append(
            {
                "crystal": state.request.crystal,
                "coherent": bool(state.request.coherent),
                "cache_present": cache is not None,
                "hit": any(value is result for value in before),
                "array_bytes": sum(a.nbytes for a in result if isinstance(a, np.ndarray)),
            }
        )
        return result

    def support(fn, tail, energy, width):
        result = fn(tail, energy, width)
        _, lo, hi, mode, *_ = result
        observed["support"].append(
            {
                "lines": int(energy.size),
                "direct_mode_lines": int(np.count_nonzero(mode == windows._MODE_DIRECT)),
                "truncated_direct_lines": int(
                    np.count_nonzero((mode == windows._MODE_DIRECT) & (hi - lo + 1 < tail.n))
                ),
                "window_nodes": int(np.maximum(hi - lo + 1, 0).sum()),
            }
        )
        return result

    def block(fn, state, tables, section):
        result = fn(state, tables, section)
        observed["block"].append(
            {
                "pairs": int(result.keep.size),
                "keep_before_amplitudes": int(np.count_nonzero(result.keep)),
            }
        )
        return result

    with ExitStack() as stack:
        for fn, inspect in (
            (crystal.reflection_coupling_tables, coupling),
            (batched._batched_reflection_tables, orientation),
            (batched._batched_block, block),
            (windows.row_window_plan, support),
        ):
            replace_aliases(stack, fn, collect(fn, inspect))
        result = run()
    return result, observed


def measure(args):
    from pyrite._jit_cache import NumbaCompileRecorder

    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 4:
        raise RuntimeError(f"expected four Slurm CPUs, got {affinity}")
    audit = runpy.run_path("checks/native_cpu_audit.py")
    factory = (
        audit["photon_case_workload"]
        if args.case == "photon-case"
        else functools.partial(audit["case_workload"], "layered")
    )
    start = time.perf_counter()
    run, parameters = factory()
    record = {"parameters": parameters, "setup_s": time.perf_counter() - start, "samples": []}
    for i in range(args.repeats + 1):
        start, cpu_start = time.perf_counter(), time.process_time()
        if i == 0:
            with NumbaCompileRecorder() as compiler:
                result = run()
            record["cold_compile_s"] = compiler.total_s
            record["cold_compile_by_kernel"] = compiler.by_kernel()
        else:
            result = run()
        record["samples"].append(
            {
                "wall_s": time.perf_counter() - start,
                "cpu_s": time.process_time() - cpu_start,
                **result,
            }
        )
        save(args.out, record)
        print(
            f"{args.case} repetition={i} wall_s={record['samples'][-1]['wall_s']:.3f}", flush=True
        )
    record["headline_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    record["environment"] = audit["environment"]()
    if code_sha := os.environ.get("CODE_SHA"):
        record["environment"]["revision"] = code_sha
    reference = record["samples"][0]["arrays"]
    if any(sample["arrays"] != reference for sample in record["samples"]):
        raise RuntimeError("warm repetitions changed complete-case arrays")
    save(args.out, record)
    if args.stage:
        result, record["stage_pass"] = stage_pass(run)
        if result["arrays"] != reference:
            raise RuntimeError("stage wrappers changed complete-case arrays")
        save(args.out, record)
        profiler = cProfile.Profile()
        start = time.perf_counter()
        result = profiler.runcall(run)
        record["profile_wall_s"] = time.perf_counter() - start
        profiler.dump_stats(args.out.with_suffix(".pstats"))
        record["profile"] = audit["profile_rows"](profiler)
        if result["arrays"] != reference:
            raise RuntimeError("cProfile changed complete-case arrays")
        result, record["census"] = census_pass(run)
        if result["arrays"] != reference:
            raise RuntimeError("census changed complete-case arrays")
        save(args.out, record)


def save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, default=str) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("photon-case", "layered"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stage", action="store_true")
    measure(parser.parse_args())
