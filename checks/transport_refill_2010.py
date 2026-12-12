"""Compare automatic host refill, a larger host pass and bounded CUDA refill (#2010).

Run as a module from a synced checkout with PYRITE_MC_BACKEND=cuda and pinned
tables. The HOPG case is #1962 seed 0 (STREAM_CXR=none disables CXR). The W
case is one #907 block at seed 7 (10 um, or --thickness-nm). Both use FP64 transport and FP32 scoring
arrays. Use --rows 512 to test a longer quantum on W.

Only isolated diagnostics synchronize individual phases, sample memory every
5 ms and read back trajectories for hashing. The stage includes compaction
and status readbacks. The to_host_bytes list counts explicit status transfers,
excluding the host schedule's scalar gather size. For achieved occupancy
and active lanes, repeat under ncu with --nvtx --nvtx-include 'refill.device/'
--section Occupancy --section SourceCounters --section WarpStateStats and
filter to the transport kernel. Use refill.auto/ and refill.large/ for controls.
Profiler runs must be kept out of timing comparisons.
"""

import argparse
import json
import os
import sys
from dataclasses import replace
from inspect import signature
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from checks.streamed_scoring_memory import _case
from checks.thread_pipeline_integration import _digest
from checks.transport_kernel_variants import _kernel_attributes
from pyrite import api
from pyrite._math_mode import case_math_mode
from pyrite._util.arrays import host_array
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.transport_options import restored_transport_tuning
from pyrite.montecarlo.transport import batching
from pyrite.montecarlo.transport.continuation import TransportContinuationConfig
from pyrite.validation.check_records import current_revision


def fixture(scene, histories, thickness_nm=None):
    if scene == "hopg":
        return _case("hopg", histories, 30, 1e4, 0, point_spot=True, fixed_reflections=True)
    from checks.streamed_block_sizing import scene_for

    thickness_um = 10 if thickness_nm is None else thickness_nm / 1000
    target = scene_for(histories, None, 512, 32, 0, thickness_um)
    return api.build_case(target, target.numerics)


def request(case, config, full):
    call = runner.run_case if full else runner._transport_case
    with restored_transport_tuning((config, "fp64")):
        runner.BACKEND.synchronize()
        start = perf_counter()
        result = call(case, transport_core="cuda", keep_segments_on_device=True)
        runner.BACKEND.synchronize()
        elapsed = perf_counter() - start
    if result.get("_recovery_events") or result.get("_recovery_path") in {
        "host_segments",
        "cpu_spectrum",
    }:
        raise RuntimeError("recovery invalidated resident comparison")
    if not full and not runner.BACKEND.is_array(result["segs"]["L_ang"]):
        raise RuntimeError("expected CUDA rows")
    return elapsed, result


def array_digests(output):
    """Hash host and CUDA columns one at a time, preserving dtype and shape."""
    return {
        k: _digest(host_array(v))
        for k, v in output.items()
        if isinstance(v, np.ndarray) or runner.BACKEND.is_array(v)
    }


def diagnose(case, name, config):
    """Fence existing NVTX seams and count explicit status downloads during staging."""
    from cupyx.profiler import time_range

    from checks.streamed_block_sizing import Memory
    from pyrite.montecarlo.transport import _jit_launch

    select = _jit_launch.transport_kernel_variant
    drive = batching._drive_continuation_rounds
    stack, rounds, kernels = [], [], []
    phase = {}

    def variant(switches, precision):
        if (
            not switches.cont_on
            or bool(switches.refill_on) != (name == "device")
            or precision != "fp64"
        ):
            raise RuntimeError(
                f"{name} selected unexpected transport kernel {switches} {precision}"
            )
        kernel = select(switches, precision)
        kernels.append(kernel)
        return kernel

    def push(label):
        if label.startswith("pyrite.transport.continuation."):
            runner.BACKEND.synchronize()
            if label.endswith(".launch"):
                phase["start"] = perf_counter()
            stack.append((label.rsplit(".", 1)[1], perf_counter()))
        else:
            stack.append(None)

    def pop():
        if entry := stack.pop():
            runner.BACKEND.synchronize()
            key, start = entry
            phase[key + "_s"] = perf_counter() - start

    def observed(*args, **kwargs):
        bound = signature(drive).bind(*args, **kwargs)
        copy = bound.arguments["to_host"]

        def download(array):
            if stack and stack[-1] and stack[-1][0] == "stage":
                phase.setdefault("to_host_bytes", []).append(int(array.nbytes))
            return copy(array)

        bound.arguments["to_host"] = download
        return drive(*bound.args, **bound.kwargs)

    def on_round(record):
        if "start" in phase:
            phase["round_s"] = perf_counter() - phase.pop("start")
        rounds.append({**record, **phase})
        phase.clear()

    probe = replace(config, continuation=replace(config.continuation, on_round=on_round))
    runner.BACKEND.release_memory()
    with Memory() as resident:
        request(case, config, True)
    runner.BACKEND.release_memory()
    with (
        patch.object(runner, "_nsys_push", push),
        patch.object(runner, "_nsys_pop", pop),
        patch.object(batching, "_drive_continuation_rounds", observed),
        patch.object(_jit_launch, "transport_kernel_variant", variant),
        time_range(f"refill.{name}"),
        Memory() as memory,
    ):
        _, tp = request(case, probe, False)
    rows = tp["segs"]
    launches = [r for r in rounds if r["phase"] == "round"]
    if not launches or not kernels:
        raise RuntimeError(f"{name} did not exercise the requested continuation path")
    return dict(
        rounds=rounds,
        launches=len(launches),
        device_refills=sum(r["device_refills"] for r in launches),
        claim_atomics=sum(r["claim_atomics"] for r in launches),
        stage_s=sum(r["stage_s"] for r in launches),
        assembly_s=sum(r["assemble_s"] for r in rounds if r["phase"] == "assembly"),
        tail_launch_s=sum(r["launch_s"] for r in launches if r["launched"] <= 256),
        theoretical_resources=_kernel_attributes(kernels[-1]),
        transport_peak_pool_bytes=memory.used_peak,
        transport_peak_device_bytes=memory.dev_peak,
        resident_peak_pool_bytes=resident.used_peak,
        resident_peak_device_bytes=resident.dev_peak,
        rows=int(rows["L_ang"].size),
        trajectory_sha256=array_digests(rows),
        tallies={k: int(v) for k, v in rows.items() if k.startswith("n_")},
    )


def sample(case, config):
    wall = request(case, config, False)[0]
    full, output = request(case, config, True)
    # Compare each spectrum separately. In particular, a repeat of auto can
    # already differ in the last bits of a device reduction (#1225).
    spectra = array_digests(output)
    if not {"spec", "spec_characteristic", "brem", "brem_wide"} <= spectra.keys():
        raise RuntimeError("missing resident spectra")
    return dict(transport_s=wall, resident_s=full, spectra_sha256=spectra)


def spread(values):
    return dict(min=min(values), median=median(values), max=max(values))


def summarize(samples, profiles):
    reference = profiles["auto"]
    summary = {}
    for name, profile in profiles.items():
        arrays = ("trajectory_sha256", "tallies", "rows")
        ref = samples[0]["auto"]["spectra_sha256"]
        summary[name] = {
            "rows_and_exits_bitwise": all(profile[k] == reference[k] for k in arrays),
            "spectra_bitwise": all(s[name]["spectra_sha256"] == ref for s in samples),
        }
        for key in ("transport_s", "resident_s"):
            summary[name][key] = spread([s[name][key] for s in samples])
    for key in ("transport_s", "resident_s"):
        best = min(("auto", "large"), key=lambda arm: summary[arm][key]["median"])
        summary["device"][key]["best_host"] = best
        summary["device"][key]["paired_speedup"] = spread(
            [s[best][key] / s["device"][key] for s in samples]
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=("hopg", "w"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--histories", type=int)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--large-mib", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--thickness-nm", type=float, help="W slab thickness (default 10 um)")
    args = parser.parse_args()
    if args.thickness_nm is not None and (args.scene != "w" or args.thickness_nm <= 0):
        parser.error("--thickness-nm needs the w scene and a positive value")
    if args.rows < 1 or (args.histories is not None and args.histories < 1):
        parser.error("use positive --rows and --histories")
    if args.repeats < 2 or args.large_mib <= 512:
        parser.error("use >=2 repeats and >512 MiB for the larger host pass")
    if runner.BACKEND.name != "cuda" or runner.REAL != np.float32:
        parser.error("set PYRITE_MC_BACKEND=cuda and PYRITE_FP64=0")
    import cupy as cp

    default = 40_000 if args.scene == "hopg" else 16_384
    case = fixture(args.scene, args.histories or default, args.thickness_nm)
    if case_math_mode(case) != "reproducible" or case.get("line_grid_policy") is not None:
        parser.error("use reproducible math and explicit grids")
    auto = batching.PerElectronTransportConfig(
        schedule="auto", continuation=TransportContinuationConfig()
    )
    arms = dict(
        auto=auto,
        large=replace(auto, scratch_budget_bytes=args.large_mib << 20),
        device=replace(
            auto,
            continuation=TransportContinuationConfig(device_refill=True, rows_per_round=args.rows),
        ),
    )
    for config in arms.values():
        request(case, config, True)
    samples = []
    order = list(arms)
    for _ in range(args.repeats):
        samples.append({name: sample(case, arms[name]) for name in order})
        order = order[1:] + order[:1]
    profiles = {name: diagnose(case, name, config) for name, config in arms.items()}
    summary = summarize(samples, profiles)
    report = dict(
        command=sys.argv,
        revision=current_revision(),
        backend=runner.BACKEND.name,
        math=case_math_mode(case),
        transport_precision="fp64",
        scoring_dtype=np.dtype(runner.REAL).name,
        kernel_threads=auto.kernel_threads,
        device_rows=args.rows,
        repeats=args.repeats,
        cuda_driver=cp.cuda.runtime.driverGetVersion(),
        cupy=cp.__version__,
        device=runner.BACKEND.device.name,
        catalog=os.getenv("PYRITE_CATALOG"),
        histories=case["Ne"],
        brem_histories=case["Ne_brem"],
        seed=case["seed"],
        thickness_nm=args.thickness_nm,
        cxr=case.get("cxr_source", "mc"),
        scratch_bytes={k: v.scratch_budget_bytes for k, v in arms.items()},
        summary=summary,
        samples=samples,
        diagnostics=profiles,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not all(s["rows_and_exits_bitwise"] and s["spectra_bitwise"] for s in summary.values()):
        raise SystemExit("Bitwise mismatch. Check auto repeatability and per-array digests.")
    if not profiles["device"]["device_refills"]:
        raise SystemExit("No lane refilled. Increase --histories or --rows and retry.")


if __name__ == "__main__":
    main()
