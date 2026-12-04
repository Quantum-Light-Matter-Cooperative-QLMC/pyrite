"""Overhead, event timing and capture window of GPU phase instrumentation (#1623).

Usage (allocated CUDA GPU, FP64), on the frozen W control of #1575/#1623::

    PYRITE_FP64=1 python checks/gpu_phases_1623.py plain band tungsten 1000 1e7 out.json
    PYRITE_FP64=1 python checks/gpu_phases_1623.py enabled band tungsten 1000 1e7 out.json
    PYRITE_FP64=1 nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
        python checks/gpu_phases_1623.py capture band tungsten 1000 1e7 out.json

Transport runs once per process (``fp64_launch_geometry_1575.prepare``); the
production FP64 scorer then rescored the same frozen segments.

* ``plain``: warm, then ``--reps`` fenced production scores with output
  digests and CuPy pool bytes. It imports nothing added by #1623, so a driver
  can run it under a checkout without the instrumentation and under this one,
  alternating processes, to price the disabled path against no code at all.
* ``enabled``: in one process, alternating arms with instrumentation off,
  NVTX ranges only, and NVTX plus event timing (rotating arm order per
  repetition); bitwise output equality across arms and replay; per-phase GPU
  and CPU-submit milliseconds from the event arm, resolved after the existing
  end-of-score fence.
* ``capture``: :func:`pyrite._gpu_phases.capture_window` around ``--reps``
  warmed scores, asserting the fused kernel launched inside the window.

Instrumented times are diagnostic only, never production speedup evidence.
Measurement record only; it changes no production path.
"""

import argparse
import hashlib
import json
import os
import runpy
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).parent


def _fixture(args):
    import pyrite.validation.check_records as records

    if os.environ.get("CODE_SHA"):
        # Paired checkouts carry no sync stamp; the job records which tree ran.
        records.current_revision = lambda: os.environ["CODE_SHA"]
    return runpy.run_path(str(HERE / "fp64_launch_geometry_1575.py"))["prepare"](args)


def _kernel_name(mode):
    """Kernel production launches: CUDA ``auto`` uses the P0 names (#1634)."""
    from pyrite._gpu_phases import backend_name
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _fused_mode

    p0 = backend_name() == "cuda" and _fused_mode() == "auto"
    return mode if p0 else f"fp64_{mode}"


def _score(fixture):
    from pyrite._backend import _to_cpu

    fixture["synchronize"]()
    start = perf_counter()
    values = fixture["score"]()
    fixture["synchronize"]()
    seconds = perf_counter() - start
    return np.asarray(_to_cpu(values), dtype=np.float64), seconds


def _digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def plain(args, fixture):
    import cupy as cp

    for _ in range(args.warmup):
        _score(fixture)
    pool = cp.get_default_memory_pool()
    seconds, digests, used, total = [], set(), [], []
    for _ in range(args.reps):
        values, wall = _score(fixture)
        seconds.append(wall)
        digests.add(_digest(values))
        used.append(int(pool.used_bytes()))
        total.append(int(pool.total_bytes()))
    return {
        "seconds": seconds,
        "median_seconds": float(np.median(seconds)),
        "sha256": sorted(digests),
        "pool_used_bytes": used,
        "pool_total_bytes": total,
        "instrumented_tree": _has_phases(),
    }


def _has_phases():
    try:
        import pyrite._gpu_phases  # noqa: F401
    except ImportError:
        return False
    return True


def enabled(args, fixture):
    from pyrite import _gpu_phases as gp

    def off_env():
        os.environ.pop(gp.PHASES_ENV, None)
        gp.refresh_from_environment()

    def off():
        off_env()
        return _score(fixture) + (None,)

    def nvtx():
        os.environ[gp.PHASES_ENV] = "1"
        gp.refresh_from_environment()
        try:
            return _score(fixture) + (None,)
        finally:
            off_env()

    def events():
        os.environ[gp.PHASES_ENV] = "1"
        gp.refresh_from_environment()
        try:
            with gp.phase_timing(capacity=args.capacity) as recorder:
                values, seconds = _score(fixture)  # its final fence is the sync point
                start = perf_counter()
                records = recorder.resolve()
                resolve_s = perf_counter() - start
                summary = gp.PhaseRecorder.summary(records)
                summary.update(
                    dropped=recorder.dropped, launches=dict(recorder.launches), resolve_s=resolve_s
                )
            return values, seconds, summary
        finally:
            off_env()

    arms = {"off": off, "nvtx": nvtx, "events": events}
    for arm in arms.values():
        for _ in range(args.warmup):
            arm()
    reference, _, _ = off()
    replay, _, _ = off()
    result = {
        "replay_bitwise": bool(np.array_equal(reference, replay)),
        "sha256": _digest(reference),
        "arms": {name: {"seconds": [], "bitwise": True} for name in arms},
        "phases": [],
    }
    names = list(arms)
    for rep in range(args.reps):
        order = names[rep % 3 :] + names[: rep % 3]
        for name in order:
            values, seconds, summary = arms[name]()
            entry = result["arms"][name]
            entry["seconds"].append(seconds)
            entry["bitwise"] &= bool(np.array_equal(values, reference))
            if summary is not None:
                result["phases"].append(summary)
    for name, entry in result["arms"].items():
        entry["median_seconds"] = float(np.median(entry["seconds"]))
        if name != "off":
            ratio = np.divide(entry["seconds"], result["arms"]["off"]["seconds"])
            entry["median_ratio_to_off"] = float(np.median(ratio))
    return result


def capture(args, fixture):
    from pyrite import _gpu_phases as gp

    report = gp.capture_window(
        fixture["score"],
        reps=args.reps,
        warmup=args.warmup,
        kernels=(_kernel_name(args.mode),),
        synchronize=fixture["synchronize"],
        events=True,
        capacity=args.capacity,
    )
    return {
        "reps": report.reps,
        "warmup": report.warmup,
        "kernels": report.kernels,
        "wall_s": report.wall_s,
        "dropped": report.dropped,
        "summary": gp.PhaseRecorder.summary(report.records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plain", "enabled", "capture"))
    parser.add_argument("mode", choices=("spectrum", "band"))
    parser.add_argument("material")
    parser.add_argument("energy", type=float, help="incident energy in keV")
    parser.add_argument("thickness", type=float, help="target thickness in angstrom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument("--primaries", type=int, default=16)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--inelastic-model", choices=("shell-soft-hard", "continuous"), default="shell-soft-hard"
    )
    parser.add_argument("--band", type=float, nargs=2, metavar=("LO_EV", "HI_EV"))
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--capacity", type=int, default=4096)
    args = parser.parse_args()
    if min(args.reps, args.primaries) < 1 or args.warmup < 0:
        parser.error("reps and primaries must be positive, warmup nonnegative")
    fixture = _fixture(args)
    run = {"plain": plain, "enabled": enabled, "capture": capture}[args.command]
    record = {"command": args.command, "metadata": fixture["metadata"], **run(args, fixture)}
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    if args.command == "capture":
        from pyrite.perf.gpu_capture.report import RECORD_ENV

        if capture_record := os.environ.get(RECORD_ENV):
            capture_facts = {"phases": record["summary"], "dispatch": record["kernels"]}
            Path(capture_record).write_text(json.dumps(capture_facts, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k not in ("phases", "metadata")}))


if __name__ == "__main__":
    main()
