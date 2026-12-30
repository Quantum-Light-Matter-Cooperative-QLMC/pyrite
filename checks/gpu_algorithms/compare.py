"""Paired, synchronized CuPy audit. Run only on a pinned remote GPU worker."""

import argparse
import json
import os
import platform
import resource
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from checks.cpu_algorithms.compare import WARMUPS, metrics, signature
from checks.defaults_spectral_gate_642 import device_peak_probe
from checks.gpu_algorithms import workloads
from checks.gpu_algorithms.workloads import (
    AXIAL,
    CONTINUUM,
    PROBES,
    SCENES,
    earlier_work,
    host_output,
    observed_work,
    workload,
)
from checks.thread_pipeline_integration import _digest
from pyrite._backend import BACKEND, CUPY_BACKENDS, REAL, xp
from pyrite.montecarlo.spectrum import _brem_fast_grid
from pyrite.validation.check_records import _stamped_revision, current_revision

ARMS = ("base", "trial")


def revision(root):
    # Pinned deployments can live inside another checkout. A bare
    # git rev-parse there would report the parent checkout's revision.
    if (root / ".git").exists():
        return current_revision()
    stamped = _stamped_revision(root)
    if not stamped or stamped != os.environ.get("CODE_SHA") or stamped.endswith("-dirty"):
        raise RuntimeError("Expected a clean deployment stamp matching CODE_SHA")
    return stamped


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "track", choices=("standard", "fast", "combined", "continuum", "repeatability")
    )
    parser.add_argument("cases", nargs="+", choices=SCENES + PROBES)
    parser.add_argument("--phase", default="case", choices=("case", "transport", "streamed"))
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument(
        "--rotate",
        action="store_true",
        help="Reverse the starting order every four pairs to balance eight-case pool releases",
    )
    parser.add_argument(
        "--seed-offsets",
        type=int,
        nargs="+",
        default=[0],
        help="Repeat each case with offsets from its fixture seed",
    )
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.rotate and (args.pairs % 8 or args.track == "repeatability"):
        parser.error("--rotate needs a timing comparison with a multiple of eight pairs")
    if args.seed_offsets != [0] and (
        set(args.cases) & set(PROBES) or args.track == "repeatability"
    ):
        parser.error("standalone probes and repeatability have fixed seeds")
    if set(args.cases) & set(PROBES) and (args.phase != "case" or args.track != "standard"):
        parser.error("standalone probes require standard --phase case")
    if args.phase == "transport" and args.track in ("fast", "combined"):
        parser.error("fast scoring requires a spectrum")
    if args.track == "continuum" and (
        set(args.cases) - set(CONTINUUM) or args.phase != "case" or REAL != np.float64
    ):
        parser.error("continuum requires FP64 wide or smooth cases")
    if args.track == "repeatability" and (
        args.cases != ["explicit"] or args.phase != "case" or REAL != np.float32
    ):
        parser.error("repeatability requires the explicit FP32 case")
    return args


def _spectrum_error(ref, trial, grid, field):
    error = metrics(ref[grid], ref[field], trial[field])
    passed = (
        max(error["l1"], error["over_peak"], abs(error["integral_bias"])) <= 1e-6
        and max(error["active"], error["strong"]) <= 1e-4
        and not error["negatives"]
        and not error["peak_shift_eV"]
    )
    if not passed:
        raise RuntimeError(f"Fast {field} error exceeded the audit limits: {error}")
    return error


def validate(track, outputs, digests, *, sampled_continuum=False):
    ref, trial = (outputs[arm] for arm in ARMS)
    if ref.keys() != trial.keys():
        raise RuntimeError("Result fields changed")
    changed = sorted(k for k in ref if _digest({k: ref[k]}) != _digest({k: trial[k]}))
    if track == "standard":
        if changed or digests["base"] != digests["trial"]:
            raise RuntimeError(f"Standard scientific outputs changed in {changed}")
        return dict(changed=changed)
    allowed = set() if track == "continuum" else {"spec"}
    if sampled_continuum:
        allowed.update(("brem", "brem_wide"))
    if set(changed) - allowed:
        raise RuntimeError(f"Fields outside the final spectra changed in {changed}")
    result = dict(changed=changed)
    if track != "continuum":
        result["lines"] = _spectrum_error(ref, trial, "E_grid", "spec")
    if sampled_continuum:
        if not np.array_equal(ref["brem_wide"] > 0, trial["brem_wide"] > 0):
            raise RuntimeError("Fast continuum changed spectral support")
        result["continuum"] = _spectrum_error(ref, trial, "E_grid_brem", "brem_wide")
        if "brem" in changed:
            result["resampled"] = _spectrum_error(ref, trial, "E_grid", "brem")
    if "brem" in ref:
        background = ref["spec_characteristic"] + ref["brem"]
        after = trial["spec_characteristic"] + trial["brem"]
        result["combined"] = metrics(ref["E_grid"], ref["spec"] + background, trial["spec"] + after)
    return result


def verify_route(args, name, work):
    base, trial = (work[arm] for arm in ARMS)
    if base.get("sampled_continua") or (args.track == "standard" and trial.get("sampled_continua")):
        raise RuntimeError("Unexpected continuum interpolation")
    if args.track == "continuum":
        if base.get("fast_batches") != trial.get("fast_batches"):
            raise RuntimeError("Line scoring changed during continuum comparison")
        if name == "wide-hopg":
            if trial.get("sampled_continua") or base["continuum_nodes"] != trial["continuum_nodes"]:
                raise RuntimeError("Expected dense cutoff coverage to keep full scoring")
        elif not (
            trial.get("sampled_continua") and 0 < trial["continuum_cells"] < base["continuum_cells"]
        ):
            raise RuntimeError(f"No continuum work skipped for {name}")
        return
    if name in AXIAL and not 0 < trial.get("draw_launches", 0) < base.get("draw_launches", 0):
        raise RuntimeError(f"Missing batched draws for {name}")
    if base.get("fast_batches"):
        raise RuntimeError("Fast scorer used for reference")
    if (
        args.track == "standard"
        and args.phase == "case"
        and name.startswith("wide-")
        and REAL == np.float32
        and not 0 < 2 * trial.get("continuum_searches", 0) == base.get("continuum_searches")
    ):
        raise RuntimeError(f"Expected one search per covered continuum cell for {name}")
    if (
        args.track == "standard"
        and args.phase == "transport"
        and name in ("early", "quickstart", "compound")
    ):
        # Recovering rows replaces a replay *after* measurement. Add it
        # back to test the monitor schedule independently of that saving.
        reused = trial.get("reused_histories", 0)
        scheduled = trial["histories"] + reused
        shortened = name == "quickstart" or (REAL == np.float32 and name == "early")
        if (scheduled < base["histories"]) != shortened:
            raise RuntimeError(f"Unexpected adaptive work for {name}")
        if not shortened and scheduled != base["histories"]:
            raise RuntimeError(f"Monitor launch schedule changed for {name}")
        if name == "quickstart" and not reused:
            raise RuntimeError("No retained quickstart prefix reused")
        if name == "quickstart" and not trial["monitor_brem"] < base["monitor_brem"]:
            raise RuntimeError("Expected fewer quickstart continuum observations")
    if args.track == "standard" or name in ("selection", "boundary", "explicit"):
        if trial.get("fast_batches"):
            raise RuntimeError(f"Fast scoring should be bypassed for {name}")
    elif args.phase == "case" and name in ("quickstart", "dense"):
        if not 0 < trial.get("fast_cells", 0) < trial.get("fast_full_cells", 0):
            raise RuntimeError(f"No interpolated line work for {name}")


def timed(call):
    BACKEND.synchronize()
    start = perf_counter()
    result = call()
    BACKEND.synchronize()
    elapsed = (perf_counter() - start) * 1e3
    return elapsed, host_output(result)


def metadata(args, name, seed):
    return dict(
        revision=revision(Path(workloads.__file__).resolve().parents[2]),
        job=os.environ.get("SLURM_JOB_ID"),
        backend=BACKEND.name,
        device=str(BACKEND.device),
        python=platform.python_version(),
        numpy=np.__version__,
        cupy=xp.__version__,
        runtime=xp.cuda.runtime.runtimeGetVersion(),
        real=np.dtype(REAL).name,
        transport=os.environ["PYRITE_MC_TRANSPORT_PRECISION"],
        track=args.track,
        phase=args.phase,
        case=name,
        seed=seed,
        warmups=WARMUPS,
    )


def repeatability(args, name):
    """Diagnose the existing atomic scatter without counting it as a speed result."""
    base, seed = workload(name, fast=False, phase=args.phase)
    trial, _ = workload(name, fast=True, phase=args.phase)
    calls = {"base": base, "trial": trial}
    reference = None
    samples = {arm: [] for arm in ARMS}
    for i in range(-WARMUPS, args.pairs):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            with observed_work(name) as counts:
                out = host_output(calls[arm]())
            BACKEND.synchronize()
            if not counts["window_rows"] or counts["fast_batches"]:
                raise RuntimeError("Expected explicit scatter only")
            if i < 0:
                continue
            if reference is None:
                reference = out
            change = validate("fast", {"base": reference, "trial": out}, {})
            if max(change["lines"]["over_peak"], change["lines"]["l1"]) > 1e-12:
                raise RuntimeError("Large change between explicit-window repeats")
            samples[arm].append(
                dict(signature=signature(out), windows=counts["window_rows"], **change)
            )
    return dict(**metadata(args, name, seed), samples=samples)


def _pair_order(i, rotate):
    """Give each arm both slots at each phase of the eight-case release cycle."""
    reverse = i % 2
    if rotate and i >= 0:
        reverse ^= (i // 4) % 2
    return ARMS[::-1] if reverse else ARMS


def compare(args, name, offset=0):
    base, seed = workload(
        name, fast=args.track == "continuum", phase=args.phase, seed_offset=offset
    )
    trial, _ = workload(
        name,
        fast=args.track in ("fast", "combined", "continuum"),
        phase=args.phase,
        seed_offset=offset,
    )
    calls = {"base": base, "trial": trial}
    times = {arm: [] for arm in ARMS}
    digests = {}
    outputs = {}

    def scope(arm):
        if arm == "base" and args.track in ("standard", "combined"):
            return earlier_work(name)
        if arm == "base" and args.track == "continuum":
            return patch.object(_brem_fast_grid, "try_device_spectrum", lambda *_: None)
        return nullcontext()

    for i in range(-WARMUPS, args.pairs):
        for arm in _pair_order(i, args.rotate):
            with scope(arm):
                ms, out = timed(calls[arm])
            if i == -WARMUPS:
                continue  # A cold grid reports its cache miss.
            digest = workloads.scientific_signature(out)
            if digests.setdefault(arm, digest) != digest:
                raise RuntimeError(f"Unstable {name} {arm} output at pair {i}")
            if i >= 0:
                times[arm].append(round(ms, 4))
            if i == args.pairs - 1:
                outputs[arm] = out
    work = {}
    decisions = {}
    for arm in ARMS:
        with scope(arm), observed_work(name) as counters, workloads.decision_samples() as records:
            memory = device_peak_probe(xp)(calls[arm])
        decisions[arm] = {k: _digest(v) for k, v in records.items()}
        work[arm] = {**counters, **memory}
    if decisions["base"] != decisions["trial"]:
        raise RuntimeError(f"Per-history stopping inputs changed for {name}")
    verify_route(args, name, work)
    accuracy = validate(
        args.track, outputs, digests, sampled_continuum=bool(work["trial"].get("sampled_continua"))
    )
    median = {arm: float(np.median(samples)) for arm, samples in times.items()}
    return dict(
        **metadata(args, name, seed),
        seed_offset=offset,
        rotate=args.rotate,
        times_ms=times,
        median_ms=median,
        speedup=median["base"] / median["trial"],
        signatures=digests,
        decision_signatures=decisions["trial"],
        accuracy=accuracy,
        work=work,
        process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    args = arguments()
    if BACKEND.name not in CUPY_BACKENDS or BACKEND.name != os.environ.get("PYRITE_MC_BACKEND"):
        raise RuntimeError("Select and verify a CUDA or ROCm backend")
    for case in args.cases:
        for offset in args.seed_offsets:
            print("Starting", args.track, args.phase, case, offset, flush=True)
            if args.track == "repeatability":
                tag, result = "GPU_REPEAT", repeatability(args, case)
            else:
                tag, result = "GPU_AUDIT", compare(args, case, offset)
            print(tag, json.dumps(result, allow_nan=False, default=float), flush=True)


if __name__ == "__main__":
    main()
