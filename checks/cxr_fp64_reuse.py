"""Pair CXR reuse trials on frozen GPU trajectories and production reflection selection."""

import argparse
import hashlib
import json
import os
import resource
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from brem_band_profile_1567 import memory_snapshot
from cxr_absorption_rejection_1569 import stage_timers
from defaults_spectral_gate_642 import device_peak_probe
from escape_pruning_profile_1568 import prepare

ARMS = {
    "amplitude": (True, False, False),
    "span": (False, True, False),
    "hint": (False, False, True),
    "span-hint": (False, True, True),
    "amplitude-span": (True, True, False),
    "all": (True, True, True),
}
WORKLOADS = {"thick-w": ("tungsten", 1000.0, 1e7), "thin-hopg": ("hopg", 30.0, 5000.0)}


def trial_scope(arm, launches=None):
    from pyrite.montecarlo.spectrum.cxr import _fused, _line_amplitude

    amplitude, span, hint = ARMS.get(arm, (False, False, False))
    stack = ExitStack()
    stack.enter_context(patch.object(_line_amplitude, "_TRIAL_SHARED_AMPLITUDE", amplitude))
    stack.enter_context(patch.object(_fused, "_TRIAL_LOG_SPAN", span))
    stack.enter_context(patch.object(_fused, "_TRIAL_ROOT_HINT", hint))
    if launches is not None:
        kernel = _fused._kernel
        pair = _line_amplitude._cxr_amp_sq_pair_core

        def count_kernel(name, *args, **kwargs):
            if name in launches:
                launches[name] += 1
            return kernel(name, *args, **kwargs)

        def count_amplitude(*args, **kwargs):
            launches["amplitude_pair"] += 1
            return pair(*args, **kwargs)

        # Mock call histories would retain the device arrays from every block.
        stack.enter_context(patch.object(_fused, "_kernel", count_kernel))
        stack.enter_context(patch.object(_line_amplitude, "_cxr_amp_sq_pair_core", count_amplitude))
    return stack


def selection_evidence(result):
    case, record = result
    if record is None:
        raise RuntimeError("fixture did not run reflection selection")
    radiators = case.get("layer_radiators") or [case]
    hkls = [None if item is None else np.asarray(item["hkl_list"]).tolist() for item in radiators]

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=list).encode()).hexdigest()

    decisions = [
        (
            layer["cutoff_invang"],
            layer["converged"],
            [(shell["upper_invang"], shell["reflections"]) for shell in layer["shells"]],
        )
        for layer in record["radiators"]
    ]
    yields = [float(shell["yield_"]) for layer in record["radiators"] for shell in layer["shells"]]
    return {
        "selected": digest(hkls),
        "cutoff": digest(record),
        "decisions": digest(decisions),
        "shell_yields": yields,
    }


def measure(fixture, arm, *, diagnostic=False):
    from pyrite._backend import BACKEND, xp

    sync = BACKEND.synchronize
    call = fixture["select"]
    phases = {}
    launches = dict.fromkeys(
        ("amplitude_pair", "line_log_span", "line_bracket_span", "in_medium_root_hint"), 0
    )
    with ExitStack() as stack:
        stack.enter_context(trial_scope(arm, launches if diagnostic else None))
        if diagnostic:
            stack.enter_context(stage_timers(xp, phases))
        sync()
        start = perf_counter()
        result = call()
        sync()
        elapsed = perf_counter() - start
    sample = {
        "wall_s": elapsed,
        "selection": selection_evidence(result),
        "memory": fixture["memory"](),
        "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if diagnostic:
        amplitude, span, hint = ARMS.get(arm, (False, False, False))
        observed = tuple(
            bool(launches[name])
            for name in ("amplitude_pair", "line_bracket_span", "in_medium_root_hint")
        )
        if observed != (amplitude, span, hint):
            raise RuntimeError(f"{arm} ran unexpected CXR variants: {launches}")
        with trial_scope(arm):
            peak = device_peak_probe(xp)(call)
        sample.update(stage_seconds=phases, calls=launches, allocation_probe=peak)
    return sample


def run(args):
    import pyrite
    from pyrite._backend import BACKEND, xp
    from pyrite.validation.check_records import _stamped_revision

    args.material, args.energy, args.thickness = WORKLOADS[args.workload]
    if args.primaries is None:
        args.primaries = 128 if args.workload == "thick-w" else 32
    args.route, args.adaptive = "cxr-incoherent", None
    args.tilt, args.azimuth, args.seed = 10.0, 100.0, 11
    args.inelastic_model = "shell-soft-hard"
    if BACKEND.name not in ("cuda", "rocm"):
        raise RuntimeError("paired selection requires a GPU")
    checkout = Path(__file__).resolve().parents[1]
    if Path(pyrite.__file__).resolve().parents[2] != checkout:
        raise RuntimeError("the benchmark and the imported scorer must come from the same checkout")
    expected = os.environ.get("CODE_SHA")
    if expected and expected != _stamped_revision(checkout):
        raise RuntimeError("CODE_SHA does not match the pinned deployment stamp")
    output = {
        "catalog": os.environ.get("PYRITE_CATALOG"),
        "device": BACKEND.device.name,
        "cupy": xp.__version__,
        "device_runtime": xp.cuda.runtime.runtimeGetVersion(),
        "reference": args.reference,
        "before_fixture_memory": memory_snapshot(xp),
        "warmup": {},
        "pairs": {},
        "diagnostics": {},
        "summary": {},
    }

    def save():
        args.output.write_text(json.dumps(output, indent=2) + "\n")

    save()
    fixture = prepare(args, defer_selection=True)
    if expected:
        fixture["metadata"]["revision"] = expected
    output.update(metadata=fixture["metadata"], after_fixture_memory=fixture["memory"]())
    save()
    reference = output["warmup"][args.reference] = measure(fixture, args.reference)
    save()
    for arm in args.arms:
        output["warmup"][arm] = measure(fixture, arm)
        save()
        pairs = output["pairs"][arm] = []
        for rep in range(args.reps):
            order = (args.reference, arm) if rep % 2 == 0 else (arm, args.reference)
            pair = {name: measure(fixture, name) for name in order}
            for name, value in pair.items():
                actual, expected = value["selection"], reference["selection"]
                if any(actual[key] != expected[key] for key in ("selected", "decisions")):
                    raise RuntimeError(
                        f"{name} changed the selected reflections or shell decisions"
                    )
                value["cutoff_record_exact"] = actual["cutoff"] == expected["cutoff"]
                a, b = np.asarray(actual["shell_yields"]), np.asarray(expected["shell_yields"])
                np.testing.assert_array_equal(a > 0, b > 0)
                value["shell_yield_rel_l1"] = float(
                    np.abs(a - b).sum() / max(np.abs(b).sum(), np.finfo(float).tiny)
                )
            pairs.append(pair)
            save()
        ratios = [p[args.reference]["wall_s"] / p[arm]["wall_s"] for p in pairs]
        output["summary"][arm] = {
            "baseline_s": median(p[args.reference]["wall_s"] for p in pairs),
            "candidate_s": median(p[arm]["wall_s"] for p in pairs),
            "ratio_median": median(ratios),
            "ratio_range": [min(ratios), max(ratios)],
            "cutoff_record_exact": all(
                value["cutoff_record_exact"] for p in pairs for value in p.values()
            ),
            "max_shell_yield_rel_l1": max(
                value["shell_yield_rel_l1"] for p in pairs for value in p.values()
            ),
        }
        save()
        output["diagnostics"][arm] = measure(fixture, arm, diagnostic=True)
        save()
    output["diagnostics"][args.reference] = measure(fixture, args.reference, diagnostic=True)
    output["complete"] = True
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--primaries", type=int)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--reference", choices=("baseline", *ARMS), default="baseline")
    parser.add_argument(
        "--arms", nargs="+", choices=ARMS, default=["amplitude", "span", "hint", "span-hint"]
    )
    args = parser.parse_args()
    if args.reps < 1 or (args.primaries is not None and args.primaries < 1):
        parser.error("reps and primaries must be positive")
    if args.reference in args.arms:
        parser.error("--reference must differ from every candidate arm")
    run(args)


if __name__ == "__main__":
    main()
