"""Profile one fused BremsLib precision variant per process (#1625).

Usage (allocated CUDA GPU, FP64), on the frozen W control of #1575/#1623::

    PYRITE_FP64=1 python checks/brem_variant_profile_1625.py phases band control \
        tungsten 1000 1e7 out.json
    PYRITE_FP64=1 nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
        python checks/brem_variant_profile_1625.py capture band control tungsten 1000 1e7 out.json

Transport runs once per process (``fp64_launch_geometry_1575.prepare``). The
arm is then compared with the original FP64 scorer on the same frozen
segments (``allclose`` at rtol 1e-5 and equal zero support), and replayed
bitwise. Only the arm's scores are timed or captured; the reference runs
before the window.

* ``phases``: ``--reps`` warmed scores, each in :func:`phase_timing` with NVTX
  and device events; per-phase GPU and CPU-submit milliseconds, launch
  counts, the trial audit and compiled kernel resources.
* ``compound_*`` arms (#1891) attribute the compound kernel and its shared
  escape factor; ``*_nofactor`` probes skip the accuracy gate by design.
* ``capture``: :func:`capture_window` around ``--reps`` warmed scores,
  asserting the arm's own scoring kernel launched inside the window.

Instrumented times attribute phases only. Uninstrumented paired speedups come
from ``checks/brem_mixed_precision.py --phase profile``. Measurement record
only; it changes no production path.
"""

import argparse
import hashlib
import json
import os
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
_DEPTH32 = {"p0_attenuation": True, "p0_inv_t": True, "p0_depth_limit": 32}
_AUTO = {"p0_attenuation": True, "p0_depth_limit": 32}
#: The #1625 variants; ``original`` is the production FP64 fused scorer. The
#: FP32 DDCS arms (fp32_storage, fp32_chain) were removed in #1635; ``inv_t``
#: equals ``control`` on the reciprocal route since #1633.
ARMS = {
    "original": {},
    "control": {"p0_control": True},
    "inv_t": {"p0_inv_t": True},
    "depth32_inv": _DEPTH32,
    # #1891 compound shared escape (all-FP64 escape); ``split`` is the per-element
    # control in the same code generation and ``split_nofactor`` drops the
    # shared factor to attribute its cost (values not physical).
    "compound_shared": {"compound": "shared"},
    "compound_split": {"compound": "split"},
    "compound_split_nofactor": {"compound": "split_nofactor"},
    "compound_shared_nofactor": {"compound": "shared_nofactor"},
    # #1890: production ``auto`` route, then prepared coefficients on it.
    "auto": _AUTO,
    "auto_node": {**_AUTO, "p0_coefficients": "node"},
    "auto_slope": {**_AUTO, "p0_coefficients": "slope"},
}


def scoring_kernel(mode, arm):
    """Name of the arm's fused scoring kernel (CuPy RawKernel function name)."""
    if arm == "original":
        return f"fp64_{mode}"
    if arm.startswith("compound"):
        return f"compound_{mode}"
    return mode


def _fixture(args):
    import pyrite.validation.check_records as records

    if os.environ.get("CODE_SHA"):
        records.current_revision = lambda: os.environ["CODE_SHA"]
    return runpy.run_path(str(HERE / "fp64_launch_geometry_1575.py"))["prepare"](args)


def _digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _scorer(args, fixture):
    """Return ``score(flags) -> (values, audit)`` with the fused-route check."""
    from pyrite._backend import _to_cpu
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_trial

    counter = "band_launches" if args.mode == "band" else "spectrum_launches"

    def score(flags):
        with fp64_fused_trial(min_cells=0, **flags) as audit:
            values = fixture["score"]()
            fixture["synchronize"]()
        if not audit[counter]:
            raise RuntimeError(f"fused scorer not reached: {audit}")
        return np.asarray(_to_cpu(values), dtype=np.float64), audit

    return score


def _numerics(reference, values, replay):
    return {
        "replay_bitwise": bool(np.array_equal(values, replay)),
        "allclose_1e_5": bool(np.allclose(reference, values, rtol=1e-5, atol=0)),
        "zero_support_equal": bool(np.array_equal(reference == 0, values == 0)),
        "max_rel": float(
            np.max(np.abs(values - reference) / np.where(reference == 0, 1.0, np.abs(reference)))
        ),
        "reference_sha256": _digest(reference),
        "sha256": _digest(values),
    }


def _audit_summary(audit):
    keep = {}
    for key, value in audit.items():
        if isinstance(value, (bool, int, float, str)):
            keep[key] = value
        elif key in ("p0_kernel_variants", "compound_kernel_variants", "compound_refusals"):
            keep[key] = dict(value)
    return keep


def _verify_arm(arm, audit):
    if arm.startswith("compound"):
        if not audit.get("compound_launches"):
            raise RuntimeError(f"{arm}: compound kernel never launched: {_audit_summary(audit)}")
    elif arm != "original" and not audit.get("p0_launches"):
        raise RuntimeError(f"{arm}: P0 kernel never launched: {_audit_summary(audit)}")


def phases(args, fixture, score, flags):
    del fixture
    from pyrite import _gpu_phases as gp

    os.environ[gp.PHASES_ENV] = "1"
    gp.refresh_from_environment()
    digests, summaries = set(), []
    for _ in range(args.warmup):
        score(flags)
    for _ in range(args.reps):
        with gp.phase_timing(capacity=args.capacity) as recorder, gp.phase_arm("cand", args.arm):
            values, audit = score(flags)
            records = recorder.resolve()
            summary = gp.PhaseRecorder.summary(records)
            summary.update(dropped=recorder.dropped, launches=dict(recorder.launches))
        digests.add(_digest(values))
        summaries.append(summary)
    return {"digests": sorted(digests), "phases": summaries, "audit": _audit_summary(audit)}


def capture(args, fixture, score, flags):
    from pyrite import _gpu_phases as gp

    digests = set()
    audits = []

    def run():
        values, audit = score(flags)
        digests.add(_digest(values))
        audits.append(audit)

    report = gp.capture_window(
        run,
        reps=args.reps,
        warmup=args.warmup,
        kernels=(scoring_kernel(args.mode, args.arm),),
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
        "digests": sorted(digests),
        "summary": gp.PhaseRecorder.summary(report.records),
        "audit": _audit_summary(audits[-1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("phases", "capture"))
    parser.add_argument("mode", choices=("spectrum", "band"))
    parser.add_argument("arm", choices=tuple(ARMS))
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
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--capacity", type=int, default=8192)
    args = parser.parse_args()
    if min(args.reps, args.primaries) < 1 or args.warmup < 0:
        parser.error("reps and primaries must be positive, warmup nonnegative")
    fixture = _fixture(args)
    score = _scorer(args, fixture)
    flags = ARMS[args.arm]
    # Reference and numerics outside any timed or captured window.
    reference, _ = score({})
    values, audit = score(flags)
    replay, _ = score(flags)
    _verify_arm(args.arm, audit)
    numerics = _numerics(reference, values, replay)
    resources = runpy.run_path(str(HERE / "brem_mixed_precision.py"))["_kernel_resources"](
        args.mode, audit
    )
    run = {"phases": phases, "capture": capture}[args.command]
    result = run(args, fixture, score, flags)
    numerics["window_bitwise"] = result["digests"] == [numerics["sha256"]]
    record = {
        "command": args.command,
        "mode": args.mode,
        "arm": args.arm,
        "flags": flags,
        "kernel": scoring_kernel(args.mode, args.arm),
        "metadata": fixture["metadata"],
        "numerics": numerics,
        "kernel_resources": resources,
        **result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"arm": args.arm, "mode": args.mode, "numerics": numerics}))
    ok = numerics["replay_bitwise"] and numerics["window_bitwise"]
    if not args.arm.endswith("_nofactor"):
        ok = ok and numerics["allclose_1e_5"] and numerics["zero_support_equal"]
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
