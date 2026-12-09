"""Compare guarded mixed BremsLib variants on the same frozen trajectory.

Requires the FP64 CuPy scoring route. Transport and geometry are unchanged.
The reference uses production launch geometry unless --matched-geometry is
requested. Followup trials sweep depth admission, row tiles and band control.
``--phase compound`` (#1891) pairs each shared-escape compound arm with its own
control route (all-FP64 or ``auto``), records the arm's first (cold) call
separately, and its ``*_probe`` arms attribute the shared factor's cost.
The geometry phase (#1892) pairs each escape-specialized arm with the same
flags on the general kernel, with live ordered reflection selection when
eligible.
The ``dielectric`` and ``compound-preparation`` phases (#1888) compare
trial-only changes with current production auto flags, with an independent
all-FP64 numerical anchor. Band reports retain primary-level RSE and VOV.
"""

import argparse
import json
import os
import runpy
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
ARMS = {
    "cells": {"mixed_cells": True},
    "attenuation": {"mixed_attenuation": True},
    "both": {"mixed_cells": True, "mixed_attenuation": True},
}

P0_ARMS = {
    "p0_control": {"p0_control": True},
    "p0_depth": {"p0_attenuation": True},
    "p0_inv_t": {"p0_inv_t": True},
}
# The FP32 DDCS arms (p0_storage, p0_chain, p0_all) were removed in #1635. Since
# #1633 the reciprocal production route includes incident reciprocals, so
# p0_inv_t matches p0_control unless the trial passes reciprocal=False.


_DEPTH_INV = {"p0_attenuation": True, "p0_inv_t": True}
FOLLOWUP_ARMS = {
    "p0_depth_inv": _DEPTH_INV,
    **{f"depth_{depth}": {**_DEPTH_INV, "p0_depth_limit": depth} for depth in (8, 24, 32)},
    **{f"tile_{size}k": {**_DEPTH_INV, "row_tile": size * 1024} for size in (8, 16, 32)},
}
BAND_CONTROL_ARMS = {
    "p0_control": P0_ARMS["p0_control"],
    "p0_control_restrict": {"p0_control": True, "p0_restrict": True},
    "p0_depth_inv": _DEPTH_INV,
    "p0_depth_inv_restrict": {**_DEPTH_INV, "p0_restrict": True},
    **{f"control_t{threads}": {"p0_control": True, "threads": threads} for threads in (64, 256)},
    **{f"control_c{chunks}": {"p0_control": True, "band_chunks": chunks} for chunks in (4, 16)},
}
# #1892 escape geometry: the reference drops only escape_specialization.
GEOMETRY_ARMS = {
    # Production-default trial flags on the #1890/#1891 stack: ``auto`` is
    # depth-32 attenuation with prepared slope coefficients; both modes score
    # 2-4 element compositions on the shared_each compound kernel.
    "prod_fp64_escape": {"compound": "shared_each", "escape_specialization": True},
    "prod_auto_escape": {
        "p0_attenuation": True, "p0_depth_limit": 32, "p0_coefficients": "slope",
        "compound": "shared_each", "escape_specialization": True,
    },
}  # fmt: skip
# #1625 profiling matrix; the reference is the original FP64 scorer.
PROFILE_ARMS = {
    "p0_control": P0_ARMS["p0_control"],
    "p0_inv_t": P0_ARMS["p0_inv_t"],
    "depth_32": FOLLOWUP_ARMS["depth_32"],
}
# #1891 compound shared escape: each arm names its own control (``_control``);
# ``_probe`` arms drop the shared factor to attribute its cost (not physical).
_AUTO = {"p0_attenuation": True, "p0_inv_t": True, "p0_depth_limit": 32}
COMPOUND_ARMS = {
    "fp64_shared": {"compound": "shared", "_control": {}},
    "fp64_each": {"compound": "shared_each", "_control": {}},
    "fp64_generic": {"compound": "generic", "_control": {}},
    "fp64_split": {"compound": "split", "_control": {}},
    "fp64_factor_probe": {"compound": "split_nofactor", "_control": {"compound": "split"},
                          "_probe": True},
    "fp64_shared_probe": {"compound": "shared_nofactor", "_control": {"compound": "shared"},
                          "_probe": True},
    "auto_shared": {**_AUTO, "compound": "shared", "_control": _AUTO},
    "auto_each": {**_AUTO, "compound": "shared_each", "_control": _AUTO},
    "auto_split": {**_AUTO, "compound": "split", "_control": _AUTO},
    "auto_factor_probe": {**_AUTO, "compound": "split_nofactor",
                          "_control": {**_AUTO, "compound": "split"}, "_probe": True},
}  # fmt: skip
# #1890: prepared incident-blended coefficients. ``coefficients`` times them
# against the production ``auto`` route; ``coefficients-fp64`` isolates their
# rounding against the all-FP64 P0 kernel.
_AUTO_P0 = {"p0_attenuation": True, "p0_depth_limit": 32}
COEFFICIENT_ARMS = {
    f"auto_{mode}": {**_AUTO_P0, "p0_coefficients": mode} for mode in ("node", "slope")
}
COEFFICIENT_FP64_ARMS = {
    f"fp64_{mode}": {"p0_control": True, "p0_coefficients": mode} for mode in ("node", "slope")
}
REFERENCES = {"coefficients": _AUTO_P0, "coefficients-fp64": P0_ARMS["p0_control"]}
_PRODUCTION_AUTO = {
    **GEOMETRY_ARMS["prod_auto_escape"],
}
_PRODUCTION_FP64 = GEOMETRY_ARMS["prod_fp64_escape"]
DIELECTRIC_ARMS = {
    "auto_dielectric": {
        **_PRODUCTION_AUTO,
        "p0_dielectric": True,
        "_control": _PRODUCTION_AUTO,
    },
}
COMPOUND_PREPARATION_ARMS = {
    "auto_compound_slopes": {
        **_PRODUCTION_AUTO,
        "compound_coefficients": True,
        "_control": _PRODUCTION_AUTO,
        "_rtol": 1e-12,
    },
    "auto_compound_slopes_dielectric": {
        **_PRODUCTION_AUTO,
        "compound_coefficients": True,
        "p0_dielectric": True,
        "_control": _PRODUCTION_AUTO,
    },
}
KINEMATIC_ARMS = {
    "auto_kinematic": {
        **_PRODUCTION_AUTO,
        "p0_kinematic_skip": True,
        "_control": _PRODUCTION_AUTO,
        "_bitwise": True,
    },
}
_REMAINING_PHASES = ("dielectric", "compound-preparation", "kinematic")
PHASES = {
    "first": ARMS,
    "profile": PROFILE_ARMS,
    "p0": P0_ARMS,
    "followup": FOLLOWUP_ARMS,
    "band-control": BAND_CONTROL_ARMS,
    "compound": COMPOUND_ARMS,
    "coefficients": COEFFICIENT_ARMS,
    "coefficients-fp64": COEFFICIENT_FP64_ARMS,
    "geometry": GEOMETRY_ARMS,
    "dielectric": DIELECTRIC_ARMS,
    "compound-preparation": COMPOUND_PREPARATION_ARMS,
    "kinematic": KINEMATIC_ARMS,
    "all": {**ARMS, **P0_ARMS, **FOLLOWUP_ARMS},
}


def _reference_flags(flags, matched, phase=None):
    if flags.get("escape_specialization"):
        return {key: value for key, value in flags.items() if key != "escape_specialization"}
    keys = ("row_tile", "threads", "node_split", "band_chunks")
    base = dict(REFERENCES.get(phase, {}))
    return {**base, **{key: flags[key] for key in keys if key in flags}} if matched else base


def _executed_route(flags, audit, *, require_geometry=False):
    """Reject timings whose tiles fell back off the requested P0 kernel (#1890).

    Escape-specialized calls (#1892) must also leave the general escape kernel.
    """
    variants = audit.get("p0_kernel_variants", {})
    if flags.get("p0_kinematic_skip") and (
        not variants
        or not all(key.endswith(":kinematic") for key in variants)
        or sum(variants.values()) != audit["spectrum_launches"]
    ):
        raise RuntimeError("kinematic trial did not score all tiles on the candidate kernel")
    geometry = audit.get("escape_geometry", {})
    if flags.get("p0_dielectric") and (
        not audit.get("p0_dielectric_launches") or not audit.get("p0_attenuation_nodes")
    ):
        raise RuntimeError("dielectric trial has no qualified shallow-node launches")
    if flags.get("compound_coefficients") and (
        not audit.get("compound_coefficient_launches") or not audit.get("compound_coefficient_rows")
    ):
        raise RuntimeError("compound coefficient trial did not execute admitted rows")
    if (
        require_geometry
        and flags.get("escape_specialization")
        and (geometry.get("general") or not geometry.get("single"))
    ):
        raise RuntimeError(f"escape specialization fell back to general: {geometry}")
    if audit.get("compound_launches"):  # #1891 compound kernel scored this call
        return {**variants, **audit.get("compound_kernel_variants", {})}
    if not any(flags.get(key) for key in ("p0_attenuation", "p0_control", "p0_inv_t")):
        return variants
    mode = flags.get("p0_coefficients", "")
    if not variants or audit.get("p0_baseline_tiles"):
        raise RuntimeError(f"P0 route fell back: {audit}")
    keys = [key.removesuffix(":kinematic").removesuffix(":dielectric") for key in variants]
    if any((key.count(":") == 6) != bool(mode) or not key.endswith(mode) for key in keys):
        raise RuntimeError(f"unexpected P0 variants {variants} for {flags}")
    return variants


def _kernel_resources(mode, audit):
    """Read compiled CUDA function attributes outside the timed region."""
    from pyrite._backend import xp
    from pyrite.montecarlo.spectrum._brem_compound_shared import _kernel as compound_kernel
    from pyrite.montecarlo.spectrum._brem_cuda_p0 import _kernel as p0_kernel
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _kernel as reference_kernel

    if xp.__name__ != "cupy" or xp.cuda.runtime.is_hip:
        return {}
    kernels = {}
    if not (audit["p0_launches"] or audit["compound_launches"]):
        for escape, launches in audit["escape_geometry"].items():
            if launches:
                kernels[f"fp64:{escape}"] = reference_kernel(
                    xp, f"fp64_{mode}", True, escape=escape
                )
    for key in audit["p0_kernel_variants"]:
        variant = key.removesuffix(":kinematic")
        name, depth, inv_t, reciprocal, restrict, escape, *coefficients = variant.removesuffix(
            ":dielectric"
        ).split(":")
        switches = (bool(int(flag)) for flag in (depth, inv_t, reciprocal, restrict))
        kernels[key] = p0_kernel(
            xp,
            name,
            *switches,
            next(iter(coefficients), ""),
            escape,
            dielectric=variant.endswith(":dielectric"),
            kinematic_skip=key.endswith(":kinematic"),
        )
    for key in audit.get("compound_kernel_variants", {}):
        name, compound, elements, depth, escape, *trials = key.split(":")
        kernels[key] = compound_kernel(
            xp,
            f"compound_{name}",
            int(elements),
            bool(int(depth)),
            compound,
            escape,
            dielectric="dielectric" in trials,
            coefficients="coefficients" in trials,
        )
    result = {}
    for name, kernel in kernels.items():
        try:
            result[name] = {key: int(value) for key, value in kernel.attributes.items()}
        except (AttributeError, RuntimeError, ValueError) as error:
            result[name] = {"error": str(error)}
    return result


#: Device phases recorded per paired score with ``--phase-ms`` (#1890).
TIMED_PHASES = (
    "brems.fused_score",
    "brems.fused_kernel",
    "brems.row_tile",
    "brems.row_tile.angular_gather",
    "brems.p0.prepare_coefficients",
    "brems.p0.kinematic_ceilings",
    "brems.compound.prepare_coefficients",
)


def _primary_statistics(values):
    """Use the production statistics on complete primary scores, outside timing."""
    from pyrite.montecarlo.runner.adaptive import RunningMoments

    moments = RunningMoments()
    moments.add_block(values)
    return {
        "histories": moments.n,
        "mean": moments.mean,
        "variance": moments.m2 / (moments.n - 1) if moments.n > 1 else None,
        "rse": moments.relative_se(),
        "vov": moments.variance_of_variance(),
        "ess": moments.effective_sample_size(),
        "maximum_share": moments.max_share(),
        "largest_primary": int(np.argmax(values)),
    }


def _phase_scored(score_once, fixture, scope):
    """Score once inside device phase timing; GPU ms per :data:`TIMED_PHASES`.

    Event timing adds the same instrumentation to both arms of a pair. The
    wall ``seconds`` then include it, so use them only with ``--phase-ms`` off.
    """
    import os

    from pyrite import _gpu_phases as gp

    os.environ[gp.PHASES_ENV] = "1"
    gp.refresh_from_environment()
    with gp.phase_timing(capacity=8192) as recorder:
        values, stats = score_once(fixture, scope)
        summary = gp.PhaseRecorder.summary(recorder.resolve())
    phases = summary["phases"]
    stats["phase_gpu_ms"] = {
        name: phases[name]["gpu_ms"] for name in TIMED_PHASES if name in phases
    }
    return values, stats


def run(args):
    import psutil

    from pyrite.montecarlo.spectrum._brem_fp64_fused import (
        continuum_scoring_provenance,
        fp64_fused_observe,
        fp64_fused_trial,
    )

    prepare = runpy.run_path(str(HERE / "fp64_launch_geometry_1575.py"))["prepare"]
    helpers = runpy.run_path(str(HERE / "score_qualification_1567_1568.py"))
    fixture = prepare(
        args, revision=os.environ.get("CODE_SHA"), live_selection=args.phase == "geometry"
    )
    device_memory = fixture["memory"]
    process = psutil.Process()
    fixture["memory"] = lambda: {**device_memory(), "host_rss_bytes": process.memory_info().rss}
    score_once, errors = helpers["score_once"], helpers["errors"]
    counter = "band_launches" if args.mode == "band" else "spectrum_launches"

    def score(flags):
        if args.phase_ms:
            values, stats = _phase_scored(
                score_once, fixture, fp64_fused_trial(min_cells=0, **flags)
            )
        else:
            values, stats = score_once(fixture, fp64_fused_trial(min_cells=0, **flags))
        if not stats["audit"][counter]:
            raise RuntimeError(f"fused scorer not reached: {stats['audit']}")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise RuntimeError("invalid score vector")
        if args.phase in _REMAINING_PHASES and not np.any(values > 0):
            raise RuntimeError("remaining-item screens require nonzero scored output")
        return values, stats

    def compare(ref, got):
        result = errors(ref, got)
        if args.mode == "spectrum":
            result = helpers["spectrum_errors"](
                ref, got, fixture["energy_eV"], fixture["weights"], {}, {}
            )
        support = ref != 0
        result["max_rel_nonzero"] = float(
            np.max(np.abs(got[support] - ref[support]) / ref[support], initial=0.0)
        )
        # Strict pointwise screen, including faint nonzero bins / primaries.
        result["allclose_1e_5"] = bool(np.allclose(ref, got, rtol=1e-5, atol=0))
        nonzero = ref != 0
        result["max_relative_nonzero"] = (
            float(np.max(np.abs(got - ref)[nonzero] / np.abs(ref[nonzero])))
            if nonzero.any()
            else None
        )
        result["zero_support_equal"] = bool(np.array_equal(ref == 0, got == 0))
        result["bitwise_equal"] = bool(np.array_equal(ref, got))
        result["allclose_1e_12"] = bool(np.allclose(ref, got, rtol=1e-12, atol=0))
        if args.mode == "band":
            result["reference_primary_statistics"] = _primary_statistics(ref)
            result["candidate_primary_statistics"] = _primary_statistics(got)
        return result

    _, cold = score({})  # compile/warm reference
    report: dict[str, Any] = {
        "metadata": fixture["metadata"],
        "reference_cold_seconds": cold["seconds"],
    }
    report["arms"] = {}
    anchor = None
    if args.phase in _REMAINING_PHASES:
        anchor, anchor_stats = score(_PRODUCTION_FP64)
        report["fp64_anchor_flags"] = _PRODUCTION_FP64
        report["fp64_anchor_audit"] = anchor_stats["audit"]
        automatic, automatic_stats = score_once(fixture, fp64_fused_observe())
        report["automatic_policy"] = continuum_scoring_provenance()
        report["automatic_dispatch_audit"] = automatic_stats["audit"]
        report["automatic_fusion_executed"] = bool(automatic_stats["audit"][counter])
        report["automatic_fp64_errors"] = compare(anchor, automatic)
        report["timing_scope"] = (
            "Forced fused scoring on fixed histories, including preparation and reductions. "
            "Automatic dispatch is checked separately; reliable-precision stopping is not timed."
        )
    arms = PHASES[args.phase]
    if args.arms:
        arms = {name: arms[name] for name in args.arms}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, arm in arms.items():
        flags = {key: value for key, value in arm.items() if not key.startswith("_")}
        ref_flags = arm.get("_control")
        if ref_flags is None:
            ref_flags = _reference_flags(flags, args.matched_geometry, args.phase)
        ref_cold = score(ref_flags)[1]["seconds"] if ref_flags else None  # warm reference
        first, cold = score(flags)
        again, _ = score(flags)
        entry: dict[str, Any] = {
            "flags": flags,
            "cold_seconds": cold["seconds"],
            "reference_flags": ref_flags,
            "reference_cold_seconds": ref_cold,
            "replay_bitwise": bool(np.array_equal(first, again)),
            "pairs": [],
            "required_rtol": arm.get("_rtol", 1e-5),
        }
        if anchor is not None:
            entry["fp64_anchor_errors"] = compare(anchor, first)
        for rep in range(args.reps):
            if rep % 2:
                got, got_stats = score(flags)
                ref, ref_stats = score(ref_flags)
            else:
                ref, ref_stats = score(ref_flags)
                got, got_stats = score(flags)
            entry["pairs"].append(
                {
                    "order": "candidate_first" if rep % 2 else "reference_first",
                    "reference_route": _executed_route(
                        ref_flags, ref_stats["audit"], require_geometry=args.phase == "geometry"
                    ),
                    "candidate_route": _executed_route(
                        flags, got_stats["audit"], require_geometry=args.phase == "geometry"
                    ),
                    "reference_seconds": ref_stats["seconds"],
                    "candidate_seconds": got_stats["seconds"],
                    "reference_memory_after": ref_stats["memory_after"],
                    "candidate_memory_after": got_stats["memory_after"],
                    "reference_phase_gpu_ms": ref_stats.get("phase_gpu_ms"),
                    "candidate_phase_gpu_ms": got_stats.get("phase_gpu_ms"),
                    "errors": compare(ref, got),
                    "audit": got_stats["audit"],
                    "reference_audit": ref_stats["audit"],
                }
            )
        ratios = [p["reference_seconds"] / p["candidate_seconds"] for p in entry["pairs"]]
        entry["median_speedup"] = float(np.median(ratios))
        entry["speedup_min_max"] = [float(min(ratios)), float(max(ratios))]
        for which in ("reference", "candidate"):
            entry[f"{which}_median_seconds"] = float(
                np.median([p[f"{which}_seconds"] for p in entry["pairs"]])
            )
        if args.phase_ms:
            entry["median_phase_speedup"] = {
                phase: float(np.median([
                    p["reference_phase_gpu_ms"][phase] / p["candidate_phase_gpu_ms"][phase]
                    for p in entry["pairs"]
                ]))
                for phase in ("brems.fused_score", "brems.fused_kernel")
            }  # fmt: skip
            print(name, "phase speedup", entry["median_phase_speedup"], flush=True)
        audit = entry["pairs"][-1]["audit"]
        if args.kernel_resources:
            entry["kernel_resources"] = _kernel_resources(args.mode, audit)
            entry["reference_kernel_resources"] = _kernel_resources(
                args.mode, entry["pairs"][-1]["reference_audit"]
            )
        report["arms"][name] = entry
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        accuracy = "allclose_1e_12" if entry["required_rtol"] == 1e-12 else "allclose_1e_5"
        if arm.get("_bitwise"):
            accuracy = "bitwise_equal"
        passed = arm.get("_probe", False) or all(
            p["errors"][accuracy] and p["errors"]["zero_support_equal"] for p in entry["pairs"]
        )
        if anchor is not None:
            passed = (
                passed
                and entry["replay_bitwise"]
                and all(
                    entry["fp64_anchor_errors"][key]
                    for key in ("allclose_1e_5", "zero_support_equal")
                )
            )
        entry["numerical_screen_passed"] = passed
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, entry["median_speedup"], "replay", entry["replay_bitwise"],
              "accuracy", passed, "P0 launches", audit.get("p0_launches", 0),
              "depth nodes", audit.get("p0_attenuation_nodes", 0),
              "/", audit.get("p0_attenuation_total_nodes", 0),
              "inv_t", audit.get("p0_inv_t_launches", 0),
              "compound", audit.get("compound_launches", 0),
              "dielectric", audit.get("p0_dielectric_launches", 0),
              "compound prep", audit.get("compound_coefficient_launches", 0),
              "prepared rows", audit.get("compound_coefficient_rows", 0),
              "/", audit.get("compound_coefficient_total_rows", 0),
              audit.get("compound_refusals", {}),
              "escape", audit.get("escape_geometry"), flush=True)  # fmt: skip
    if args.phase in _REMAINING_PHASES and any(
        not entry["numerical_screen_passed"] for entry in report["arms"].values()
    ):
        raise RuntimeError(f"numerical screen failed; full report saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("spectrum", "band"))
    parser.add_argument("material")
    parser.add_argument("energy", type=float, help="incident keV")
    parser.add_argument("thickness", type=float, help="angstrom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument("--primaries", type=int, default=16)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--inelastic-model", choices=("shell-soft-hard", "continuous"), default="shell-soft-hard"
    )
    parser.add_argument("--band", type=float, nargs=2)
    parser.add_argument("--min-photon-eV", type=float, help="restrict the kinematic spectrum grid")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--phase", choices=tuple(PHASES), default="p0")
    parser.add_argument("--matched-geometry", action="store_true")
    parser.add_argument("--kernel-resources", action="store_true")
    parser.add_argument(
        "--phase-ms", action="store_true", help="record paired device phase times (#1890)"
    )
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    if min(args.reps, args.primaries) < 1:
        parser.error("reps and primaries must be positive")
    if args.phase == "band-control" and args.mode != "band":
        parser.error("band-control requires band mode")
    if args.phase == "kinematic" and args.mode != "spectrum":
        parser.error("kinematic requires spectrum mode")
    if args.min_photon_eV is not None and (
        args.phase != "kinematic" or not 0 < args.min_photon_eV < args.energy * 1000
    ):
        parser.error("--min-photon-eV requires a kinematic phase and a value below incident energy")
    available = PHASES[args.phase]
    if args.arms and any(name not in available for name in args.arms):
        parser.error(f"arms for phase {args.phase}: {', '.join(available)}")
    run(args)


if __name__ == "__main__":
    main()
