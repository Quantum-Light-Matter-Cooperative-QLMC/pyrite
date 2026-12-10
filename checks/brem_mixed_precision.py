"""Compare guarded mixed BremsLib variants on the same frozen trajectory.

Uses the FP64 CuPy scorer by default and FP32 for the bracket phase.
The reference uses production launch geometry unless --matched-geometry is
requested. Followup trials sweep depth admission, row tiles and band control.
``--phase compound`` (#1891) pairs each shared-escape compound arm with its own
control route (all-FP64 or ``auto``), records the arm's first (cold) call
separately, and its ``*_probe`` arms attribute the shared factor's cost.
The geometry phase (#1892) pairs each escape-specialized arm with the same
flags on the general kernel, with live ordered reflection selection when
eligible. The fp32-brackets phase (#1944) pairs the legacy CuPy JIT estimators
with a shared reduced-energy search, varying only the device interpolation.
"""

import argparse
import json
import os
import runpy
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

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
    "all": {**ARMS, **P0_ARMS, **FOLLOWUP_ARMS},
}


def _reference_flags(flags, matched, phase=None):
    if flags.get("escape_specialization"):
        return {key: value for key, value in flags.items() if key != "escape_specialization"}
    keys = ("row_tile", "threads", "node_split", "band_chunks")
    base = dict(REFERENCES.get(phase, {}))
    return {**base, **{key: flags[key] for key in keys if key in flags}} if matched else base


def _executed_route(flags, audit):
    """Reject timings whose tiles fell back off the requested P0 kernel (#1890).

    Escape-specialized calls (#1892) must also leave the general escape kernel.
    """
    variants = audit.get("p0_kernel_variants", {})
    geometry = audit.get("escape_geometry", {})
    if flags.get("escape_specialization") and (
        geometry.get("general") or not geometry.get("single")
    ):
        raise RuntimeError(f"escape specialization fell back to general: {geometry}")
    if audit.get("compound_launches"):  # #1891 compound kernel scored this call
        return {**variants, **audit.get("compound_kernel_variants", {})}
    if not any(flags.get(key) for key in ("p0_attenuation", "p0_control", "p0_inv_t")):
        return variants
    mode = flags.get("p0_coefficients", "")
    if not variants or audit.get("p0_baseline_tiles"):
        raise RuntimeError(f"P0 route fell back: {audit}")
    if any((key.count(":") == 6) != bool(mode) or not key.endswith(mode) for key in variants):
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
    kernels = {"reference": reference_kernel(xp, f"fp64_{mode}", True)}
    if audit["escape_geometry"]["single"] and not (
        audit["p0_launches"] or audit["compound_launches"]
    ):
        kernels["single"] = reference_kernel(xp, f"fp64_{mode}", True, escape="single")
    for key in audit["p0_kernel_variants"]:
        name, depth, inv_t, reciprocal, restrict, escape, *coefficients = key.split(":")
        switches = (bool(int(flag)) for flag in (depth, inv_t, reciprocal, restrict))
        kernels[key] = p0_kernel(xp, name, *switches, next(iter(coefficients), ""), escape)
    for key in audit.get("compound_kernel_variants", {}):
        name, compound, elements, depth, escape = key.split(":")
        kernels[key] = compound_kernel(
            xp, f"compound_{name}", int(elements), bool(int(depth)), compound, escape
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
)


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


def _bind_jit(jit, template, *, device=False, **globals_override):
    bound = FunctionType(
        template.__code__,
        dict(template.__globals__, **globals_override),
        template.__name__,
        template.__defaults__,
        template.__closure__,
    )
    return jit.rawkernel(device=device)(bound)


def _fp32_bracket_scope():
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.spectrum import _brem_spectrum_nodes as nodes
    from pyrite.montecarlo.spectrum import brem_band_jit as band
    from pyrite.montecarlo.spectrum import brem_jit_kernel as spectrum
    from pyrite.montecarlo.spectrum.brem_jit_kernel import _bremslib_scaled_scalar

    @jit.rawkernel(device=True)
    def legacy(reduced, lower_top, upper_top, row, lower, upper, nominal, incident_mix):
        a = _bremslib_scaled_scalar(reduced, lower_top, row, lower, nominal)
        b = _bremslib_scaled_scalar(reduced, upper_top, row, upper, nominal)
        return a + incident_mix * (b - a)

    scalar = _bind_jit(
        jit, spectrum._bremslib_weighted_template, device=True, _bremslib_scaled_pair=legacy
    )
    cell = _bind_jit(jit, band._band_cell_template, device=True, _bremslib_scaled_pair=legacy)
    one_node = _bind_jit(
        jit, spectrum._bremslib_template_1e, _bremslib_or_fallback_weighted_scalar=scalar
    )

    @cache
    def multi_node(count):
        return _bind_jit(
            jit, nodes._bremslib_spectrum_template, _NODES=np.uint32(count),
            _bremslib_or_fallback_weighted_scalar=scalar,
        )  # fmt: skip

    @cache
    def band_kernel(dtype, evaluate_absorbed):
        return _bind_jit(
            jit, band._bremslib_band_template, _ACCUM_REAL=dtype,
            _EVALUATE_ABSORBED=bool(evaluate_absorbed), _band_cell_scalar=cell,
        )  # fmt: skip

    current_one, current_multi, current_band = (
        spectrum._bremslib_kernel_1e, nodes.bremslib_spectrum_kernel, band._band_kernel,
    )  # fmt: skip

    @contextmanager
    def scope(shared):
        calls = {}

        def count_launch(kernel, name):
            def launch(*args, **kwargs):
                calls[name] = calls.get(name, 0) + 1
                return kernel(*args, **kwargs)

            return launch

        one, multi, row_band = (
            (current_one, current_multi, current_band)
            if shared
            else (one_node, multi_node, band_kernel)
        )
        with (
            patch.object(spectrum, "_bremslib_kernel_1e", count_launch(one, "spectrum:1")),
            patch.object(
                nodes, "bremslib_spectrum_kernel", lambda n: count_launch(multi(n), f"spectrum:{n}")
            ),
            patch.object(
                band,
                "_band_kernel",
                lambda *args: count_launch(row_band(*args), f"band:{band.grouping_route()}"),
            ),
        ):
            yield calls

    return scope


def run_fp32_brackets(args):
    prepare = runpy.run_path(str(HERE / "fp64_launch_geometry_1575.py"))["prepare"]
    score_once = runpy.run_path(str(HERE / "score_qualification_1567_1568.py"))["score_once"]
    fixture = prepare(
        args, revision=os.environ.get("CODE_SHA"), live_selection=True, precision=np.float32
    )
    scope = _fp32_bracket_scope()
    tol = 32 * np.finfo(np.float32).eps

    def score(shared):
        values, stats = score_once(fixture, scope(shared))
        if len(stats["audit"]) != 1 or not next(iter(stats["audit"])).startswith(args.mode + ":"):
            raise RuntimeError(f"unexpected FP32 route: {stats['audit']}")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise RuntimeError("invalid score vector")
        return values, stats

    def bits(values):
        return values.view(np.uint64)

    expected, legacy_cold = score(False)
    actual, shared_cold = score(True)
    route = next(iter(shared_cold["audit"]))
    exact = not route.endswith(":atomic")

    def check(ref, got, *, replay=False):
        np.testing.assert_array_equal(ref == 0, got == 0)
        if exact and replay:
            np.testing.assert_array_equal(bits(ref), bits(got))
        else:  # CUDA's atomic primary grouping promises precision, not sum order.
            np.testing.assert_allclose(got, ref, rtol=tol, atol=0)
        return float(np.max(np.abs(got[ref > 0] / ref[ref > 0] - 1), initial=0.0))

    pairs = []
    for rep in range(args.reps):
        arms = (True, False) if rep % 2 else (False, True)
        scored = {shared: score(shared) for shared in arms}
        ref, ref_stats = scored[False]
        got, got_stats = scored[True]
        if ref_stats["audit"] != legacy_cold["audit"] or got_stats["audit"] != shared_cold["audit"]:
            raise RuntimeError(f"changed FP32 route: {ref_stats['audit']}, {got_stats['audit']}")
        if ref_stats["audit"] != got_stats["audit"]:
            raise RuntimeError(f"unmatched FP32 routes: {ref_stats['audit']}, {got_stats['audit']}")
        check(expected, ref, replay=True)
        check(actual, got, replay=True)
        relative_error = check(ref, got)
        pairs.append(
            {
                "candidate_first": bool(rep % 2),
                "legacy": ref_stats,
                "shared": got_stats,
                "bitwise_equal": bool(np.array_equal(bits(ref), bits(got))),
                "max_relative_error": relative_error,
            }
        )
    report = {
        "metadata": fixture["metadata"],
        "route": route,
        "legacy_cold_seconds": legacy_cold["seconds"],
        "shared_cold_seconds": shared_cold["seconds"],
        "median_speedup": float(
            np.median([p["legacy"]["seconds"] / p["shared"]["seconds"] for p in pairs])
        ),
        "pairs": pairs,
    }
    if args.mode == "band":
        # Include each primary, including histories with no scored rows.
        report["per_primary"] = {"legacy": expected.tolist(), "shared": actual.tolist()}
        report["moments"] = {
            name: [float(values.mean()), float(np.mean(values**2)), float(values.var())]
            for name, values in (("legacy", expected), ("shared", actual))
        }
        np.testing.assert_allclose(
            report["moments"]["legacy"], report["moments"]["shared"], rtol=2 * tol, atol=0
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("fp32-brackets", route, report["median_speedup"], flush=True)


def run(args):
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_trial

    prepare = runpy.run_path(str(HERE / "fp64_launch_geometry_1575.py"))["prepare"]
    helpers = runpy.run_path(str(HERE / "score_qualification_1567_1568.py"))
    fixture = prepare(args, live_selection=args.phase == "geometry")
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
        return result

    _, cold = score({})  # compile/warm reference
    report = {"metadata": fixture["metadata"], "reference_cold_seconds": cold["seconds"]}
    report["arms"] = {}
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
        entry = {
            "flags": flags,
            "cold_seconds": cold["seconds"],
            "reference_flags": ref_flags,
            "reference_cold_seconds": ref_cold,
            "replay_bitwise": bool(np.array_equal(first, again)),
            "pairs": [],
        }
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
                    "reference_route": _executed_route(ref_flags, ref_stats["audit"]),
                    "candidate_route": _executed_route(flags, got_stats["audit"]),
                    "reference_seconds": ref_stats["seconds"],
                    "candidate_seconds": got_stats["seconds"],
                    "reference_phase_gpu_ms": ref_stats.get("phase_gpu_ms"),
                    "candidate_phase_gpu_ms": got_stats.get("phase_gpu_ms"),
                    "errors": compare(ref, got),
                    "audit": got_stats["audit"],
                }
            )
        entry["median_speedup"] = float(
            np.median([p["reference_seconds"] / p["candidate_seconds"] for p in entry["pairs"]])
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
        report["arms"][name] = entry
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        passed = arm.get("_probe", False) or all(
            p["errors"]["allclose_1e_5"] and p["errors"]["zero_support_equal"]
            for p in entry["pairs"]
        )
        print(name, entry["median_speedup"], "replay", entry["replay_bitwise"],
              "accuracy", passed, "P0 launches", audit.get("p0_launches", 0),
              "depth nodes", audit.get("p0_attenuation_nodes", 0),
              "/", audit.get("p0_attenuation_total_nodes", 0),
              "inv_t", audit.get("p0_inv_t_launches", 0),
              "compound", audit.get("compound_launches", 0),
              audit.get("compound_refusals", {}),
              "escape", audit.get("escape_geometry"), flush=True)  # fmt: skip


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
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--phase", choices=(*PHASES, "fp32-brackets"), default="p0")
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
    if args.phase == "fp32-brackets":
        if args.arms or args.phase_ms or args.kernel_resources or args.matched_geometry:
            parser.error("fp32-brackets pairs the two matched production routes")
        run_fp32_brackets(args)
        return
    available = PHASES[args.phase]
    if args.arms and any(name not in available for name in args.arms):
        parser.error(f"arms for phase {args.phase}: {', '.join(available)}")
    run(args)


if __name__ == "__main__":
    main()
