"""Compare guarded mixed BremsLib variants on the same frozen trajectory.

Requires the FP64 CuPy scoring route. Transport and geometry are unchanged.
The reference uses production launch geometry unless --matched-geometry is
requested. Followup trials sweep depth admission, row tiles and band control.
"""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ARMS = {
    "cells": {"mixed_cells": True},
    "attenuation": {"mixed_attenuation": True},
    "both": {"mixed_cells": True, "mixed_attenuation": True},
}

P0_ARMS = {
    "p0_control": {"p0_control": True},
    "p0_storage": {"p0_cells": 1},
    "p0_chain": {"p0_cells": 2},
    "p0_depth": {"p0_attenuation": True},
    "p0_inv_t": {"p0_inv_t": True},
    "p0_all": {"p0_cells": 2, "p0_attenuation": True, "p0_inv_t": True},
}


_DEPTH_INV = {"p0_attenuation": True, "p0_inv_t": True}
FOLLOWUP_ARMS = {
    "p0_storage": P0_ARMS["p0_storage"],
    "p0_chain": P0_ARMS["p0_chain"],
    "p0_depth_inv": _DEPTH_INV,
    "p0_all": P0_ARMS["p0_all"],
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
# #1625 profiling matrix; the reference is the original FP64 scorer.
PROFILE_ARMS = {
    "p0_control": P0_ARMS["p0_control"],
    "p0_storage": P0_ARMS["p0_storage"],
    "p0_chain": P0_ARMS["p0_chain"],
    "p0_inv_t": P0_ARMS["p0_inv_t"],
    "depth_32": FOLLOWUP_ARMS["depth_32"],
}
PHASES = {
    "first": ARMS,
    "profile": PROFILE_ARMS,
    "p0": P0_ARMS,
    "followup": FOLLOWUP_ARMS,
    "band-control": BAND_CONTROL_ARMS,
    "all": {**ARMS, **P0_ARMS, **FOLLOWUP_ARMS},
}


def _reference_flags(flags, matched):
    keys = ("row_tile", "threads", "node_split", "band_chunks")
    return {key: flags[key] for key in keys if key in flags} if matched else {}


def _kernel_resources(mode, audit):
    """Read compiled CUDA function attributes outside the timed region."""
    from pyrite._backend import xp
    from pyrite.montecarlo.spectrum._brem_cuda_p0 import _kernel as p0_kernel
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _kernel as reference_kernel

    if xp.__name__ != "cupy" or xp.cuda.runtime.is_hip:
        return {}
    kernels = {"reference": reference_kernel(xp, f"fp64_{mode}", True)}
    for key in audit["p0_kernel_variants"]:
        name, cells, depth, inverse, reciprocal, restrict = key.split(":")
        kernels[key] = p0_kernel(
            xp,
            name,
            int(cells),
            bool(int(depth)),
            bool(int(inverse)),
            bool(int(reciprocal)),
            bool(int(restrict)),
        )
    result = {}
    for name, kernel in kernels.items():
        try:
            result[name] = {key: int(value) for key, value in kernel.attributes.items()}
        except (AttributeError, RuntimeError, ValueError) as error:
            result[name] = {"error": str(error)}
    return result


def run(args):
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_trial

    prepare = runpy.run_path(str(HERE / "fp64_launch_geometry_1575.py"))["prepare"]
    helpers = runpy.run_path(str(HERE / "score_qualification_1567_1568.py"))
    fixture = prepare(args)
    score_once, errors = helpers["score_once"], helpers["errors"]
    counter = "band_launches" if args.mode == "band" else "spectrum_launches"

    def score(flags):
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
        # Strict pointwise screen, including faint nonzero bins / primaries.
        result["allclose_1e_5"] = bool(np.allclose(ref, got, rtol=1e-5, atol=0))
        result["zero_support_equal"] = bool(np.array_equal(ref == 0, got == 0))
        return result

    score({})  # compile/warm reference
    report = {"metadata": fixture["metadata"], "arms": {}}
    arms = PHASES[args.phase]
    if args.arms:
        arms = {name: arms[name] for name in args.arms}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, flags in arms.items():
        ref_flags = _reference_flags(flags, args.matched_geometry)
        if ref_flags:
            score(ref_flags)  # warm changed reference geometry
        first, _ = score(flags)
        again, _ = score(flags)
        entry = {
            "flags": flags,
            "reference_flags": ref_flags,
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
                    "reference_seconds": ref_stats["seconds"],
                    "candidate_seconds": got_stats["seconds"],
                    "errors": compare(ref, got),
                    "audit": got_stats["audit"],
                }
            )
        entry["median_speedup"] = float(
            np.median([p["reference_seconds"] / p["candidate_seconds"] for p in entry["pairs"]])
        )
        audit = entry["pairs"][-1]["audit"]
        if args.kernel_resources:
            entry["kernel_resources"] = _kernel_resources(args.mode, audit)
        report["arms"][name] = entry
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        passed = all(
            p["errors"]["allclose_1e_5"] and p["errors"]["zero_support_equal"]
            for p in entry["pairs"]
        )
        print(name, entry["median_speedup"], "replay", entry["replay_bitwise"],
              "accuracy", passed, "P0 launches", audit.get("p0_launches", 0),
              "cells", audit.get("p0_cell_launches", 0),
              "cell rows", audit.get("p0_cell_rows", 0),
              "exception rows", audit.get("p0_exception_rows", 0),
              "depth nodes", audit.get("p0_attenuation_nodes", 0),
              "/", audit.get("p0_attenuation_total_nodes", 0),
              "inv_t", audit.get("p0_inv_t_launches", 0), flush=True)  # fmt: skip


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
    parser.add_argument("--phase", choices=tuple(PHASES), default="p0")
    parser.add_argument("--matched-geometry", action="store_true")
    parser.add_argument("--kernel-resources", action="store_true")
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    if min(args.reps, args.primaries) < 1:
        parser.error("reps and primaries must be positive")
    if args.phase == "band-control" and args.mode != "band":
        parser.error("band-control requires band mode")
    available = PHASES[args.phase]
    if args.arms and any(name not in available for name in args.arms):
        parser.error(f"arms for phase {args.phase}: {', '.join(available)}")
    run(args)


if __name__ == "__main__":
    main()
