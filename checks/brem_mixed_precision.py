"""Compare guarded mixed BremsLib variants on the same frozen trajectory.

Requires the FP64 CuPy scoring route. Transport and geometry are unchanged.
The reference uses production launch geometry; the three experimental arms
change only the cell arithmetic, the attenuation arithmetic, or both.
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
    arms = {**ARMS, **P0_ARMS} if args.phase == "all" else (P0_ARMS if args.phase == "p0" else ARMS)
    if args.arms:
        arms = {name: arms[name] for name in args.arms}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, flags in arms.items():
        first, _ = score(flags)
        again, _ = score(flags)
        entry = {"replay_bitwise": bool(np.array_equal(first, again)), "pairs": []}
        for rep in range(args.reps):
            if rep % 2:
                got, got_stats = score(flags)
                ref, ref_stats = score({})
            else:
                ref, ref_stats = score({})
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
        report["arms"][name] = entry
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        audit = entry["pairs"][-1]["audit"]
        passed = all(
            p["errors"]["allclose_1e_5"] and p["errors"]["zero_support_equal"]
            for p in entry["pairs"]
        )
        print(name, entry["median_speedup"], "replay", entry["replay_bitwise"],
              "accuracy", passed, "P0 launches", audit.get("p0_launches", 0),
              "cells", audit.get("p0_cell_launches", 0),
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
    parser.add_argument("--phase", choices=("first", "p0", "all"), default="p0")
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    if min(args.reps, args.primaries) < 1:
        parser.error("reps and primaries must be positive")
    available = (
        {**ARMS, **P0_ARMS} if args.phase == "all" else (P0_ARMS if args.phase == "p0" else ARMS)
    )
    if args.arms and any(name not in available for name in args.arms):
        parser.error(f"arms for phase {args.phase}: {', '.join(available)}")
    run(args)


if __name__ == "__main__":
    main()
