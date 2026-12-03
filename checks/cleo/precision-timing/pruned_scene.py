"""Time any CLEO Figure 2 scene to 2% RSE on the escaping >=10 keV BremsLib yield.

Same observable, block size, pilot sizing and seeds as ``precision_score.py``;
the scene comes from ``checks/geant4_performance/scenes.json`` and pruning can be
disabled to give a same-route reference. A stage whose predicted wall time exceeds
the budget is recorded as ``over-budget`` instead of being run.
"""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
from precision_score import (
    MIN_BLOCKS,
    PILOT_BLOCKS,
    PILOT_SE_SAFETY,
    PILOT_SEED,
    REPEATS,
    RETRY_REPEATS,
    TARGET_RSE,
    measure,
)
from precision_transport import BLOCK, POLICY, make_case, request

from pyrite._backend import REAL, xp
from pyrite.validation.check_records import current_revision

SCENES = json.loads(
    (Path(__file__).resolve().parents[2] / "geant4_performance" / "scenes.json").read_text(
        encoding="utf-8"
    )
)["scenes"]
MATERIALS = {"W": "tungsten", "Si": "silicon"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=[scene["id"] for scene in SCENES])
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", choices=("pruned", "none"), default="pruned")
    parser.add_argument("--budget-s", type=float, default=7200.0)
    args = parser.parse_args()
    if xp.__name__ != "cupy" or xp.cuda.runtime.is_hip or np.dtype(REAL) != np.float64:
        raise ValueError("this benchmark requires CUDA and FP64")
    scene = next(scene for scene in SCENES if scene["id"] == args.scene)
    policy = POLICY if args.policy == "pruned" else None
    case = make_case(MATERIALS[scene["material"]], scene["energy_keV"], scene["thickness_um"])
    if case["bremsstrahlung_model"] != "bremslib":
        raise ValueError("this benchmark requires BremsLib")
    request(case, 1000104, 1, policy)
    pilot = measure(case, PILOT_SEED, PILOT_BLOCKS, policy)
    blocks = max(
        MIN_BLOCKS, ceil(PILOT_BLOCKS * (PILOT_SE_SAFETY * pilot["rse"] / TARGET_RSE) ** 2)
    )
    report = dict(
        revision=current_revision(),
        scene=args.scene,
        observable="escaping BremsLib yield >=10 keV at 90 degrees",
        target_rse=TARGET_RSE,
        block_histories=BLOCK,
        minimum_blocks=MIN_BLOCKS,
        budget_s=args.budget_s,
        warmup_histories=BLOCK,
        pilot_se_safety=PILOT_SE_SAFETY,
        pruning=args.policy,
        policy=policy.to_dict() if policy else None,
        pilot=pilot,
        first_count=blocks * BLOCK,
        stages=[],
        status="pending",
    )

    def save():
        Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    seconds_per_block = pilot["wall_s"] / PILOT_BLOCKS
    for seeds in (REPEATS, RETRY_REPEATS):
        if seconds_per_block * blocks * len(seeds) > args.budget_s:
            report["status"] = "over-budget"
            break
        stage = dict(histories=blocks * BLOCK, repeats=[])
        report["stages"].append(stage)
        for seed in seeds:
            stage["repeats"].append(measure(case, seed, blocks, policy))
            save()
        if all(row["rse"] <= TARGET_RSE for row in stage["repeats"]):
            report["status"] = "met"
            break
        report["status"] = "unmet"
        seconds_per_block = np.mean([row["wall_s"] / blocks for row in stage["repeats"]])
        blocks *= 2
    save()


if __name__ == "__main__":
    main()
