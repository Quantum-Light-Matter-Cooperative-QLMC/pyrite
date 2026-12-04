"""Size issue #1601 runs from the absorbing-cone pilot records."""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OBSERVABLE = "cone_escape_photons_ge10kev"
TAIL_MIN_HISTORIES = 50_000


def forecast(pilot, target, margin):
    score = pilot["observables"][OBSERVABLE]
    n = pilot["histories"]
    seconds = pilot["timings_s"]["warm_request"]
    mean, rse = score["mean"], score["rse"]
    planned = (
        max(2, math.ceil(n * margin * (rse / target) ** 2))
        if mean > 0 and rse is not None and math.isfinite(rse) and rse > 0
        else None
    )
    return {
        "pilot_histories": n,
        "pilot_mean": mean,
        "pilot_rse": rse,
        "pilot_warm_s": seconds,
        "pilot_scores_sha256": pilot["raw_scores_sha256"],
        "histories": planned,
        "predicted_warm_s": None if planned is None else planned * seconds / n,
    }


def make_plan(pilots, spec, margin):
    cone = spec["absorbing_cone"]
    target = cone["target_rse"]
    runs = []
    for scene in spec["scenes"]:
        scene_id = scene["id"]
        arms = {}
        for suffix, engine in (("g4", "geant4"), ("pyrite", "pyrite-cuda")):
            path = pilots / f"{scene_id}-{suffix}-absorbing.json"
            record = json.loads(path.read_text())
            if (
                record["scene"] != scene
                or record["engine"] != engine
                or record["tally"] != "absorbing"
                or record["cone"] != cone
                or record.get("purpose") != "accuracy-only"
            ):
                raise ValueError(f"{path}: expected a matched absorbing-cone pilot")
            if engine == "geant4" and (record["threads"], record["elastic"]) != (28, "ss"):
                raise ValueError(f"{path}: expected Geant4 SS on 28 threads")
            arms[engine] = forecast(record, target, margin)
            arms[engine]["pilot_seed"] = record["seed"]
            if engine == "pyrite-cuda":
                arms[engine]["pilot_angular_orders"] = sorted(
                    set(record["cone_scoring"]["adaptive_orders"])
                )
        geant4, pyrite = arms["geant4"], arms["pyrite-cuda"]
        gm, pm = geant4["pilot_mean"], pyrite["pilot_mean"]
        combined_se = math.hypot(gm * (geant4["pilot_rse"] or 0), pm * (pyrite["pilot_rse"] or 0))
        runs.append(
            {
                "scene": scene_id,
                "arms": arms,
                "pilot_difference_over_combined_se": (
                    (pm - gm) / combined_se if gm > 0 and pm > 0 and combined_se else None
                ),
            }
        )
    seeds = spec["precision"]["equivalence"]["amendment_v3"]["held_out_seeds"]
    if any(arm["pilot_seed"] in seeds for run in runs for arm in run["arms"].values()):
        raise ValueError("pilot and held-out seeds overlap")
    return {
        "schema": "pyrite.geant4-performance.absorbing-plan.v1",
        "cone": cone,
        "observable": OBSERVABLE,
        "variance_margin": margin,
        "held_out_seeds": seeds,
        "minimum_accuracy_only_histories": TAIL_MIN_HISTORIES,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilots", type=Path)
    parser.add_argument("--variance-margin", type=float, default=1.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.variance_margin) or args.variance_margin < 1:
        parser.error("--variance-margin must be finite and at least 1")
    spec = json.loads((HERE / "scenes.json").read_text())
    spec["absorbing_cone"] = json.loads((HERE / "absorbing-cone.json").read_text())
    plan = make_plan(args.pilots, spec, args.variance_margin)
    args.output.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
