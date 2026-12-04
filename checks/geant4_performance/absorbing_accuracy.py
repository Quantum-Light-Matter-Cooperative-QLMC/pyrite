"""Evaluate held-out #1601 absorbing-cone accuracy references scene by scene."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from absorbing_plan import OBSERVABLE, TAIL_MIN_HISTORIES
from analyze import mean_se, shape

HERE = Path(__file__).resolve().parent


def load_reference(path, spec, engine):
    record = json.loads(path.read_text())
    scene = next(s for s in spec["scenes"] if s["id"] == record["scene"]["id"])
    if (
        record["schema"] != "pyrite.geant4-performance.sample.v1"
        or record["scene"] != scene
        or record["engine"] != engine
        or record["tally"] != "absorbing"
        or record["cone"] != spec["absorbing_cone"]
        or record.get("purpose") != "accuracy-only"
    ):
        raise ValueError(f"{path}: expected a matched {engine} accuracy-only sample")
    pilot_seeds = {11}
    timed_seeds = spec["precision"]["equivalence"]["amendment_v3"]["held_out_seeds"]
    if record["seed"] in (*pilot_seeds, *timed_seeds):
        raise ValueError(f"{path}: pilot or timed seed reused for accuracy reference")
    if engine == "geant4" and (record["threads"], record["elastic"]) != (28, "ss"):
        raise ValueError(f"{path}: expected Geant4 SS on 28 threads")
    if engine == "pyrite-cuda" and record["estimator"] != "continuous":
        raise ValueError(f"{path}: expected continuous cone integration")
    with path.with_suffix(".npz").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != record["raw_scores_sha256"]:
            raise ValueError(f"{path}: raw score digest mismatch")
        stream.seek(0)
        with np.load(stream) as archive:
            scores = archive[OBSERVABLE]
    if (
        scores.shape != (record["histories"],)
        or scores.size < TAIL_MIN_HISTORIES
        or not np.isfinite(scores).all()
        or (scores < 0).any()
    ):
        raise ValueError(f"{path}: expected finite nonnegative scores for ≥50k primaries")
    return scene["id"], scores


def diagnose(scores):
    mean, se = mean_se(scores)
    diagnostics = shape([scores])
    slope, shift = diagnostics["tail_slope"], diagnostics["shift_over_se"]
    return {
        **diagnostics,
        "mean": mean,
        "se": se,
        "rse": se / mean if mean > 0 and se > 0 else None,
        "nonzero": int(np.count_nonzero(scores)),
        "tail_gate_passed": slope is not None
        and slope >= 3
        and shift is not None
        and abs(shift) <= 0.1,
    }


def compare_references(geant4, pyrite, spec):
    g_scene, g_scores = load_reference(geant4, spec, "geant4")
    p_scene, p_scores = load_reference(pyrite, spec, "pyrite-cuda")
    if g_scene != p_scene:
        raise ValueError(f"scene mismatch: {g_scene} vs {p_scene}")
    g, p = diagnose(g_scores), diagnose(p_scores)
    se = math.hypot(g["se"], p["se"])
    z = (p["mean"] - g["mean"]) / se if g["se"] > 0 and p["se"] > 0 else None
    return {
        "scene": g_scene,
        "observable": OBSERVABLE,
        "geant4": g,
        "pyrite": p,
        "difference_over_combined_se": z,
        "means_within_one_combined_se": z is not None and abs(z) <= 1,
        "accuracy_reference_passed": (
            z is not None and abs(z) <= 1 and g["tail_gate_passed"] and p["tail_gate_passed"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geant4", type=Path)
    parser.add_argument("pyrite", type=Path)
    args = parser.parse_args()
    spec = json.loads((HERE / "scenes.json").read_text())
    spec["absorbing_cone"] = json.loads((HERE / "absorbing-cone.json").read_text())
    print(json.dumps(compare_references(args.geant4, args.pyrite, spec), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
