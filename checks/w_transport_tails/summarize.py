"""Summarize frozen #1040 primary observables and narrow-cone pilot precision."""

import argparse
import json
from pathlib import Path

import numpy as np

from pyrite._util.hashing import file_sha256


def moments(values):
    return {
        "mean": np.mean(values, axis=0).tolist(),
        "standard_error": (np.std(values, axis=0, ddof=1) / np.sqrt(len(values))).tolist(),
    }


def occupancy(ids, lengths, mask, histories):
    per_primary = np.bincount(ids[mask], weights=lengths[mask], minlength=histories)
    hit = int(np.count_nonzero(per_primary))
    result = moments(per_primary)
    result["occupied_primaries"] = hit
    if hit == 0:
        result["zero_hit_probability_upper_95"] = float(-np.expm1(np.log(0.05) / histories))
    return result


def summarize(path):
    with np.load(path, allow_pickle=False) as data:
        histories = int(data["incident_primaries"])
        codes = data["terminal_code"]
        polar = data["terminal_polar_deg"][codes != 7]
        exit_keV = data["terminal_keV"][codes != 7]
        ids = data["occupation_primary"]
        lengths = data["occupation_um"]
        _, _, _, cone = np.unravel_index(data["occupation_cell"], data["occupation_shape"])
        edges = data["cone_separation_edges_deg"]
        path_um = data["primary_path_um"]
        closed = np.bincount(ids, weights=lengths, minlength=histories)
        if not np.allclose(closed, path_um, rtol=1e-10, atol=1e-10):
            raise ValueError(f"occupation does not close to primary path length in {path}")
        turns = data["hard_turn_deg"]
        return {
            "histories": histories,
            "sha256": file_sha256(path),
            "raw_sha256": json.loads(str(data["raw_sha256"])),
            "terminal_counts": {
                name: int(np.count_nonzero(codes == code))
                for code, name in enumerate(("entrance", "downstream", "side", "cutoff"), 4)
            },
            "exit_polar_deg_quantiles_10_50_90_99": (
                np.quantile(polar, [0.1, 0.5, 0.9, 0.99]).tolist() if polar.size else None
            ),
            "exit_keV_quantiles_10_50_90": (
                np.quantile(exit_keV, [0.1, 0.5, 0.9]).tolist() if exit_keV.size else None
            ),
            "primary_path_um": moments(path_um),
            "loss_by_depth_keV": moments(data["primary_loss_by_depth_keV"]),
            "cone_track_um": {
                str(angle): occupancy(ids, lengths, edges[cone + 1] <= angle, histories)
                for angle in (1, 2, 5)
            },
            "hard_debits": len(turns),
            "hard_turn_max_deg": float(np.max(turns, initial=0)),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    if len({p.stem for p in args.shards}) != len(args.shards):
        parser.error("each shard must have a distinct label")
    result = {p.stem: summarize(p) for p in sorted(args.shards)}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
