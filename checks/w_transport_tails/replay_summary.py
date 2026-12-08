"""Reduce the four replay cells and their paired contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.w_transport_tails.replay import DETECTORS_DEG, KERNELS, PATHS
from pyrite._util.hashing import file_sha256


def estimate(values):
    values = np.asarray(values)
    return dict(
        mean=values.mean(axis=0).tolist(),
        se=(values.std(axis=0, ddof=1) / np.sqrt(len(values))).tolist(),
    )


def between(a, b):
    return dict(
        mean=(a.mean(axis=0) - b.mean(axis=0)).tolist(),
        se=np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b)).tolist(),
    )


def store(path):
    manifest = (path.parent / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if f"{file_sha256(path)}  {path.name}" not in manifest:
        raise ValueError(f"replay score digest mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        record = dict(data)
    scores = record["scores"]
    if (
        scores.ndim != 5
        or len(scores) < 2
        or scores.shape[1:] != (len(DETECTORS_DEG), len(PATHS), len(KERNELS), 6)
        or not np.all(np.isfinite(scores))
        or np.any(scores < 0)
        or not np.array_equal(record["kernels"], KERNELS)
        or not np.array_equal(record["paths"], PATHS)
        or not np.array_equal(record["detector_polar_deg"], DETECTORS_DEG)
    ):
        raise ValueError(f"invalid replay scores in {path}")
    return record


def extract(directory, label):
    return [store(directory / str(rung) / f"{label}.npz") for rung in (0, 1)]


def summarize(replay):
    dpwa, pyrite = (extract(replay, label) for label in ("dpwa", "pyrite"))
    for pair in (dpwa, pyrite):
        if pair[0]["raw_sha256"] != pair[1]["raw_sha256"] or len(pair[0]["scores"]) != len(
            pair[1]["scores"]
        ):
            raise ValueError("coarse and fine replay must score the same incident population")
    for first, second in zip(dpwa, pyrite, strict=True):
        if first["table_sha256"] != second["table_sha256"]:
            raise ValueError("both populations must use the same table on each rung")
    if any(not np.array_equal(arm["bands_MeV"], dpwa[0]["bands_MeV"]) for arm in (*dpwa, *pyrite)):
        raise ValueError("photon bands differ across replay populations or rungs")

    d0, d1 = dpwa
    p0, p1 = pyrite
    return compare(d1, p1) | {
        "table_sha256": [str(a["table_sha256"]) for a in dpwa],
        "refined_minus_coarse": {
            "dpwa": estimate(d1["scores"] - d0["scores"]),
            "pyrite": estimate(p1["scores"] - p0["scores"]),
        },
    }


def control(values):
    return {
        "scores": estimate(values),
        "geometry_short_minus_center": estimate(values[:, :, 2] - values[:, :, 1]),
        "geometry_center_minus_long": estimate(values[:, :, 1] - values[:, :, 3]),
        "bremslib_minus_sb_2bs": estimate(values[..., 0, :] - values[..., 1, :]),
    }


def compare(dpwa, pyrite):
    for key in ("table_sha256", "bands_MeV"):
        if not np.array_equal(dpwa[key], pyrite[key]):
            raise ValueError(f"mismatched replay metadata: {key}")
    d = dpwa["scores"]
    p = pyrite["scores"]
    return {
        "photon_bands_mev": dpwa["bands_MeV"].tolist(),
        "detector_polar_deg": dpwa["detector_polar_deg"].tolist(),
        "paths": dpwa["paths"].tolist(),
        "kernels": dpwa["kernels"].tolist(),
        "table_sha256": [str(dpwa["table_sha256"])],
        "histories": {"dpwa": len(d), "pyrite": len(p)},
        "dpwa": control(d),
        "pyrite": control(p),
        "transport_pyrite_minus_dpwa": between(p, d),
        "joint_bremslib_on_pyrite_minus_sb_2bs_on_dpwa": between(p[..., 0, :], d[..., 1, :]),
        "interaction": between(p[..., 0, :] - p[..., 1, :], d[..., 0, :] - d[..., 1, :]),
    }


def load_shards(directory, arm, first_seed, count):
    result = None
    records = {}
    population = []
    last_offset = 0
    for seed in range(first_seed, first_seed + count):
        path = directory / arm / str(seed) / "scores.npz"
        data = store(path)
        if result is not None and any(
            not np.array_equal(data[key], result[key]) for key in ("table_sha256", "bands_MeV")
        ):
            raise ValueError(f"replay shards used different grids: {path}")
        shard_count = len(data["scores"])
        records[seed] = {
            "raw_sha256": json.loads(str(data["raw_sha256"])),
            "primary_offset": last_offset,
            "primary_count": shard_count,
        }
        population.append(data["scores"])
        last_offset += shard_count
        result = data
    if result is None:
        raise ValueError("no scored shards")
    return result | {"scores": np.concatenate(population), "raw_sha256": json.dumps(records)}


def seed_means(record):
    shards = json.loads(str(record["raw_sha256"]))
    if len({shard["primary_count"] for shard in shards.values()}) != 1:
        raise ValueError("seed-level contrasts require equal-sized shards")
    return np.stack(
        [
            record["scores"][
                shard["primary_offset"] : shard["primary_offset"] + shard["primary_count"]
            ].mean(axis=0)
            for shard in shards.values()
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shards", nargs=2, type=int, metavar=("FIRST_SEED", "COUNT"))
    parser.add_argument(
        "--archive", type=Path, help="directory for pooled per-primary shard scores"
    )
    args = parser.parse_args()
    if args.shards is None:
        if args.archive is not None:
            parser.error("--archive requires --shards")
        report = summarize(args.replay)
    else:
        if args.shards[1] < 2:
            parser.error("at least two independent seeds are required")
        arms = {arm: load_shards(args.replay, arm, *args.shards) for arm in ("dpwa", "pyrite")}
        report = compare(**arms)
        d = seed_means(arms["dpwa"])
        p = seed_means(arms["pyrite"])
        report["seed_level_transport_pyrite_minus_dpwa"] = estimate(p - d)
        report["seed_level_joint_bremslib_on_pyrite_minus_sb_2bs_on_dpwa"] = estimate(
            p[..., 0, :] - d[..., 1, :]
        )
        if args.archive is not None:
            args.archive.mkdir(parents=True, exist_ok=False)
            for arm, data in arms.items():
                np.savez_compressed(args.archive / f"{arm}.npz", **data)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
