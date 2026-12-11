"""Bound midpoint tally error for the 30 MeV single-scattering joint tail."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyrite._util.hashing import file_sha256

N_COLUMNS = 15
AXIS = np.array([np.sin(np.deg2rad(15.0)), 0.0, np.cos(np.deg2rad(15.0))])
COS_RADIUS = np.cos(np.deg2rad(1.0))
DEPTH_UM = 50.0
ENERGY_KEV = 28500.0


def bounds(rows, count):
    """Use straight-flight depth and monotone continuous energy between endpoints."""
    ids = rows[:, 0].astype(np.int64)
    length = rows[:, 1]
    zmid = rows[:, 4]
    span = np.abs(length * rows[:, 7])
    emin = np.minimum(rows[:, 8], rows[:, 9])
    emax = np.maximum(rows[:, 8], rows[:, 9])
    fraction = np.divide(
        zmid + 0.5 * span - DEPTH_UM,
        span,
        out=(zmid >= DEPTH_UM).astype(float),
        where=span > 0,
    ).clip(0, 1)
    mid = (zmid >= DEPTH_UM) & ((emin + emax) * 0.5 >= ENERGY_KEV)
    return np.stack(
        [
            np.bincount(ids, weights=length * weights, minlength=count)
            for weights in (mid, fraction * (emin >= ENERGY_KEV), fraction * (emax >= ENERGY_KEV))
        ],
        axis=-1,
    )


def shard(directory):
    archive = directory / "occupation.npz"
    manifest = (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if f"{file_sha256(archive)}  occupation.npz" not in manifest:
        raise ValueError(f"occupation digest mismatch in {directory}")
    with np.load(archive, allow_pickle=False) as data:
        count = int(data["incident_primaries"])
        index = data["occupation_cell"] % int(data["occupation_shape"][-1])
        inside = data["cone_separation_edges_deg"][index + 1] <= 1.0
        cone = np.bincount(
            data["occupation_primary"][inside],
            weights=data["occupation_um"][inside],
            minlength=count,
        )
        raw_sha = json.loads(str(data["raw_sha256"]))["track.rows"]
    if not np.any(cone):
        return np.zeros((count, 3)), False
    with TemporaryDirectory() as temp:
        raw = Path(temp) / "track.rows"
        with raw.open("xb") as stream:
            subprocess.run(
                ["zstd", "-q", "-dc", str(directory / "track.rows.zst")], check=True, stdout=stream
            )
        if file_sha256(raw) != raw_sha:
            raise ValueError(f"uncompressed transport rows differ from reduction in {directory}")
        rows = np.memmap(raw, dtype="<f8", mode="r").reshape(-1, N_COLUMNS)
        selected = rows[(rows[:, 5:8] @ AXIS > COS_RADIUS) & (rows[:, 1] > 0)]
        reconstructed = np.bincount(
            selected[:, 0].astype(np.int64), weights=selected[:, 1], minlength=count
        )
        if not np.allclose(cone, reconstructed, rtol=1e-10, atol=1e-10):
            raise ValueError(f"the cone rows disagree with the sparse occupation in {directory}")
        del rows
        return bounds(selected, count), True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("first_seed", type=int)
    parser.add_argument("blocks", type=int)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("at least one seed block required")
    seeds = list(range(args.first_seed, args.first_seed + args.blocks))
    loaded = [shard(args.directory / str(seed)) for seed in seeds]
    values = np.stack([result for result, _ in loaded])
    result = dict(
        seed_blocks=seeds,
        histories=values.shape[0] * values.shape[1],
        reopened_shards=sum(present for _, present in loaded),
        fields=["midpoint_um", "lower_um", "upper_um"],
        mean_um=values.mean(axis=(0, 1)).tolist(),
        per_seed_mean_um=values.mean(axis=1).tolist(),
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    with args.output.with_suffix(".npz").open("xb") as stream:
        np.savez_compressed(stream, primary_um=values, seeds=seeds, fields=result["fields"])


if __name__ == "__main__":
    main()
