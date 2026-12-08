"""Pool independent #1040 shards while retaining primary occupation and zeros."""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.w_transport_tails.summarize import summarize
from pyrite._util.hashing import file_sha256

GRID = (
    "depth_edges_um",
    "energy_edges_fraction",
    "beam_polar_edges_deg",
    "cone_separation_edges_deg",
    "occupation_shape",
)
PRIMARY_FIELDS = (
    "occupation_primary",
    "occupation_cell",
    "occupation_um",
    "terminal_code",
    "terminal_keV",
    "terminal_polar_deg",
    "primary_path_um",
    "primary_loss_by_depth_keV",
    "hard_debit_keV",
    "hard_turn_deg",
)


def checked_shard(path):
    with path.with_name("SHA256SUMS").open(encoding="utf-8") as stream:
        matches = [digest for digest, name in map(str.split, stream) if name == path.name]
    if len(matches) != 1 or file_sha256(path) != matches[0]:
        raise ValueError(f"occupation digest mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def merge(paths):
    payload = {key: [] for key in PRIMARY_FIELDS}
    records = {}
    histories = 0
    grid = {}
    for path in paths:
        shard = checked_shard(path)
        seed = path.parent.name
        if seed in records or not seed.isdecimal():
            raise ValueError(f"missing or repeated shard seed for {path}")
        count = int(shard["incident_primaries"])
        if count < 2 or shard["primary_path_um"].shape != (count,):
            raise ValueError(f"bad incident population in {path}")
        if grid and any(not np.array_equal(grid[key], shard[key]) for key in GRID):
            raise ValueError(f"occupation bin mismatch in {path}")
        grid = {key: shard[key] for key in GRID}
        primary = shard["occupation_primary"]
        if np.any((primary < 0) | (primary >= count)):
            raise ValueError(f"primary outside shard in {path}")
        shard["occupation_primary"] = primary + histories
        for key in PRIMARY_FIELDS:
            payload[key].append(shard[key])
        records[seed] = {
            "offset": histories,
            "count": count,
            "raw_sha256": json.loads(str(shard["raw_sha256"])),
        }
        histories += count
    if histories < 2:
        raise ValueError("no completed primary population")
    pooled = {key: np.concatenate(parts) for key, parts in payload.items()}
    # Each input records one cell length per primary. The squared weights
    # therefore include track-segment covariance before forming cell SEs.
    cells = int(np.prod(grid["occupation_shape"]))
    indices = pooled["occupation_cell"]
    lengths = pooled["occupation_um"]
    sums = np.bincount(indices, weights=lengths, minlength=cells)
    squares = np.bincount(indices, weights=lengths**2, minlength=cells)
    return (
        pooled
        | grid
        | dict(
            incident_primaries=histories,
            raw_sha256=json.dumps(records),
            joint_sum_um=sums,
            joint_sum2_um2=squares,
            joint_occupied_primaries=np.bincount(indices, minlength=cells),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--expected-shards", type=int)
    args = parser.parse_args()
    if args.expected_shards is not None and len(args.shards) != args.expected_shards:
        parser.error("missing or extra shards")
    data = merge(sorted(args.shards))
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **data)
    summary = summarize(args.output)
    with args.output.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
