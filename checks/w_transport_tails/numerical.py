"""Paired seed-block rare-tail transport convergence for the #1040 W geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from checks.w_transport_tails.merge import checked_shard
from pyrite._util.hashing import file_sha256

PROJECTIONS = ("cone_1deg", "cone_2deg", "cone_5deg", "cone_1deg_late_high")
CONFIDENCE = 0.95
MARGIN_FRACTION = 0.20
MIN_CHANGING_BLOCKS = 12


def project(data):
    """Lengths in µm per primary, with the missing sparse cells contributing zero."""
    count = int(data["incident_primaries"])
    ids = data["occupation_primary"]
    lengths = data["occupation_um"]
    depth, energy, _, direction = np.unravel_index(
        data["occupation_cell"], data["occupation_shape"]
    )
    cone_upper = data["cone_separation_edges_deg"][direction + 1]
    late = data["depth_edges_um"][depth] >= 50.0
    high = data["energy_edges_fraction"][energy] >= 0.95
    selectors = [cone_upper <= angle for angle in (1, 2, 5)]
    selectors.append(selectors[0] & late & high)
    return np.stack(
        [np.bincount(ids[mask], weights=lengths[mask], minlength=count) for mask in selectors],
        axis=-1,
    )


def read_ladder(directory, arms, seeds):
    result = {}
    digests = {}
    for arm in arms:
        rows = []
        digests[arm] = {}
        for seed in seeds:
            path = directory / arm / str(seed) / "occupation.npz"
            rows.append(project(checked_shard(path)))
            digests[arm][seed] = file_sha256(path)
        result[arm] = np.stack(rows)
    if len({values.shape for values in result.values()}) != 1:
        raise ValueError("paired arms must have the same seed blocks and primary counts")
    return result, digests


def contrast(a, b, margins, correction):
    """Differences are paired by event key; independent units for the CI are seeds."""
    difference = b - a
    by_seed = difference.mean(axis=1)
    n = len(by_seed)
    center = by_seed.mean(axis=0)
    se = by_seed.std(ddof=1, axis=0) / np.sqrt(n)
    estimate_radius = t.ppf(1 - (1 - CONFIDENCE) / (2 * correction), n - 1) * se
    lower = center - estimate_radius
    upper = center + estimate_radius
    occupied_a = a > 0
    occupied_b = b > 0
    gained = np.count_nonzero(~occupied_a & occupied_b, axis=(0, 1))
    lost = np.count_nonzero(occupied_a & ~occupied_b, axis=(0, 1))
    changed_blocks = np.count_nonzero(by_seed, axis=0)
    discordance_upper = float(-np.expm1(np.log(0.05) / (a.shape[0] * a.shape[1])))
    result = {}
    for i, label in enumerate(PROJECTIONS):
        if np.all(difference[..., i] == 0):
            status = "sample_identity"
        elif changed_blocks[i] < MIN_CHANGING_BLOCKS:
            status = "insufficient_changing_blocks"
        elif lower[i] > -margins[i] and upper[i] < margins[i]:
            status = "bounded_at_margin"
        else:
            status = "unresolved_at_margin"
        result[label] = dict(
            delta_um=float(center[i]),
            seed_se_um=float(se[i]),
            simultaneous_interval_um=[float(lower[i]), float(upper[i])],
            margin_um=float(margins[i]),
            changing_blocks=int(changed_blocks[i]),
            gained_hits=int(gained[i]),
            lost_hits=int(lost[i]),
            zero_discordance_upper_95=discordance_upper if gained[i] + lost[i] == 0 else None,
            status=status,
        )
    return result


def report(root, reference, arms, seeds):
    populations, digests = read_ladder(root, arms, seeds)
    with np.load(reference, allow_pickle=False) as data:
        reference_means = project(data).mean(axis=0)
    margins = reference_means * MARGIN_FRACTION
    correction = len(PROJECTIONS) * (len(arms) - 1)
    block_count, primaries_per_block, _ = populations[arms[0]].shape
    return populations, dict(
        reference_sha256=file_sha256(reference),
        seed_blocks=list(seeds),
        histories_per_arm=block_count * primaries_per_block,
        confidence=CONFIDENCE,
        simultaneous_contrasts=correction,
        minimum_changing_blocks=MIN_CHANGING_BLOCKS,
        margin_fraction=MARGIN_FRACTION,
        projections=list(PROJECTIONS),
        reference_mean_um=reference_means.tolist(),
        arms={
            name: dict(
                mean_um=values.mean(axis=(0, 1)).tolist(),
                hits=np.count_nonzero(values, axis=(0, 1)).tolist(),
            )
            for name, values in populations.items()
        },
        contrasts={
            f"{b}_minus_{a}": contrast(populations[a], populations[b], margins, correction)
            for a, b in zip(arms[:-1], arms[1:], strict=True)
        },
        occupation_sha256=digests,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("first_seed", type=int)
    parser.add_argument("blocks", type=int)
    parser.add_argument("arms", nargs="+")
    args = parser.parse_args()
    if args.blocks < 2 or len(set(args.arms)) != len(args.arms) or len(args.arms) < 2:
        parser.error("at least two seed blocks and two distinct rungs required")
    seeds = range(args.first_seed, args.first_seed + args.blocks)
    populations, result = report(args.directory, args.reference, args.arms, seeds)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with args.output.with_suffix(".npz").open("xb") as stream:
        np.savez_compressed(stream, **populations, seeds=list(seeds), projections=PROJECTIONS)


if __name__ == "__main__":
    main()
