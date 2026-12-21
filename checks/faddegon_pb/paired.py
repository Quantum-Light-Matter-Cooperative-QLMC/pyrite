"""Reduce one complete tagged Faddegon air-removal pair (#1042)."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from pyrite._util.hashing import file_sha256

HERE = Path(__file__).parent
ARMS = ("baseline", "vacuum")
BATCHES = 8192
PRIMARIES = 8 * BATCHES
OMEGA = 2 * math.pi * (math.cos(math.radians(3.5)) - math.cos(math.radians(4.5)))


def collect(root, first_batch):
    """Require both production arrays and the original per-arm table pins."""
    result = {"first_batch": first_batch}
    with np.load(HERE / "layers-24586-24588-24590.npz") as tagged:
        result["layers"] = tagged["layers"]
    for arm, job in zip(ARMS, (24113, 24252), strict=True):
        with np.load(HERE / f"cylinder-{job}.npz") as reference:
            settings = json.loads(reference["settings"][0])
            edges, rings = reference["edges_MeV"], reference["rings"]
        crossings, entries, hashes = [], [], []
        for i in range(128):
            path = root / arm / f"cylinder-{i}.npz"
            start = first_batch + 64 * i
            with np.load(path) as data:
                actual = json.loads(str(data["settings"]))
                actual["output"] = Path(actual["output"]).name
                if actual != settings | dict(first_batch=start, output=path.name, tag_layers=True):
                    raise ValueError(f"{path}: settings or table pins differ")
                np.testing.assert_array_equal(data["rings"], rings)
                np.testing.assert_array_equal(data["edges_MeV"], edges)
                np.testing.assert_array_equal(data["layers"], result["layers"])
                hits, rows = data["crossings"], data["entries"]
                primary, ring, energy, layer = hits[:, :4].T
                for ids, low, high in (
                    (primary, 0, 512),
                    (ring, 0, len(rings)),
                    (layer, 0, 6),
                    (rows[:, 0], start, start + 64),
                ):
                    if not np.all((ids >= low) & (ids < high) & (ids == np.floor(ids))):
                        raise ValueError(f"{path}: invalid event index")
                bins = np.searchsorted(edges, energy * 1e-6, side="right") - 1
                if np.any((bins < 0) | (bins >= len(edges) - 1)):
                    raise ValueError(f"{path}: crossing outside energy grid")
                counts = np.zeros((len(rings), 512, len(edges) - 1), dtype=int)
                np.add.at(counts, (ring.astype(int), primary.astype(int), bins), 1)
                np.testing.assert_array_equal(counts, data["counts"])
                hits[:, 0] += 512 * i
                crossings.append(hits)
                entries.append(rows)
                hashes.append(file_sha256(path))
        result[arm + "_crossings"] = np.concatenate(crossings)
        result[arm + "_entries"] = np.concatenate(entries)
        result[arm + "_shard_sha256"] = np.array(hashes)
    return result


def summarize(data):
    """Use signed primary differences for photons and paired batch deletes for entries."""
    samples = {"band": [], "band_Pb": [], "integrated": []}
    means, deletes = [], []
    for arm in ARMS:
        if len(np.unique(data[arm + "_shard_sha256"])) != 128:
            raise ValueError(f"{arm}: need 128 distinct production shards")
        primary, ring, energy, layer, _, _ = data[arm + "_crossings"].T
        band = (ring == 0) & (energy >= 760000) & (energy < 1780000)
        for name, mask in (
            ("band", band),
            ("band_Pb", band & (layer == 5)),
            ("integrated", ring == 0),
        ):
            samples[name].append(np.bincount(primary[mask].astype(int), minlength=PRIMARIES))

        rows = data[arm + "_entries"]
        batch = rows[:, 0].astype(int) - int(data.get("first_batch", 1152))
        if np.any((batch < 0) | (batch >= BATCHES)):
            raise ValueError(f"{arm}: charged entries outside launch schedule")
        angles = np.degrees(np.arccos(rows[:, 3]))
        means.append(float(angles.mean()))
        sums = np.bincount(batch, weights=angles, minlength=BATCHES)
        sizes = np.bincount(batch, minlength=BATCHES)
        deletes.append((angles.sum() - sums) / (angles.size - sizes))

    report = {}
    for name, (air, vacuum) in samples.items():
        delta = (vacuum - air) / OMEGA
        report[name] = dict(
            counts=[int(air.sum()), int(vacuum.sum())],
            change=float(delta.mean()),
            se=float(delta.std(ddof=1) / math.sqrt(PRIMARIES)),
        )
    report["entry_angle_deg"] = dict(
        means=means,
        change=means[1] - means[0],
        se=float((deletes[1] - deletes[0]).std() * math.sqrt(BATCHES - 1)),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--collect", type=Path, help="Root with baseline/ and vacuum/ repeat shards"
    )
    args = parser.parse_args()
    if args.collect:
        pair = collect(args.collect, 40000)
        with args.archive.open("xb") as stream:
            np.savez_compressed(stream, **pair)
    with np.load(args.archive) as archive:
        print(json.dumps(summarize(archive), indent=2, allow_nan=False))
