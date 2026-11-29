"""Compare independent seeds on identical physical energy windows."""

import argparse
import json
from pathlib import Path

import numpy as np


def band_integrals(path, bands):
    with np.load(path) as data:
        grid = data["E_grid"].astype(float)
        spec = data["spec"].astype(float)
    edges = np.concatenate(
        (
            [max(0.0, grid[0] - 0.5 * (grid[1] - grid[0]))],
            (grid[:-1] + grid[1:]) / 2,
            [grid[-1] + 0.5 * (grid[-1] - grid[-2])],
        )
    )
    # Integrate native bin means by overlap; no density interpolation or
    # silently treating missing spectrum outside the certified grid as zero.
    bands = np.asarray(bands, dtype=float)
    if np.min(bands) < edges[0] or np.max(bands) > edges[-1]:
        raise ValueError(f"{path}: monitor bands outside scored axis")
    cumulative = np.concatenate(([0.0], np.cumsum(spec * np.diff(edges))))
    values = np.interp(bands.reshape(-1), edges, cumulative).reshape(-1, 2)
    return np.diff(values, axis=1).ravel()


def summary(directory):
    files = sorted(directory.glob("spectral-seed-*.json"))
    if len(files) < 2:
        raise ValueError("at least two completed independent spectral seeds are required")
    first = json.loads(files[0].read_text())
    bands = [
        row["band_eV"]
        for name, row in first["adaptive_sampling"]["statistics"].items()
        if name.startswith("cxr_band_")
    ]
    if not bands:
        raise ValueError("spectral bands missing from benchmark record")
    result = {"bands_eV": bands, "arms": {}}
    seeds = [f.stem.removeprefix("spectral-seed-") for f in files]
    for arm in ("scalar", "sustained", "spectral", "fixed"):
        rows, reports = [], []
        for seed in seeds:
            base = directory / f"{arm}-seed-{seed}"
            report = json.loads(base.with_suffix(".json").read_text())
            if int(seed) != report["settings"]["seed"]:
                raise ValueError("seed provenance mismatch")
            rows.append(band_integrals(base.with_suffix(".npz"), bands))
            reports.append(report)
        rows = np.asarray(rows)
        mean = rows.mean(axis=0)
        # Relative scatter of individual run means across independent seeds.
        # The ensemble mean's relative SE is smaller by sqrt(number of seeds).
        scatter = np.divide(
            rows.std(axis=0, ddof=1), mean, out=np.full_like(mean, np.nan), where=mean > 0
        )
        result["arms"][arm] = {
            "seeds": [int(seed) for seed in seeds],
            "history_counts": [r["adaptive_sampling"]["realized_electrons"] for r in reports],
            "stop_reasons": [r["adaptive_sampling"]["stop_reason"] for r in reports],
            "wall_s": [r["wall_s"] for r in reports],
            "mean_band_yield": mean.tolist(),
            "relative_between_seed_sd": [None if not np.isfinite(x) else float(x) for x in scatter],
            "relative_ensemble_se": [
                None if not np.isfinite(x) else float(x / np.sqrt(len(seeds))) for x in scatter
            ],
            "monitor_rse_by_seed": [
                [
                    v["relative_se"]
                    for k, v in r["adaptive_sampling"]["statistics"].items()
                    if k.startswith("cxr_band_")
                ]
                for r in reports
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = summary(args.directory)
    (args.directory / "seed-summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
