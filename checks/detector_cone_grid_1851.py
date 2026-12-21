"""Paired monitor analysis for #1851. Pass one array directory or both #1385 roots.

    pixi run --locked python checks/detector_cone_grid_1851.py brem30-15deg-{confirm-19357,fine-19359}
    pixi run --locked python checks/detector_cone_grid_1851.py 25299

Each JSON line describes one geometry, observable and matched comparison.
Bootstrap resampling acts on seed pairs, never copies or individual rows.
Pilot budgets assume observed tails and are lower bounds for planning only.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t


def load(roots):
    groups = defaultdict(dict)
    for root in roots:
        for path in sorted(root.glob("*/*-k*.json")):
            row = json.loads(path.read_text())
            if "revision" not in row:
                settings = json.loads((path.parent / "settings.json").read_text())
                assert settings["revision"] == "beb5676f212fb1e116037acd312b7e0744722494"
                assert settings["block"] == 512 and settings["copy_capacity"] == 4096
                row.update(
                    revision=settings["revision"],
                    energy_keV=29999,
                    mm=1,
                    deg=settings["observation_angle_deg"],
                    obs="brem",
                    band_eV=settings["photon_band_eV"],
                    job=root.name.split("-")[-1],
                )
            key = (
                row["revision"],
                row["energy_keV"],
                row["mm"],
                row["deg"],
                row["obs"],
                tuple(row["band_eV"]),
                row["histories"],
            )
            arm = row["seed"], row["k"]
            if arm in groups[key]:
                raise ValueError(f"Duplicate {arm} in {path}")
            scores = np.load(path.with_name(path.stem + "-families.npy"))
            assert scores.shape == (row["histories"],) and np.isfinite(scores).all()
            assert row["wall_s"] > 0
            if "mean" in row:
                np.testing.assert_allclose(
                    [scores.mean(), scores.var(ddof=1)], [row["mean"], row["variance"]], rtol=1e-10
                )
            groups[key][arm] = row, scores
    if not groups:
        raise ValueError("No monitor receipts")
    return groups


def summarize(rows, seeds, k, draws):
    records, scores = zip(*(rows[s, k] for s in seeds), strict=True)
    x = np.stack(scores)
    times = np.array([r["wall_s"] for r in records])
    squares = (x - x.mean()) ** 2
    diag = dict(
        k=k,
        jobs=sorted({r["job"] for r in records}),
        seconds=times.sum(),
        copies=sum(r["copies"] for r in records),
        killed=sum(r["killed"] for r in records),
        mean=x.mean(),
        max_share=x.max() / x.sum() if x.sum() > 0 else None,
        vov=np.sum(squares**2) / squares.sum() ** 2 - 1 / x.size if squares.sum() > 0 else None,
        rse=x.std(ddof=1) / math.sqrt(x.size) / x.mean() if x.mean() > 0 else None,
    )
    if "resolved_policy" in records[0]:
        diag["resolved_policy"] = records[0]["resolved_policy"]
        if any(r["resolved_policy"] != diag["resolved_policy"] for r in records):
            raise ValueError(f"Inconsistent policy for {k}")
    # Center first to avoid cancellation for nearly constant family scores.
    centered = x - x.mean()
    boot_mean = centered.mean(axis=1)[draws].mean(axis=1)
    boot_var = (centered**2).mean(axis=1)[draws].mean(axis=1) - boot_mean**2
    return diag, x.mean(axis=1), x.var(ddof=1) * times.sum(), boot_var * times[draws].sum(axis=1)


def compare(rows, k, reference=0):
    seeds = sorted(s for s, w in rows if w == k and (s, reference) in rows)
    if not seeds:
        raise ValueError(f"No matched seeds for k={k}")
    m = len(seeds)
    draws = np.random.default_rng(1851).integers(m, size=(20000, m))
    a, x, cost_a, boot_a = summarize(rows, seeds, reference, draws)
    b, y, cost_b, boot_b = summarize(rows, seeds, k, draws)
    n = m * len(rows[seeds[0], k][1])
    result = dict(
        seeds=seeds,
        n_per_arm=n,
        reference=a,
        candidate=b,
        unmatched_seeds=sorted({s for s, w in rows if w in (k, reference)} - set(seeds)),
        tail_flag=bool((a["max_share"] or 0) > 0.01 or (a["vov"] or 0) > 0.1),
    )
    if min(x.mean(), y.mean(), cost_a, cost_b) <= 0:
        return dict(result, status="unresolved signal or variance")
    ratio = y.mean() / x.mean()
    result.update(yield_ratio=ratio, gain=cost_a / cost_b)
    if m < 2 or min(boot_a.min(), boot_b.min()) <= 0:
        return dict(result, status="unresolved seed spread")
    se = (y - ratio * x).std(ddof=1) / math.sqrt(m) / x.mean()
    delta = t.ppf(0.95, m - 1) * se
    scale = max((a["rse"] / 0.02) ** 2, (b["rse"] / 0.02) ** 2, (t.ppf(0.95, 7) * se / 0.05) ** 2)
    return dict(
        result,
        yield90=[ratio - delta, ratio + delta],
        gain90=np.quantile(boot_a / boot_b, [0.05, 0.95]).tolist(),
        fresh_per_seed_8_pairs=512 * max(1, math.ceil(n * scale / (8 * 512))),
    )


if __name__ == "__main__":
    for key, rows in sorted(load(map(Path, sys.argv[1:])).items()):
        revision, energy, mm, deg, obs, band, count = key
        for width in sorted(
            {w for _, w in rows if w}, key=lambda w: math.inf if w == "auto" else w
        ):
            for ref in [0, 8] if width != 8 else [0]:
                print(
                    json.dumps(
                        dict(
                            revision=revision,
                            energy_keV=energy,
                            mm=mm,
                            deg=deg,
                            obs=obs,
                            band_eV=band,
                            per_seed=count,
                            **compare(rows, width, ref),
                        ),
                        allow_nan=False,
                    )
                )
