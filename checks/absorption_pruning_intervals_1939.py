"""Offline screening only. Run as python -m checks.absorption_pruning_intervals_1939.

Replay the eight selected #1939 calibration offsets at one diagnostic look.
Use the pilot's six bands, 5% targets and five-look multiplicity. The scales
overlap this sample. No admission, coverage or population claim is possible.
The boxes use ordinary floating point, not directed rounding. The conditional
box assumes the observed-error gate holds; it cannot certify that assumption.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from pyrite._util.hashing import file_sha256
from pyrite.perf._reliable_replicates import _statistic
from scripts.reliable_precision.spectral_readback import check_omission, integrate, read_fields

OFFSETS = (207, 205, 214, 208, 212, 202, 201, 215)
ALPHA = 0.01 / (6 * 5)
TARGET = {"max_centered_variance_share": 0.35, "min_realizations": 8}
VOV_LIMIT = 0.25


def node_boxes(output, bound):
    """Compare ideal omission with a sensitivity test for the production scorer."""
    if (
        output.shape != bound.shape
        or output.ndim != 1
        or not output.size
        or any(not np.isfinite(x).all() or np.any(x < 0) for x in (output, bound))
    ):
        raise ValueError("invalid score or bound")
    # If |A-P| <= 1e-6 max(P, 1e-9 peak(A)) + 1e-12 peak(A), then
    # peak(A) <= peak(P) + (1e-6 + 1e-12) peak(A) when peak(A) >= peak(P).
    peak = output.max() / (1 - 1e-6 - 1e-12)
    # Apply a retained-peak screen before opening the analog archive.
    if np.any(bound > 1e-6 * np.maximum(output, 1e-9 * output.max())):
        raise ValueError("certificate requires full-score audit")
    radius = 1e-6 * np.maximum(output, 1e-9 * peak) + 1e-12 * peak
    return {
        "omission_only": (output, output + bound),
        "conditional_node_gate": (np.maximum(output - radius, 0), output + radius),
    }


def enclose(output, low, high, allowance):
    """Bound full-score moments and the matched-output transfer at one look."""
    n = len(output)
    if (
        n < TARGET["min_realizations"]
        or output.shape != low.shape
        or low.shape != high.shape
        or output.ndim != 1
        or not np.isfinite([output, low, high]).all()
        or np.any(low > output)
        or np.any(output > high)
        or not np.isfinite(allowance)
        or allowance <= 0
    ):
        raise ValueError("invalid realization intervals")
    mean = np.array([low.mean(), high.mean()])
    # Each centered score lies in [low_i - mean_hi, high_i - mean_lo].
    left, right = low - mean[1], high - mean[0]
    square = np.array([np.maximum(0, np.maximum(left, -right)) ** 2, np.maximum(left**2, right**2)])
    m2 = square.sum(axis=1)
    if m2[0] <= 0:
        return {"decision": "fallback", "reason": "possible zero variance"}
    width = t.ppf(1 - ALPHA / 2, n - 1) * np.sqrt(m2 / (n * (n - 1)))
    # Guarded VOV = max(1/n, M4/M2**2). Use the opposite endpoint for denominators.
    vov = np.maximum(1 / n, (square**2).sum(axis=1) / m2[::-1] ** 2)
    share = square.max(axis=1) / m2[::-1]
    debit = np.max(np.abs(mean - output.mean()))
    radius = width + [0, debit]
    bounds = dict(
        mean=mean,
        variance=m2 / (n - 1),
        half_width=width,
        radius=radius,
        guarded_vov=vov,
        max_share=share,
    )
    if not np.isfinite(list(bounds.values())).all():
        raise ValueError("nonfinite moments")
    limits = {
        "radius": allowance,
        "guarded_vov": VOV_LIMIT,
        "max_share": TARGET["max_centered_variance_share"],
    }
    gates = {
        k: "pass" if bounds[k][1] <= v else "fail" if bounds[k][0] > v else "fallback"
        for k, v in limits.items()
    }
    decision = (
        "fail"
        if "fail" in gates.values()
        else "fallback"
        if "fallback" in gates.values()
        else "pass"
    )
    return dict(decision=decision, gates=gates, bounds={k: v.tolist() for k, v in bounds.items()})


def exact(output, analog, allowance):
    row = _statistic(analog, TARGET, ALPHA)
    if row["half_width"] is None:
        return {"decision": "fail"}
    radius = row["half_width"] + abs(row["interval_center"] - output.mean())
    passed = (
        row["tail_pass"]
        and row["population_pass"]
        and radius <= allowance
        and row["variance_statistic"] <= VOV_LIMIT
    )
    return dict(
        decision="pass" if passed else "fail",
        mean=row["interval_center"],
        variance=float(analog.var(ddof=1)),
        half_width=row["half_width"],
        radius=float(radius),
        guarded_vov=row["variance_statistic"],
        max_share=row["tail_evidence"]["max_centered_variance_share"],
    )


def bands(grid, spectra, windows):
    return np.array(
        [[integrate(grid, y, *window, "trapezoid") for window in windows.values()] for y in spectra]
    )


def read_arm(root, rows, arm):
    values = []
    for offset, row in zip(OFFSETS, rows, strict=True):
        fields = read_fields(
            root / f"{offset}-{arm}" / f"{offset}-output.npz", row[arm]["sha256"]["output"]
        )
        if values and not np.array_equal(fields["E_grid_brem"], values[0]["E_grid_brem"]):
            raise ValueError("inconsistent grid")
        values.append(fields)
    return values


def replay(root, scales):
    design = root / "design.json"
    if (
        file_sha256(design) != "e783a2a2fb8b08628ff95ba9bb38fc1e9893f2b66b6eec50175abe4a8d3d64f4"
        or file_sha256(scales) != "5cc46447cb12d512345cc0f7ee3f2f224f157f71f7bb7d5b2196ef4f059d80a4"
    ):
        raise ValueError("unexpected design or scales")
    config = json.loads(design.read_text())
    windows = config["bands"]
    calibration = json.loads(scales.read_text())
    limits = dict(
        zip(
            calibration["observables"],
            np.array(calibration["independent_scales"]) * 0.05,
            strict=True,
        )
    )
    streams = {r["offset"]: r["stream"] for r in config["plan"]["calibration"]}
    rows = [
        json.loads(line)
        for line in (root / "pilot.log").read_text().splitlines()
        if line.startswith('{"offset"')
    ]
    if [r["offset"] for r in rows] != [100, *OFFSETS]:
        raise ValueError("incomplete or reordered replay")
    rows = rows[1:]
    if any(
        r[arm]["stream"] != streams[r["offset"]] or r[arm]["draws"] != 128
        for r in rows
        for arm in "AP"
    ):
        raise ValueError("unmatched realization")
    retained = read_arm(root, rows, "P")
    grid = retained[0]["E_grid_brem"]
    if not np.all(np.diff(grid) > 0):
        raise ValueError("nonmonotone grid")
    output = bands(grid, [f["brem_wide"] for f in retained], windows)
    boxes = [node_boxes(f["brem_wide"], f["brem_omission_bound"]) for f in retained]
    plans = {}
    for name in boxes[0]:
        low, high = np.array([b[name] for b in boxes]).transpose(1, 0, 2)
        lower, upper = bands(grid, low, windows), bands(grid, high, windows)
        decisions = {
            k: enclose(output[:, j], lower[:, j], upper[:, j], limits[k])
            for j, k in enumerate(windows)
        }
        plans[name] = (low, high, lower, upper, decisions)

    # First access to the withheld spectra. Never use P's full monitor.
    baseline = read_arm(root, rows, "A")
    if not np.array_equal(grid, baseline[0]["E_grid_brem"]):
        raise ValueError("analog grid differs")
    for a, p in zip(baseline, retained, strict=True):
        check_omission(a, p)
    analog = np.array([f["brem_wide"] for f in baseline])
    full = bands(grid, analog, windows)
    reference = {k: exact(output[:, j], full[:, j], limits[k]) for j, k in enumerate(windows)}
    report = {"offsets": OFFSETS, "analog": reference}
    for name, (low, high, lower, upper, decisions) in plans.items():
        outside = (analog < low) | (analog > high)
        report[name] = dict(
            missed_nodes=outside.sum(axis=1).tolist(),
            missed_bands=((full < lower) | (full > upper)).sum(axis=0).tolist(),
            missed_statistics={
                k: [
                    metric
                    for metric, (lo, hi) in row.get("bounds", {}).items()
                    if metric not in reference[k] or not lo <= reference[k][metric] <= hi
                ]
                for k, row in decisions.items()
            },
            ambiguous=[k for k, row in decisions.items() if row["decision"] == "fallback"],
            disagreements=[
                k
                for k, row in decisions.items()
                if row["decision"] not in ("fallback", reference[k]["decision"])
            ],
            decisions=decisions,
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("scales", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.archive, args.scales), indent=2, allow_nan=False))
