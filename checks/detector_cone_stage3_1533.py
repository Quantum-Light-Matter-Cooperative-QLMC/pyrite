"""Audit the archived #1533 Stage 3 receipts without running transport.

Run with the campaign directory containing ``stage3/`` and ``analog-tail/``.
The observed FOMs describe fixed-history arms. An analog reference that
misses rare histories can greatly overstate the analog FOM.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from detector_cone_acceptance_379 import paired_equivalence


def summarize(rows, observable):
    counts = {row["ne"] for row in rows}
    if len(counts) != 1:
        raise ValueError("Stage 3 requires equal history counts within each arm")
    values = [row["yields"][observable] for row in rows]
    center = mean(values)
    se = stdev(values) / math.sqrt(len(rows)) if len(rows) > 1 else None
    wall = sum(row["wall_s"] for row in rows)
    return {
        "mean": center,
        "se": se,
        "histories": sum(row["ne"] for row in rows),
        "wall_s": wall,
        "fom": (center / se) ** 2 / wall if center and se and wall > 0 else None,
    }


def read_reference(root, cell):
    rows = [
        json.loads(line)
        for path in sorted((root / "analog-tail").glob(f"{cell}-*.jsonl"))
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if len(rows) < 2:
        return None, []
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate chunk seed in {cell}")
    reference = summarize([{**row, "yields": {"brem": row["brem_yield"]}} for row in rows], "brem")
    return {
        **reference,
        "chunks": len(rows),
        "brem_guard_failures": guard_failures(rows),
    }, rows


def guard_failures(rows):
    guards = ("max_electron_share", "variance_sampling")
    return {
        guard: [
            row["seed"]
            for row in rows
            if (row.get("brem_statistics") or {}).get("passes", {}).get(guard) is False
        ]
        for guard in guards
    }


def compare_reference(split, reference, rows, chunks):
    if {r["code"] for r in rows} != {r["code"] for r in chunks}:
        raise ValueError("Split and analog reference must use the same revision")
    if {r["seed"] for r in rows} & {r["seed"] for r in chunks}:
        raise ValueError("Analog reference and split arm share seeds")
    records = [row["records"]["cone_split"] for row in rows]
    weight_mass = sum(
        rung["copies"] * rung["weight"]
        for record in records
        for rung in record["copy_weight_strata"]
    )
    entry_rate = weight_mass / split["histories"]
    combined_se = math.hypot(split["se"], reference["se"]) if split["se"] is not None else None
    # The weighted copies estimate first entry only if the likelihood is correct.
    # The plug-in zero-count probability does not account for its uncertainty.
    return {
        "relative_difference": split["mean"] / reference["mean"] - 1,
        "difference_over_se": (split["mean"] - reference["mean"]) / combined_se
        if combined_se
        else None,
        "observed_fom_ratio": split["fom"] / reference["fom"]
        if split["fom"] and reference["fom"]
        else None,
        "split_analog_primaries_killed": sum(record["primaries_killed"] for record in records),
        "copy_weight_mass_per_primary": entry_rate,
        "estimated_analog_zero_entries": math.exp(math.log1p(-entry_rate) * reference["histories"]),
    }


def paired_settings(groups, prefix, observables):
    settings = {key: rows for key, rows in groups.items() if key.startswith(f"{prefix}-split-")}
    # Stage 3 uses the same center weight at k=6 and k=8. This also
    # identifies the k=8 center when every seed at the lowest weight failed.
    centers = [key.replace("-k6-", "-k8-") for key in settings if "-k6-" in key]
    if len(centers) != 1 or centers[0] not in settings:
        return {}
    (center_key,) = centers
    center = settings[center_key]
    out = {}
    for key, other in settings.items():
        if key == center_key:
            continue
        shared = sorted(center.keys() & other.keys())
        out[key] = {
            name: paired_equivalence(
                np.array([center[seed]["yields"][name] for seed in shared]),
                np.array([other[seed]["yields"][name] for seed in shared]),
                margin=0.10 if name == "cxr" else 0.05,
            )
            for name in observables
        }
    return {"center": center_key, "comparisons": out}


def audit_cell(root, path):
    groups = defaultdict(dict)
    failed = {}
    for source in sorted(path.glob("*/*.json")):
        row = json.loads(source.read_text())
        if "error" in row or "wall_s" not in row:
            failed[str(source.relative_to(path))] = row.get("error", "Incomplete receipt")
            continue
        groups[source.stem][row["seed"]] = row
    reference, chunks = read_reference(root, path.name)
    arms = {}
    for key, group in groups.items():
        rows = list(group.values())
        observables = ("cxr", "brem", "characteristic") if key.startswith("lines-") else ("brem",)
        arm = {name: summarize(rows, name) for name in observables}
        arm["seeds"] = sorted(group)
        if key.startswith("brem-"):
            arm["brem_guard_failures"] = guard_failures(rows)
        if reference and key.startswith("brem-split-"):
            arm["reference_comparison"] = compare_reference(arm["brem"], reference, rows, chunks)
        arms[key] = arm
    return {
        "analog_reference": reference,
        "arms": arms,
        "failed": failed,
        "paired_settings": {
            "brem": paired_settings(groups, "brem", ("brem",)),
            "lines": paired_settings(groups, "lines", ("cxr", "brem", "characteristic")),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    cells = sorted(path for path in (args.campaign / "stage3").iterdir() if path.is_dir())
    print(json.dumps({path.name: audit_cell(args.campaign, path) for path in cells}, indent=2))


if __name__ == "__main__":
    main()
