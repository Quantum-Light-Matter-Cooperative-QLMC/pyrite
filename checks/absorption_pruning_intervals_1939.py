"""Offline screening only. Run as python -m checks.absorption_pruning_intervals_1939.

Replay the eight selected #1939 calibration offsets at one diagnostic look.
Use the pilot's six bands, 5% targets and five-look multiplicity. The scales
overlap this sample. No admission, coverage or population claim is possible.
Only the FP64 reduction endpoints use outward rounding. The sensitivity
test for production auto assumes the observed-error gate holds.
"""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import t

from pyrite._util.hashing import file_sha256
from pyrite.perf._reliable_replicates import _statistic
from scripts.reliable_precision.spectral_readback import check_omission, integrate, read_fields

OFFSETS = (207, 205, 214, 208, 212, 202, 201, 215)
SCALES_SHA256 = "5cc46447cb12d512345cc0f7ee3f2f224f157f71f7bb7d5b2196ef4f059d80a4"
ALPHA = 0.01 / (6 * 5)
TARGET = {"max_centered_variance_share": 0.35, "min_realizations": 8}
VOV_LIMIT = 0.25
# At most one product, 512 additions, seven tree levels, 256 tile updates, two divisions.
# Allow extra operations for host endpoints. eps is twice the unit roundoff.
_ERROR = (1 + 512 + 7 + 256 + 2 + 8) * np.finfo(float).eps
# For g=e/(1-e), (1-g)/(1+g)=1-2e and 1+g=1/(1-e).
# The two denominators 1-2e and 1-e are exact in binary64.
_REDUCTION_DENOMINATORS = (1 - 2 * _ERROR, 1 - _ERROR)


def check_inputs(output, bound):
    if (
        output.shape != bound.shape
        or output.ndim != 1
        or not output.size
        or any(not np.isfinite(x).all() or np.any(x < 0) for x in (output, bound))
    ):
        raise ValueError("invalid score or bound")
    # Apply a retained-peak screen before opening the analog archive.
    if np.any(bound > 1e-6 * np.maximum(output, 1e-9 * output.max())):
        raise ValueError("certificate requires full-score audit")


def node_boxes(output, bound):
    """Compare ideal omission with a sensitivity test for the production scorer."""
    check_inputs(output, bound)
    # If |A-P| <= 1e-6 max(P, 1e-9 peak(A)) + 1e-12 peak(A), then
    # peak(A) <= peak(P) + (1e-6 + 1e-12) peak(A) when peak(A) >= peak(P).
    peak = output.max() / (1 - 1e-6 - 1e-12)
    radius = 1e-6 * np.maximum(output, 1e-9 * peak) + 1e-12 * peak
    return {
        "omission_only": (output, output + bound),
        "conditional_node_gate": (np.maximum(output - radius, 0), output + radius),
    }


def check_dispatch(dispatch, block_rows=None):
    """Bound the number of tile additions to any one output node."""
    n = dispatch["spectrum_launches"]
    depth = n
    if block_rows is not None:
        # Only use this refinement after verifying disjoint grid slices.
        if not block_rows or any(type(count) is not int or count <= 0 for count in block_rows):
            raise ValueError("expected a positive integer row count per scored block")
        tiles = [(count + 65535) // 65536 for count in block_rows]
        if sum(block_rows) != dispatch["scored_rows"] or sum(tiles) != n:
            raise ValueError("kernel row or launch count differs")
        depth = max(tiles)
    if not (
        0 < depth <= 256
        and n == dispatch["launches"] == dispatch["escape_geometry"]["single"]
        and dispatch["threads"] == 128
        and dispatch["row_tile"] == 65536
        and dispatch["node_split"] == 1
        and dispatch["reciprocal"]
        and not any(
            dispatch[k]
            for k in (
                "refusals",
                "p0_launches",
                "p0_attenuation",
                "p0_coefficients",
                "mixed_cells",
                "mixed_attenuation",
                "compound_launches",
                "reduce_launches",
            )
        )
    ):
        raise ValueError("unadmitted FP64 dispatch")


def fp64_box(p, c, dispatch, *, block_rows=None):
    """Conditional reduction bound for the single-element W screen only.

    Assume identical nonnegative retained terms, normal arithmetic and a
    certificate covering computed dropped terms. This does not bound changes
    in interpolation, device math or FP32 admission. Count all launches
    against the tile cap unless the caller verified disjoint photon blocks.
    """
    check_dispatch(dispatch, block_rows)
    if p.dtype != np.float64 or c.dtype != np.float64:
        raise ValueError("expected FP64 score and certificate")
    check_inputs(p, c)

    def up(q):
        # Only fresh nonnegative temporaries. Dividing by a or b cannot
        # underflow a positive input to zero, so keep exact zeros intact.
        return np.nextafter(q, np.inf, where=q != 0, out=q)

    # A single final nextafter can miss the padded upper endpoint.
    a, b = _REDUCTION_DENOMINATORS
    with np.errstate(under="ignore", over="ignore"):
        lo = np.nextafter(p * a, 0.0)
        hi = up(up(p / a) + up(c / b))
    if not np.isfinite(hi).all():
        raise ValueError("overflow")
    return lo, hi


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


def timing(rows):
    """Compare complete one-score calls, with auto as the declared baseline."""
    if [row["order"] for row in rows] != ["APF", "PFA", "FAP", "PAF", "AFP", "FPA", "APF", "PFA"]:
        raise ValueError("unexpected timing order")
    times = np.array([[row[k]["seconds"] for row in rows] for k in "AFP"])
    if not np.isfinite(times).all() or np.any(times <= 0):
        raise ValueError("invalid elapsed time")
    auto, full, pruned = times
    wins = int(np.sum(pruned < auto))
    reduction = float(np.median(1 - pruned / auto))
    return dict(
        median_seconds=dict(zip("AFP", np.median(times, axis=1).tolist(), strict=True)),
        auto_over_pruned=float(np.median(auto / pruned)),
        full_over_pruned=float(np.median(full / pruned)),
        reduction=reduction,
        wins=wins,
        timing_pass=wins >= 7 and reduction >= 0.05,
    )


def audit_single(root, rows, retained, baseline, windows):
    auto = read_arm(root, rows, "A")
    for row, p, f, a in zip(rows, retained, baseline, auto, strict=True):
        if row["audit"] != "ok" or not row["A"]["dispatch"]["p0_attenuation"]:
            raise ValueError("failed paired audit or missing auto baseline")
        check_omission(a, p)
        lo, hi = fp64_box(p["brem_wide"], p["brem_omission_bound"], row["F"]["dispatch"])
        grid = p["E_grid_brem"]
        radius = np.maximum(p["brem_wide"] - lo, hi - p["brem_wide"])
        if np.any(radius > 1e-6 * np.maximum(p["brem_wide"], 1e-9 * p["brem_wide"].max())):
            raise ValueError("FP64 radius exceeds node budget")
        for arm, fields in zip("AFP", (a, f, p), strict=True):
            if set(row[arm]["sha256"]) != {"output"}:
                raise ValueError("expected one output per arm")
            observed = bands(grid, [fields["brem_wide"]], windows)[0]
            np.testing.assert_allclose(
                observed, [row[arm]["bands"][k] for k in windows], rtol=1e-12, atol=0
            )
        for key, values in zip(("low", "high"), bands(grid, [lo, hi], windows), strict=True):
            np.testing.assert_allclose(
                values, [row["P"][key][k] for k in windows], rtol=1e-12, atol=0
            )
    return timing(rows)


def check_partition(p, full, dropped, certificate, dispatch, *, block_rows=None):
    """Audit independently reduced dropped contributions without subtracting spectra."""
    lo, hi = fp64_box(p, certificate, dispatch, block_rows=block_rows)
    if any(
        x.dtype != np.float64 or x.shape != p.shape or not np.isfinite(x).all() or np.any(x < 0)
        for x in (full, dropped)
    ):
        raise ValueError("invalid partition scores")
    if np.any((full < lo) | (full > hi)):
        raise ValueError("full score outside conditional box")
    # D and P are nonnegative, so their sum inherits the same relative
    # reduction error. Compare the stored values exactly in this offline
    # diagnostic. Even a tiny D can matter at a reconstruction boundary.
    a, b = map(Fraction, _REDUCTION_DENOMINATORS)
    for retained, f, d, c in zip(p, full, dropped, certificate, strict=True):
        omitted = Fraction(d)
        if omitted * b > Fraction(c) * a:  # D/(1-g) > C
            raise ValueError("dropped upper estimate exceeds certificate")
        total = Fraction(retained) + omitted
        if not total * a <= Fraction(f) <= total / a:
            raise ValueError("partition does not reconstruct full score")
    ratio = np.divide(dropped, certificate, out=np.zeros_like(p), where=certificate > 0)
    return dict(positive_nodes=int(np.count_nonzero(dropped)), max_ratio=float(ratio.max()))


def audit_terms(root, retained, baseline):
    """Cross-check the device audit against earlier, uninstrumented single-score requests."""
    result = {}
    for offset, p, f in zip(OFFSETS, retained, baseline, strict=True):
        logs = json.loads((root / f"{offset}.json").read_text())
        blocks = logs["P"]["blocks"]
        if not blocks or any(logs[k]["blocks"] != blocks for k in ("F", "D")):
            raise ValueError("retained inputs differ")
        if any(len(b["terms"]) != 13 or not 0 <= b["kept"] <= b["n"] for b in blocks):
            raise ValueError("invalid kernel argument record")
        with np.load(root / f"{offset}.npz", allow_pickle=False) as data:
            for key, expected in (
                ("grid", p["E_grid_brem"]),
                ("P", p["brem_wide"]),
                ("F", f["brem_wide"]),
            ):
                if not np.array_equal(data[key], expected):
                    raise ValueError(f"changed {key} at offset {offset}")
            # F and D retain all rows across eight disjoint photon blocks.
            # Check the actual grid bytes before counting launches per block.
            grid = data["grid"]
            expected = [
                hashlib.sha256(grid[i : i + 512].tobytes()).hexdigest()
                for i in range(0, grid.size, 512)
            ]
            if [b["constants"][1] for b in blocks] != expected:
                raise ValueError("unexpected photon block partition")
            for k in "PFD":
                counts = [b["kept" if k == "P" else "n"] for b in blocks]
                check_dispatch(logs[k]["dispatch"], counts)
                check_inputs(data["P"], data[k + "C"])
            result[offset] = check_partition(
                data["P"],
                data["F"],
                data["D"],
                p["brem_omission_bound"],
                logs["P"]["dispatch"],
                block_rows=[b["kept"] for b in blocks],
            )
            result[offset]["blocks"] = len(blocks)
    return result


def replay(root, scales, *, single_fp64=False, terms=None):
    if terms is not None and not single_fp64:
        raise ValueError("term replay requires --single-fp64")
    design = root / "design.json"
    if (
        file_sha256(design) != "e783a2a2fb8b08628ff95ba9bb38fc1e9893f2b66b6eec50175abe4a8d3d64f4"
        or file_sha256(scales) != SCALES_SHA256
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
        for arm in ("AFP" if single_fp64 else "AP")
    ):
        raise ValueError("unmatched realization")
    retained = read_arm(root, rows, "P")
    grid = retained[0]["E_grid_brem"]
    if not np.all(np.diff(grid) > 0):
        raise ValueError("nonmonotone grid")
    output = bands(grid, [f["brem_wide"] for f in retained], windows)
    boxes = [node_boxes(f["brem_wide"], f["brem_omission_bound"]) for f in retained]
    if single_fp64:
        for b, f, row in zip(boxes, retained, rows, strict=True):
            b["fp64_reduction"] = fp64_box(
                f["brem_wide"], f["brem_omission_bound"], row["P"]["dispatch"]
            )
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
    baseline = read_arm(root, rows, "F" if single_fp64 else "A")
    if not np.array_equal(grid, baseline[0]["E_grid_brem"]):
        raise ValueError("analog grid differs")
    for a, p in zip(baseline, retained, strict=True):
        check_omission(a, p)
    analog = np.array([f["brem_wide"] for f in baseline])
    full = bands(grid, analog, windows)
    reference = {k: exact(output[:, j], full[:, j], limits[k]) for j, k in enumerate(windows)}
    report = {"offsets": OFFSETS, "analog": reference}
    if single_fp64:
        report["timing"] = audit_single(root, rows, retained, baseline, windows)
    if terms is not None:
        report["terms"] = audit_terms(terms, retained, baseline)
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
    parser.add_argument(
        "--single-fp64",
        action="store_true",
        help="Audit an A/F/P single-score archive against unpruned FP64",
    )
    parser.add_argument(
        "--terms", type=Path, help="Matched P/F/D kernel input and partition archive"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            replay(args.archive, args.scales, single_fp64=args.single_fp64, terms=args.terms),
            indent=2,
            allow_nan=False,
        )
    )
