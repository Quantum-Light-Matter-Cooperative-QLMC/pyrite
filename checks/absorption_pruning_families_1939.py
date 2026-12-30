"""Audit the six unpruned band scores of each original primary (#1939).

The nominal covariance of a vector mean is a description of this prefix.
Only the separate omission limits apply to changes in the unrounded FP64
terms. They assume the matched, nonnegative decomposition in fp64_box.
There is no pruned primary monitor or stopping-time inference here.
The optional fixed-budget check uses all 512 unpruned histories, even at
an early stop. It is a single retrospective look without a reference mean.

Validation: absorption-pruning-escape-bound
"""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from checks import absorption_pruning_adaptive_1939 as study
from checks.absorption_pruning_intervals_1939 import (
    _REDUCTION_DENOMINATORS,
    SCALES_SHA256,
    TARGET,
    VOV_LIMIT,
    check_inputs,
)
from checks.absorption_pruning_reference_1939 import verify_manifest
from pyrite._util.hashing import file_sha256
from pyrite.montecarlo.runner.adaptive import band_weights
from pyrite.perf._reliable_precision import campaign_variance_ratio
from pyrite.perf._reliable_replicates import _statistic

DEPLOYMENT = ("pinned.env", "catalog.sha256", "table-verification.log", ".pyrite-sync")
SOURCE = "71137d9ff43d7658fe3f1d5c6365448e1f868a0cf74dfbc99716f0dcdcb6bc7c"
# Full A and F columns, including any suffix beyond the retained prefix.
# Each manifest binds one device and one measured pair of offset groups.
FULL_MANIFESTS = {
    ("cuda", 0): "0b452799faf76a683b4e49c475d8a6714455e9244fa61588f817685cc5b62b4d",
    ("cuda", 30): "303c384dc95eb920166d0cb3c66651e1669650d959835681a5ff84068e91827b",
    ("rocm", 0): "7f35874450957301a38f7facef015251f88823097dc02361eba810f3f534df19",
    ("rocm", 30): "4175eac978eb1beda641f459bab78801b291d22096b8185f17ec80b50c551cae",
}
WORKER_FILES = {
    "auto": {
        "families.py": "84cc5af5367103f8178ece1e745155d990d9ae46522b82b0447783fd6aa0e91f",
        "job.sbatch": "6a0556ea111215973854ffc9354e420146f4416b10b47452cae41ed547e724c8",
    },
    "throughput": {
        "aligned.py": "c95b9adb21445fbad44161880f96a6917e2dd604220e599ebc9899d004572b7d",
        "job.sbatch": "8a2a9f7a918c589c28362e773dfe48f50608dff9c221908e648424502ff905ae",
    },
    "isolated": {
        "aligned.py": "8ad606a98eebba7559b0c90652e0528aae896d036163e28fd9ae0b90da2076ae",
        "job.sbatch": "46039be2269c3c20c3d6af8c97aefa789e1d90f840fcd2253e5eb671cb40405f",
    },
}


def check_worker(files, policy, first):
    """Bind the driver and launcher to the previously verified request group."""
    # At offset 33 the original process could no longer fit the recorded
    # partition. Only the second throughput group uses one process per prefix.
    worker = "isolated" if policy == "throughput" and first == 30 else policy
    if any(files.get(Path(name)) != digest for name, digest in WORKER_FILES[worker].items()):
        raise ValueError("unmatched family worker")


def cross_term(p, q, d, e):
    """Entrywise covariance perturbation for two retained means and loss caps."""
    return p * e + d * q + d * e


def _upper(value):
    """Round a nonnegative rational upward, preserving exact zeros."""
    try:
        rounded = float(value)
    except OverflowError as exc:
        raise ValueError("unrepresentable omission limit") from exc
    if Fraction(rounded) < value:
        rounded = math.nextafter(rounded, math.inf)
    if not math.isfinite(rounded):
        raise ValueError("unrepresentable omission limit")
    return rounded


def omission_limits(n, p, c, weights):
    """Entrywise limits on full minus retained nominal covariance of the mean.

    Call only after checking the single-layer W reduction path. Integrate
    the stored binary64 weights exactly. If g is the relative reduction
    bound, the unrounded retained mean is at most stored P / (1-g).
    C already bounds the omitted mean under the same assumptions.

    Validation: absorption-pruning-escape-bound
    """
    check_inputs(p, c)
    if (
        type(n) is not int
        or n < 2
        or weights.ndim != 2
        or not weights.size
        or weights.shape[1] != p.size
        or any(v.dtype != np.float64 for v in (p, c, weights))
        or not np.all(np.isfinite(weights) & (weights >= 0))
    ):
        raise ValueError("expected a common population and nonnegative FP64 band weights")

    a, b = map(Fraction, _REDUCTION_DENOMINATORS)
    retained, omitted = list(map(Fraction, p)), list(map(Fraction, c))
    projections = []
    for row in weights:
        y = loss = Fraction(0)
        for i in np.flatnonzero(row):
            w = Fraction(row[i])
            y += w * retained[i]
            loss += w * omitted[i]
        projections.append((y * b / a, loss))

    radii = [[cross_term(x, y, d, e) for y, e in projections] for x, d in projections]
    return {
        "se": [_upper(loss) for _, loss in projections],
        "lower": [[-_upper(r / (n - 1)) for r in row] for row in radii],
        "upper": [[_upper(r) for r in row] for row in radii],
    }


def moments(samples):
    """Center all unit-weight original-primary vectors exactly, including zero rows."""
    if (
        samples.ndim != 2
        or samples.shape[0] < 2
        or not samples.size
        or samples.dtype != np.float64
        or not np.all(np.isfinite(samples) & (samples >= 0))
    ):
        raise ValueError("invalid primary scores")
    n = len(samples)
    # Offline only. Rounding a mean before centering can dominate a tiny
    # variance, and the precision of long double depends on the platform.
    exact = np.array([list(map(Fraction, row)) for row in samples], dtype=object)
    mean = exact.sum(axis=0) / n
    centered = exact - mean
    covariance = (centered.T @ centered) / (n * (n - 1))
    try:
        return mean.astype(float), covariance.astype(float)
    except OverflowError as exc:
        raise ValueError("unrepresentable nominal covariance") from exc


def check_reductions(dispatch, arm, expected_rows):
    """Verify the unpruned band path, independently of the final spectrum path."""
    for name in study.BANDS:
        info = dispatch[f"{arm}_{name}"]
        n = info["launches"]
        if not (
            0
            < n
            == info["band_launches"]
            == info["reduce_launches"]
            == info["escape_geometry"]["single"]
            and info["scored_rows"] == expected_rows
            and not info["refusals"]
            and not info["spectrum_launches"]
        ):
            raise ValueError("unexpected primary band reduction")
        if arm == "A":
            study.check_auto(info, band=True)
        elif any(
            info[k]
            for k in ("p0_launches", "mixed_cells", "mixed_attenuation", "compound_launches")
        ):
            raise ValueError("expected unpruned FP64 band reduction")


def check_alignment(data, row, window, masks):
    """Check the recorded stop. A second auto reduction can change the last tile."""
    n = row["A"]["sampling"]["realized_electrons"]
    if not np.array_equal(data["monitor"], row["A"]["primary_scores"]):
        raise ValueError("original primary monitor changed")
    raw = data["monitor"][:n]
    mean, cov = moments(raw[:, None])
    stats = row["A"]["sampling"]["statistics"]["brem"]
    if not (
        mean[0] > 0
        and math.isclose(mean[0], stats["mean"], rel_tol=1e-12)
        and math.isclose(math.sqrt(cov[0, 0]) / mean[0], stats["relative_se"], rel_tol=1e-12)
    ):
        raise ValueError("active-band statistics differ from original monitor")
    active = list(study.BANDS).index(window)
    recomputed = data["A"][:, active]
    if np.array_equal(raw, recomputed):
        return {"bitwise": True}
    if masks is None or n >= len(data["monitor"]):
        raise ValueError("auto rescore differs from monitor without a paired mask audit")
    changed = np.flatnonzero(raw != recomputed)
    return {
        "bitwise": False,
        "changed_indices": changed.tolist(),
        "max_absolute": float(np.max(np.abs(raw - recomputed))),
        "mask_changes": check_masks(masks, row, window, raw, recomputed, data["F"][:, active]),
    }


def check_masks(masks, row, window, raw, recomputed, fp64):
    """Require full recovery under a stricter mask, including every retained piece."""
    folder, files, dispatch = masks
    offset = row["offset"]
    path = Path(f"{offset}.npz")
    meta = path.with_suffix(".json")
    if path not in files or meta not in files:
        raise ValueError("missing paired mask audit")
    entry = json.loads((folder / meta).read_text())
    pieces = row["F"]["dispatch"]["scored_rows"]
    if (
        entry["sha256"] != files[path]
        or entry["offset"] != offset
        or entry["window"] != window
        or entry["n"] != raw.size
        or entry["identity"] != row["A"]["inputs"]
        or entry["rows"] != pieces
    ):
        raise ValueError("different prefix in paired mask audit")
    trace = entry["witness"]
    full, kept, strict = (trace[k] for k in ("full", "retained", "restricted"))
    widths = full["widths"]
    if not (
        dispatch["row_tile"] == 65536
        and len(widths) == dispatch["band_launches"]
        and widths == [min(65536, pieces - i) for i in range(0, pieces, 65536)]
        and widths == kept["widths"] == strict["widths"]
        and len(full["inputs"]) == 7
        and full["inputs"] == kept["inputs"] == strict["inputs"]
        and full["scores"] == strict["scores"] != kept["scores"]
    ):
        raise ValueError("piece order, inputs or score digests disagree in paired mask audit")
    with np.load(folder / path, allow_pickle=False) as probe:
        if not (
            probe["fp64_full"].shape == (len(row["A"]["primary_scores"]),)
            and np.array_equal(probe["fp64_full"][: raw.size], fp64)
            and np.array_equal(probe["retained"], recomputed)
            and np.array_equal(probe["restricted"], raw)
        ):
            raise ValueError("mask audit did not restore primary scores")
        return mask_changes(probe, len(widths), dispatch["p0_attenuation_nodes"])


def mask_changes(probe, count, admitted):
    """Only allow removal of shallow-node flags on the newly shortened tile."""
    original, kept, strict = (probe[f"{key}_mask"] for key in ("full", "retained", "restricted"))
    if not (
        all(
            a.shape == (count, 3814) and a.dtype == np.uint8 and np.all(a <= 1)
            for a in (original, kept, strict)
        )
        and np.count_nonzero(kept) == admitted
        and np.array_equal(original, strict)
        and np.array_equal(original[:-1], kept[:-1])
        and np.all(original <= kept)
        and np.any(original < kept)
    ):
        raise ValueError("unexpected shallow-node decisions in paired mask audit")
    return int(np.count_nonzero(original != kept))


def paired_errors(auto, full):
    """A column permutation can preserve means while corrupting covariance."""
    # This empirical auto comparison is separate from the FP64 omission envelope.
    difference = np.abs(auto - full)
    allowance = 1e-6 * full + 1e-12 * full.max(axis=0)
    if np.any(difference > allowance):
        raise ValueError("paired primary scores disagree")
    return difference.max(axis=0).tolist()


def check_scores(data, row, window, *, masks=None):
    """Reconcile band means with the separately reduced, archived spectra."""
    n = row["A"]["sampling"]["realized_electrons"]
    if any(data[arm].shape != (n, len(study.BANDS)) for arm in ("A", "F")):
        raise ValueError("wrong primary count or band count")
    rescore = check_alignment(data, row, window, masks)
    reports = {}
    for arm in ("A", "F"):
        mean, cov = moments(data[arm])
        target = np.array(row[arm]["bands"])
        if target.shape != mean.shape or not np.all(np.isfinite(target) & (target >= 0)):
            raise ValueError(f"invalid {arm} target for family means")
        error = np.abs(target - mean)
        allowance = 1e-12 * target if arm == "F" else 1e-6 * target + 1e-12 * target.max()
        if np.any(error > allowance):
            raise ValueError(f"{arm} family means differ from the final bands")
        reports[arm] = {
            "mean": mean.tolist(),
            "covariance": cov.tolist(),
            "absolute_error": error.tolist(),
        }
    reports["A"]["active_rescore"] = rescore
    reports["A"]["max_paired_error"] = paired_errors(data["A"], data["F"])
    return reports


def block_plans(repeat, rows):
    """Recover the original A monitor and final decisions, respecting the arm order."""
    budget, trace = study.read_block_trace(repeat / "run.log")
    order = ((row["offset"], k) for rounds in rows.values() for row in rounds for k in row["order"])
    records = dict(zip(order, trace, strict=True))
    plans = {}
    for (offset, arm), record in records.items():
        if arm == "A":
            if record[-1][1::2] != records[offset, "F"][-1][1::2]:
                raise ValueError("different A and F final partitions")
            plans[offset] = budget, record
    return plans


def check_partitions(meta, budget, record):
    """Replay the observed floors, refusing any that overcommit the new capacity."""
    from pyrite.montecarlo.runner.electron_blocks import electron_block_count

    plans = {"monitor": record[:2]}
    for arm in ("A", "F", "R"):
        for band in study.BANDS:
            plans[f"{arm}_{band}"] = [record[-1] if arm == "R" else record[0]]
    if plans.keys() != meta["counts"].keys():
        raise ValueError("missing partition evidence")
    for key, expected in plans.items():
        dispatch = meta["monitor"] if key == "monitor" else meta["dispatch"][key]
        if dispatch["compound_refusals"]["element_count"] != expected[0][3]:
            raise ValueError("partition and unpruned W call count differ")
        for decision, original in zip(meta["counts"][key], expected, strict=True):
            size, available, native, used = decision
            if not (
                size == original[1]
                and 0 < available <= budget
                and 0 < native == electron_block_count(size, available, 1024) <= used == original[3]
            ):
                raise ValueError("unsafe or changed electron partition")


def check_population(data, meta, window):
    """Bind both full matrices to the monitor and their respective prefixes."""
    for arm in ("A", "F"):
        full = data[f"full_{arm}"]
        if (
            full.shape != (len(data["monitor"]), len(study.BANDS))
            or full.dtype != np.float64
            or not np.all(np.isfinite(full) & (full >= 0))
            or not np.array_equal(full[: meta["n"]], data[arm])
        ):
            raise ValueError("changed full population or prefix")
    if not np.array_equal(data["full_A"][:, list(study.BANDS).index(window)], data["monitor"]):
        raise ValueError("active column differs from original monitor")
    paired_errors(data["full_A"], data["full_F"])


def check_aligned(data, meta, window, plan):
    """Check the recorded partitions and the independent retained-only FP64 rescore."""
    check_partitions(meta, *plan)
    check_population(data, meta, window)
    if data["retained_F"].dtype != np.float64 or not np.array_equal(data["retained_F"], data["F"]):
        raise ValueError("FP64 prefix rescore differs")


def family_record(folder, row, window):
    primary = row["A"]
    n = primary["sampling"]["realized_electrons"]
    offset = row["offset"]
    meta = json.loads((folder / f"{offset}.json").read_text())
    path = folder / f"{offset}.npz"
    if (
        meta["offset"] != offset
        or meta["window"] != window
        or meta["revision"] != study.REPEAT_REVISION
        or meta["n"] != n
        or list(meta["bands"]) != list(study.BANDS)
        or any(tuple(meta["bands"][name]) != bounds for name, bounds in study.BANDS.items())
        or any(meta[k] != primary[k] for k in ("case", "stream", "weight", "inputs", "monitor"))
        or meta["sha256"] != file_sha256(path)
        or row["P"].get("fallback")
    ):
        raise ValueError("mismatched family replay or unavailable certificate")
    return meta, path


def audit_prefix(folder, requests, row, window, *, masks=None, plan=None):
    meta, path = family_record(folder, row, window)
    primary = row["A"]
    n, offset = meta["n"], meta["offset"]
    retained = row["F"]["dispatch"]["scored_rows"]
    if plan is not None:
        check_reductions(meta["dispatch"], "R", retained)
    for arm in ("A", "F"):
        expected = primary["monitor"]["scored_rows"] if plan is not None else retained
        check_reductions(meta["dispatch"], arm, expected)
    values = study.checked_fields(requests, f"{offset}-P", row["P"])
    grid = values["E_grid_brem"]
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["grid"], grid):
            raise ValueError("band grid changed")
        if plan is not None:
            check_aligned(data, meta, window, plan)
        proof = None if masks is None else (*masks, meta["dispatch"][f"A_{window}"])
        reports = check_scores(data, row, window, masks=proof)
    weights = np.stack([band_weights(grid, *bounds) for bounds in study.BANDS.values()])
    limits = omission_limits(n, values["brem_wide"], values["brem_omission_bound"], weights)
    return dict(offset=offset, n=n, unpruned=reports, omission_limits=limits)


def mask_evidence(folder, repeat, families, policy):
    """Tie a supplementary precision probe to both completed jobs."""
    files = verify_manifest(folder / "SHA256SUMS")
    required = {"reference.sha256", "family.sha256", "usage.txt", "resources"}
    if (
        not all(Path(name) in files for name in required)
        or (folder / "resources").read_text().strip() != policy
        or files.get(Path("source.sha256"))
        != "b091c7066947c818e74f87ba15624d3ab097f9dedf6ab4a94066308e13a5808b"
        or files.get(Path("masks.py"))
        != "097f975dea948c7a29bfb75d8558577a64a9441815ac0061b96373179cf33b8a"
        or files.get(Path("job.sbatch"))
        != "b25af600e7e3b1b553961b0d7906b310aeea475f72ef65375b4060699d93950a"
        or any(files.get(Path(name)) != file_sha256(repeat / name) for name in DEPLOYMENT)
        or (folder / "reference.sha256").read_text().split()[:1]
        != [file_sha256(repeat / "SHA256SUMS")]
        or (folder / "family.sha256").read_text().split()[:1]
        != [file_sha256(families / "SHA256SUMS")]
        or not (folder / "usage.txt").read_text().strip().endswith("Exit status: 0")
    ):
        raise ValueError("incomplete or unmatched mask archive")
    return folder, files


def replay(original, repeat, families, *, masks=None):
    """Read one device and one offset group. No pooling across prefixes."""
    report = study.replay(original, repeat=repeat)
    policy = report["resource_policy"]
    files = verify_manifest(families / "SHA256SUMS")
    check_worker(files, policy, report["offsets"]["total"])
    if (
        not report["keep_segments_on_device"]
        or files.get(Path("source.sha256")) != SOURCE
        or not {Path("reference.sha256"), Path("usage.txt")}.issubset(files)
        or any(files.get(Path(name)) != file_sha256(repeat / name) for name in DEPLOYMENT)
        or study.deployed_revision(families) != study.REPEAT_REVISION
        or (families / "reference.sha256").read_text().split()[:1]
        != [file_sha256(repeat / "SHA256SUMS")]
        or not (families / "usage.txt").read_text().strip().endswith("Exit status: 0")
    ):
        raise ValueError("incomplete or unmatched family archive")
    rounds = {w: study.read_rows(repeat / w) for w in study.START}
    plans = {}
    if policy == "throughput":
        if masks is not None or files.get(Path("blocks.sha256")) != file_sha256(
            repeat / "blocks.sha256"
        ):
            raise ValueError("unmatched throughput diagnostic")
        plans = block_plans(repeat, rounds)
    proof = mask_evidence(masks, repeat, families, policy) if masks is not None else None
    results = {}
    for window, group in rounds.items():
        rows = group[1:]
        for r in rows:
            for ext in ("npz", "json"):
                if Path(window) / f"{r['offset']}.{ext}" not in files:
                    raise ValueError("missing primary evidence")
        results[window] = [
            audit_prefix(
                families / window,
                repeat / window,
                r,
                window,
                masks=proof,
                plan=plans.get(r["offset"]),
            )
            for r in rows
        ]
    return dict(
        backend=report["backend"], resource_policy=policy, bands=list(study.BANDS), requests=results
    )


def fixed_stream(x, allowance):
    """One look, six bands. Keep constant scores unqualified even if the mean rounds."""
    if np.all(x == x[0]):
        return dict(
            mean=float(x[0]),
            variance_mean=0.0,
            half_width=None,
            guarded_vov=None,
            max_share=None,
            passed=False,
        )
    alpha = 0.01 / len(study.BANDS)
    result = _statistic(x, dict(TARGET, min_realizations=len(x)), alpha)
    width = result["half_width"]
    return dict(
        mean=result["interval_center"],
        variance_mean=float(x.var(ddof=1) / len(x)),
        half_width=width,
        guarded_vov=result["variance_statistic"],
        max_share=result["tail_evidence"]["max_centered_variance_share"],
        passed=(
            width is not None
            and width <= allowance
            and result["variance_statistic"] <= VOV_LIMIT
            and result["tail_pass"]
        ),
    )


def fixed_group(scores, scales):
    """Check a single 512-primary look in each of eight streams, before any numerical debit."""
    count, n = len(study.ORDERS), 512
    if (
        scores.shape != (count, n, len(study.BANDS))
        or scores.dtype != np.float64
        or not np.all(np.isfinite(scores) & (scores >= 0))
        or scales.shape != (len(study.BANDS),)
        or not np.all(np.isfinite(scales) & (scales > 0))
    ):
        raise ValueError("expected complete fixed-budget FP64 scores and positive scales")

    def ratio(group):
        return campaign_variance_ratio(
            [r["mean"] for r in group],
            [r["variance_mean"] for r in group],
            expected=len(group),
            units=n,
        )

    bands = {}
    joint = np.ones(count, dtype=bool)
    for j, name in enumerate(study.BANDS):
        allowance = float(0.05 * scales[j])
        streams = [fixed_stream(x, allowance) for x in scores[:, :, j]]
        joint &= [r["passed"] for r in streams]
        bands[name] = dict(
            allowance=allowance,
            streams=streams,
            calibration=ratio(streams),
            leave_one_out=[
                ratio(streams[:i] + streams[i + 1 :])["variance_calibration_ratio"]
                for i in range(count)
            ],
        )
    return dict(joint_pass=joint.tolist(), coverage=None, bands=bands)


def fixed_scores(folder, row, window):
    """Reject a retained-only file or a band permutation confined to a discarded suffix."""
    meta, path = family_record(folder, row, window)
    for arm in ("A", "F"):
        check_reductions(meta["dispatch"], arm, row["A"]["monitor"]["scored_rows"])
    with np.load(path, allow_pickle=False) as data:
        grid = data["grid"]
        if grid.dtype != np.float64 or hashlib.sha256(grid.tobytes()).hexdigest() != study.GRID:
            raise ValueError("band grid changed")
        check_population(data, meta, window)
        check_scores(data, row, window)
        return data["full_F"]


def replay_fixed(original, repeat, families, scales):
    """Keep devices and offset groups separate. Never count a repeated clock as a new stream."""
    if file_sha256(scales) != SCALES_SHA256:
        raise ValueError("unexpected 23870 scales")
    calibration = json.loads(scales.read_text())
    if calibration["observables"] != list(study.BANDS):
        raise ValueError("calibration band order differs")
    report = study.replay(original, repeat=repeat)
    manifest = families / "SHA256SUMS"
    key = report["backend"], report["offsets"]["total"]
    if file_sha256(manifest) != FULL_MANIFESTS.get(key):
        raise ValueError("unmatched full-population archive")
    verify_manifest(manifest)
    if (families / "reference.sha256").read_text().split()[:1] != [
        file_sha256(repeat / "SHA256SUMS")
    ]:
        raise ValueError("wrong fixed-budget repeat")
    groups = {}
    for window in study.START:
        rows = study.read_rows(repeat / window)[1:]
        scores = np.stack([fixed_scores(families / window, r, window) for r in rows])
        groups[window] = dict(
            offsets=[r["offset"] for r in rows],
            **fixed_group(scores, np.asarray(calibration["independent_scales"])),
        )
    return dict(backend=report["backend"], groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="original device calibration archive")
    parser.add_argument("repeat", type=Path, help="matched GPU-segment repeat")
    parser.add_argument("families", type=Path, help="unpruned primary band replay")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--masks", type=Path, help="required for changed auto rescores")
    source.add_argument(
        "--fixed-budget-scales", type=Path, help="23870 scales for a 512-primary diagnostic"
    )
    args = parser.parse_args()
    try:
        if args.fixed_budget_scales is not None:
            result = replay_fixed(
                args.original, args.repeat, args.families, args.fixed_budget_scales
            )
        else:
            result = replay(args.original, args.repeat, args.families, masks=args.masks)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Family audit failed ({exc})\n")
