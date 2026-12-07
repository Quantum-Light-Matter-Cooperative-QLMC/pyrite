"""Compare numerical C or D errors on one FP64 trajectory capture."""

import argparse
import json
from pathlib import Path

import numpy as np

from pyrite._util.hashing import file_sha256

SCHEMA = "pyrite.geant4-performance.spectral-replay.v1"
STAGES = {"C": "source", "D": "escape"}
SHARED_RULE = ("bin_edges_eV", "center_deg", "half_angle_deg", "score_floor_eV")


def _load_scores(path, arm):
    record = json.loads(path.read_text())
    if (
        record["schema"] != SCHEMA
        or record["audit_only"]
        or record["real_dtype"] != "float64"
        or record["physics_fallbacks"] != []
    ):
        raise ValueError(f"{path}: expected a completed FP64 replay without physics fallbacks")
    rule = record["spectral_rule"]
    shape = (record["histories"], len(rule["bin_edges_eV"]) - 1)
    if min(shape) < 1 or shape[0] < 2:
        raise ValueError(f"{path}: expected at least two primaries and one photon bin")
    raw = path.with_suffix(".npz")
    if file_sha256(raw) != record["raw_scores_sha256"]:
        raise ValueError(f"{raw}: raw score digest mismatch")
    stage = STAGES[arm]
    fields = (f"{stage}_photons", f"{stage}_energy_eV")
    with np.load(raw, allow_pickle=False) as arrays:
        ids = arrays["primary_ids"]
        if ids.dtype.kind not in "iu" or not np.array_equal(ids, np.arange(shape[0])):
            raise ValueError(f"{raw}: expected ordered, complete primary IDs")
        if any(field not in arrays for field in fields):
            raise ValueError(f"{raw}: missing count or energy scores for C/D arm {arm}")
        scores = {field: arrays[field] for field in fields}
    for field, values in scores.items():
        if (
            values.shape != shape
            or values.dtype != np.float64
            or not np.all(np.isfinite(values))
            or np.any(values < 0)
        ):
            raise ValueError(f"{raw}: invalid {field} scores")
    return record, scores


def _error(candidate, reference, significant_fraction):
    delta = candidate - reference
    peak = float(np.max(reference))
    significant = reference > significant_fraction * peak
    relative = np.abs(delta[significant] / reference[significant])
    return dict(
        max_absolute=float(np.max(np.abs(delta))),
        max_relative_significant=float(relative.max()) if relative.size else None,
        significant_entries=int(relative.size),
        zero_mismatches=int(np.count_nonzero((candidate == 0) != (reference == 0))),
    )


def _field_errors(candidate, reference, significant_fraction):
    candidate_bins = candidate.sum(axis=0)
    reference_bins = reference.sum(axis=0)
    candidate_primary = candidate.sum(axis=1)
    reference_primary = reference.sum(axis=1)
    measures = {
        "total": (candidate_primary.sum(), reference_primary.sum()),
        "bin": (candidate_bins, reference_bins),
        "primary_bin": (candidate, reference),
        "primary_total_variance": (candidate_primary.var(ddof=1), reference_primary.var(ddof=1)),
        "primary_bin_variance": (candidate.var(axis=0, ddof=1), reference.var(axis=0, ddof=1)),
    }
    return {
        **{name: _error(*values, significant_fraction) for name, values in measures.items()},
        "signed_total_bias": float(candidate_primary.sum() - reference_primary.sum()),
        "signed_bin_bias": (candidate_bins - reference_bins).tolist(),
    }


def compare(candidate_path, reference_path, arm, significant_fraction):
    """Measure signed bias and paired errors, including sparse and exact-zero scores."""
    if not 0 <= significant_fraction < 1:
        raise ValueError("significant fraction must be in [0, 1)")
    candidate, candidate_scores = _load_scores(candidate_path, arm)
    reference, reference_scores = _load_scores(reference_path, arm)
    capture = candidate["capture_manifest_sha256"]
    if (
        not capture
        or capture != reference["capture_manifest_sha256"]
        or candidate["capture_sha256"] != reference["capture_sha256"]
        or candidate["histories"] != reference["histories"]
    ):
        raise ValueError("replays must use exactly the same trajectory capture")
    candidate_rule = candidate["spectral_rule"]
    reference_rule = reference["spectral_rule"]
    if any(candidate_rule[key] != reference_rule[key] for key in SHARED_RULE):
        raise ValueError("replays must use the same bins, score floor and acceptance cone")
    return dict(
        arm=arm,
        capture_manifest_sha256=capture,
        histories=reference["histories"],
        significant_fraction=significant_fraction,
        bin_edges_eV=reference_rule["bin_edges_eV"],
        candidate=dict(
            record_sha256=file_sha256(candidate_path),
            backend=candidate["backend"],
            rule=candidate_rule,
        ),
        reference=dict(
            record_sha256=file_sha256(reference_path),
            backend=reference["backend"],
            rule=reference_rule,
        ),
        scores={
            field: _field_errors(candidate_scores[field], values, significant_fraction)
            for field, values in reference_scores.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "candidate", type=Path, help="candidate replay JSON with adjacent score NPZ"
    )
    parser.add_argument("reference", type=Path, help="refined replay JSON with adjacent score NPZ")
    parser.add_argument("--arm", choices=STAGES, required=True)
    parser.add_argument(
        "--significant-fraction",
        required=True,
        type=float,
        help="relative-error mask as a fraction of each reference measure's maximum",
    )
    args = parser.parse_args()
    try:
        result = compare(args.candidate, args.reference, args.arm, args.significant_fraction)
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
