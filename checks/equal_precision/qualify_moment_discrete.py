"""Qualify fresh paired #978 production scores against frozen finite-sample bounds."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from analyze_moment_cpu_cuda import load
from benchmark_moment_production import HARNESS, source_record
from paired_equivalence import mismatch_upper, paired_interval, validate_coupling
from scipy.stats import beta

POLICY = Path(__file__).with_name("moment-discrete-978.json")
ENERGY = "photon_energy_keV_per_primary"
TABLE_MODEL = "radiative-moments-v1/positive-linear-log-energy-v1/rtol2e-4"
TOLERANCES = {"table": 2e-4, "refined": 1e-4}


def endpoint(reference, candidate, *, cap, minimum, relative, margin, alpha, comparisons):
    """Report simultaneous bounds for the bias and, for relative tests, its margin."""
    for scores in (reference, candidate):
        if np.any((scores != 0) & (scores < minimum)):
            raise ValueError("nonzero score below known minimum")
        if minimum == 1 and np.any(scores != np.floor(scores)):
            raise ValueError("integer scores required")
    result = paired_interval(
        reference,
        candidate,
        bound=cap,
        # The legacy helper requires a positive margin. Classify below.
        margin=margin,
        comparisons=comparisons,
        alpha=alpha / 2 if relative else alpha,
    )
    n = result["n"]
    inner, outer = margin, margin
    if relative:
        occupied = int(np.count_nonzero(reference))
        delta = alpha / (4 * comparisons)
        low = float(beta.ppf(delta, occupied, n - occupied + 1)) if occupied else 0.0
        high = mismatch_upper(occupied, n, delta)
        reference_bounds = [minimum * low, cap * high]
        inner, outer = (margin * bound for bound in reference_bounds)
        result["reference_mean_ci"] = reference_bounds
        result["reference_nonzero_pairs"] = occupied
    low, high = result["difference_ci"]
    status = "unresolved"
    if low > high:
        raise ValueError("inconsistent confidence intervals")
    if inner > 0 and -inner <= low and high <= inner:
        status = "passed"
    elif low > outer or high < -outer:
        status = "failed"
    delta = alpha / ((4 if relative else 2) * comparisons)
    required = None
    if 0 < inner < cap:
        required = math.ceil(math.log(delta) / math.log1p(-inner / cap))
    return {
        key: result[key]
        for key in (
            "n",
            "reference_mean",
            "candidate_mean",
            "difference",
            "difference_ci",
            "nonzero_pairs",
            "mismatch_probability_upper",
            "known_score_bound",
            "reference_mean_ci",
            "reference_nonzero_pairs",
        )
        if key in result
    } | {
        "status": status,
        "margin_interval": [inner, outer],
        "zero_discordance_histories_at_observed_inner_margin": required,
    }


def score_support(case, metric):
    energy = case["energy_keV"] + 1e-6
    cutoff = case["cutoff_eV"] / 1000 - 1e-8
    return {
        "hard_count": (math.floor(energy / cutoff), 1),
        ENERGY: (energy, cutoff),
        "transmitted": (1, 1),
        "backscattered": (1, 1),
    }[metric]


def admit(records, core, policy, policy_digest, revision):
    if not records:
        return
    expected_source = source_record(core)
    for ((scene, cutoff), seed, variant), (record, _) in records.items():
        case_id = scene if cutoff == 1000 else f"{scene}:{cutoff:g}"
        if case_id not in policy["cases"] or seed not in policy["seeds"]:
            raise ValueError(f"unexpected scene or seed: {case_id}/{seed}")
        case = policy["cases"][case_id]
        n, batch = case[core]
        if variant not in ["exact", *policy["variants"]]:
            raise ValueError(f"unexpected variant: {variant}")
        expected_model = "exact" if variant == "exact" else TABLE_MODEL
        if {model for model, _ in record["moment_results"]} != {expected_model}:
            raise ValueError(f"unexpected moment policy: {case_id}/{variant}")
        # The harness's refined patch changes the prepared table. The transport
        # model label still names the shipped policy, so check the actual rtol.
        tolerances = {entry["identity"]["rtol"] for entry in record["preparations"]}
        expected_tolerances = set() if variant == "exact" else {TOLERANCES[variant]}
        if tolerances != expected_tolerances:
            raise ValueError(f"unexpected preparation tolerance: {case_id}/{variant}")
        stamp = record["qualification_978"]
        if (
            stamp["protocol_sha256"] != policy_digest
            or stamp["revision"] != revision
            or stamp["precision"] != policy["cores"][core]["precision"]
        ):
            raise ValueError(f"unexpected protocol, source revision or precision: {case_id}")
        expected = policy["controls"] | {"histories": n, "batch_histories": batch}
        if any(record[key] != value for key, value in expected.items()):
            raise ValueError(f"unexpected sample size or controls: {case_id}")
        if record["harness"] != HARNESS or record["moment_source"] != expected_source:
            raise ValueError(f"unexpected harness or moment source: {case_id}")


def matched_groups(records, scene, case, variant, seeds, metrics, n):
    pairs, provenance = [], []
    for seed in seeds:
        exact = records.get(((scene, case["cutoff_eV"]), seed, "exact"))
        candidate = records.get(((scene, case["cutoff_eV"]), seed, variant))
        if exact is None or candidate is None:
            continue
        (a, reference), (b, trial) = exact, candidate
        validate_coupling(a, b)
        if a["tables"] != b["tables"]:
            raise ValueError("unmatched input tables")
        for field in ("manifest_sha256", "scene_file_sha256", "segment_dtypes"):
            if a.get(field) != b.get(field):
                raise ValueError(f"unmatched {field}")
        if any(score[m].shape != (n,) for score in (reference, trial) for m in metrics):
            raise ValueError("wrong primary score shape")
        pairs.append((reference, trial))
        provenance.append(
            {
                "seed": seed,
                "reference_job": a["qualification_978"]["job_id"],
                "candidate_job": b["qualification_978"]["job_id"],
                "reference_sha256": a["raw_scores_sha256"],
                "candidate_sha256": b["raw_scores_sha256"],
                "candidate_moment_results": b["moment_results"],
            }
        )
    return pairs, provenance


def qualify(roots, policy, policy_digest, revision):
    comparisons = (
        len(policy["cases"])
        * len(policy["variants"])
        * sum(len(core["metrics"]) for core in policy["cores"].values())
    )
    results = []
    for core, spec in policy["cores"].items():
        records = load(roots[core], core)
        admit(records, core, policy, policy_digest, revision)
        metrics = spec["metrics"]
        for case_id, case in policy["cases"].items():
            n, _ = case[core]
            for variant in policy["variants"]:
                pairs, provenance = matched_groups(
                    records, case_id.split(":")[0], case, variant, policy["seeds"], metrics, n
                )
                checks = {}
                for metric in metrics:
                    if len(pairs) < len(policy["seeds"]):
                        checks[metric] = {
                            "status": "unresolved",
                            "reason": "incomplete fixed seed set",
                            "paired_histories_available": len(pairs) * n,
                        }
                        continue
                    cap, minimum = score_support(case, metric)
                    relative = metric in ("hard_count", ENERGY)
                    checks[metric] = endpoint(
                        np.concatenate([a[metric] for a, _ in pairs]),
                        np.concatenate([b[metric] for _, b in pairs]),
                        cap=cap,
                        minimum=minimum,
                        relative=relative,
                        margin=policy["relative_margin" if relative else "fraction_margin"],
                        alpha=policy["alpha"],
                        comparisons=comparisons,
                    )
                results.append(
                    {
                        "core": core,
                        "case": case_id,
                        "variant": variant,
                        "pairs": provenance,
                        "checks": checks,
                    }
                )
    return {
        "schema": policy["schema"],
        "protocol_sha256": policy_digest,
        "source_revision": revision,
        "comparisons": comparisons,
        "joint_confidence": 1 - policy["alpha"],
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("cuda", type=Path)
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = POLICY.read_bytes()
    record = qualify(
        {"per-electron": args.cpu, "cuda": args.cuda},
        json.loads(raw),
        hashlib.sha256(raw).hexdigest(),
        args.revision,
    )
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
