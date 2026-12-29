"""Admit attempt evidence and audit the original sealed campaign inventory."""

import math

import numpy as np

from pyrite._util.hashing import canonical_json_digest, file_sha256
from pyrite.perf._reliable_precision import (
    analyze_reliable_precision,
    realization_variance_calibration,
    replay_reliable_precision,
)

from .protocol import open_seal, read_json
from .spectral_readback import check_centers, check_omission, read_fields, scores
from .timing import timing_contrast


def acquisition_rows(run, offsets, contract, repeat, *, spectra):
    path = run / "acquisition.json"
    inventory, acquired = {}, []
    if not path.exists():
        return acquired, inventory
    inventory[path.name] = file_sha256(path)
    acquisition = read_json(path)
    if list(acquisition) != [str(i + 1) for i in range(len(acquisition))] or len(acquisition) > len(
        offsets
    ):
        raise ValueError(f"invalid acquisition prefix: {run}")
    campaign = contract["campaigns"][repeat]
    observables = contract["request"].get("observable_readback")
    elapsed = 0.0
    for index, step in enumerate(acquisition.values()):
        record, worker = step["record"], step["worker"]
        if not math.isfinite(step["elapsed_s"]) or step["elapsed_s"] <= elapsed:
            raise ValueError(f"invalid acquisition time: {run}")
        elapsed = step["elapsed_s"]
        if not (
            record["stream"]
            == record["matched_output"]["stream"]
            == worker["stream"]
            == campaign["streams"][index]
            and record["draws"] == worker["draws"] == campaign["draws"]
            and record["unit"] == campaign["unit"]
        ):
            raise ValueError(f"acquisition differs from frozen stream or unit: {run}/{index + 1}")
        fields = {}
        for label, evidence in (("full", record), ("output", record["matched_output"])):
            digest = evidence["spectrum_sha256"]
            name = f"{offsets[index]}-{label}.npz"
            if digest != worker["sha256"][label]:
                raise ValueError(f"acquisition and worker digest differ: {run}/{name}")
            if spectra:
                fields[label] = read_fields(run / name, digest)
                if scores(fields[label], observables) != evidence["scores"]:
                    raise ValueError(f"acquisition score differs from readback: {run}/{name}")
            inventory[name] = digest
        if spectra and "continuum" in contract["request"]["matched_sample_policy"]["output"]:
            check_omission(fields["full"], fields["output"])
        memory = run / "memory" / f"{index + 1}.json"
        if memory.exists():
            inventory[f"memory/{memory.name}"] = file_sha256(memory)
        acquired.append(record)
    return acquired, inventory


def attempt_evidence(run, offsets, contract, repeat, *, spectra=True, filename="attempt.json"):
    acquired, inventory = acquisition_rows(run, offsets, contract, repeat, spectra=spectra)
    path = run / filename
    report = read_json(path)
    inventory[filename] = file_sha256(path)
    records = report["realizations"]
    if report["campaign"] != repeat or records != acquired[: len(records)]:
        raise ValueError(f"attempt differs from acquisition prefix: {run}")
    replay = replay_reliable_precision(contract, report)
    if replay["status"] == "success":
        digest = replay["output_sha256"]
        if spectra:
            observables = contract["request"]["observable_readback"]
            values = scores(read_fields(run / "pooled.npz", digest), observables)
            centers = {
                name: np.mean([row["matched_output"]["scores"][name] for row in records])
                for name in values
            }
            check_centers(values, centers, observables)
        inventory["pooled.npz"] = digest
    return report, inventory, replay


def admit_completed(run, seal_sha, contract, repeat, offsets):
    receipt = read_json(run / "complete.json")
    if receipt["seal_sha256"] != seal_sha:
        raise ValueError(f"completed attempt belongs to a different seal: {run}")
    report, inventory, _ = attempt_evidence(run, offsets, contract, repeat, spectra=False)
    if inventory != receipt["artifacts"]:
        raise ValueError(f"completed artifact digest differs from receipt: {run}")
    for name, digest in inventory.items():
        if name.endswith(".npz") and file_sha256(run / name) != digest:
            raise ValueError(f"completed artifact digest mismatch: {run}/{name}")
    return report, inventory


def summarize(contract, attempts, costs, *, all_looks=False):
    result = analyze_reliable_precision(contract, attempts, one_time_costs_s=costs)
    evidence = {row["campaign"]: row["realizations"] for row in attempts}
    calibration = {
        f"look{i}": realization_variance_calibration(contract, evidence, look_index=i)
        for i in range(len(contract["looks"]) if all_looks else 1)
    }
    result["variance_calibration"] = calibration if all_looks else calibration["look0"]
    return result


def audit(root):
    seal = open_seal(root)
    costs = dict(
        joint_warmup=sum(session.get("warmup_seconds", 0) for session in session_records(root)),
        fixed_budget_reference_process=seal["reference_process_s"],
    )
    results = {}
    for arm, contract in seal["contracts"].items():
        attempts, inventory = [], {}
        for repeat, offsets in seal["plan"][arm].items():
            run = root / f"{repeat}-{arm}"
            if not run.exists():
                continue
            report, files = admit_completed(run, seal["sha256"], contract, repeat, offsets)
            attempts.append(report)
            inventory.update({f"{run.name}/{key}": value for key, value in files.items()})
        result = summarize(contract, attempts, costs)
        result.update(
            artifact_inventory_sha256=canonical_json_digest(inventory),
            attempts_observed=len(attempts),
        )
        results[arm] = result
    interruptions = [
        read_json(path) for path in sorted((root / "interruptions").glob("*/interruption.json"))
    ]
    report = dict(
        seal_sha256=seal["sha256"],
        arms=results,
        sessions=session_records(root),
        interruptions=interruptions,
    )
    if plan := seal.get("timing_contrast"):
        report["timing_contrast"] = timing_contrast(plan, results)
    return report


def session_records(root):
    return [read_json(path) for path in sorted((root / "sessions").glob("*.json"))]
