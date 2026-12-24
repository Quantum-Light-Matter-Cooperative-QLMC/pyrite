"""Reproduce the six-scene #1666 D/SS exploratory profile index without simulation."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from precision_plan import assemble_spectral_population

from pyrite._util.hashing import canonical_json_digest, file_sha256
from pyrite.perf._spectral_primary import admit_populations, merge_population, population_statistics

INVENTORY = "aa42c09b62c3d999b0f2629fe1818acd0975ad5bfb956f582541c65f512c2a8b"


def read(path):
    return json.loads(path.read_text())


def verified_attempts(root):
    """Select only attempts named in the pinned archive, including startup failures."""
    manifest = root / "SHA256SUMS.all"
    if file_sha256(manifest) != INVENTORY:
        raise ValueError("expected the original six-scene archive inventory")
    attempts = []
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if file_sha256(path) != digest:
            raise ValueError(f"archive checksum mismatch: {name}")
        if path.name in ("pyrite.json", "geant4.json") and path.parent.parent == root:
            attempts.append(path.parent)
    return sorted(attempts)


def profile(directory, plan, pop):
    engine = pop["arm"]
    base = directory / "attempt" if engine == "geant4" else directory
    run = read(base / "run.json")
    assembled = assemble_spectral_population(plan / f"{engine}.json", [base / "run.json"])
    if assembled != read(directory / "assembled.json"):
        raise ValueError(f"profiling assembly changed: {directory}")
    if engine == "geant4":
        log = base / "run/raw.log"
        if (
            file_sha256(log) != run["raw_log_sha256"]
            or "generator=AngularGen2BS" not in log.read_text()
        ):
            raise ValueError("missing effective 2BS audit")
    elif (
        run["forward_rule_sha256"] != file_sha256(plan / "rule.json")
        or run["timing_comparison_eligible"]
    ):
        raise ValueError("unexpected scoring rule or timing eligibility")
    evidence = merge_population(pop, [read(base / "run.primary.json")])
    stats = population_statistics(evidence, elapsed_s=assembled["elapsed_s"])
    summary = dict(
        status="profiling-only",
        n=stats["n"],
        warmup_n=run["warmup_histories"],
        warm_s=assembled["elapsed_s"],
        seed=run["shard"]["seed"] if engine == "geant4" else run["seed"],
        executable_sha256=run.get("executable_sha256"),
        table_audit_sha256=canonical_json_digest(run["table_audit"])
        if engine == "pyrite"
        else None,
        rule_sha256=run.get("forward_rule_sha256"),
        scoring_s=run.get("work", {}).get("warm", {}).get("scoring_s"),
        host_bytes=assembled["peak_memory_bytes"],
        device_bytes=assembled["peak_device_bytes"],
        runtime_sha256=assembled["runtime_sha256"],
        evidence_sha256=evidence["sha256"],
    )
    for i, field in enumerate(pop["exact"]):
        summary[field] = stats["mean"][i]
        summary[f"{field}_se"] = math.sqrt(stats["variance_mean"][i])
        summary[f"{field}_zeros"] = evidence["moments"]["zeros"][i]
        for name, value in stats["diagnostics"][field].items():
            summary[f"{field}_{name}"] = value
    return summary, stats


def spectrum(pop, stats, energy):
    edges = pop["edges_keV"]
    offset = len(pop["exact"])
    scores = stats["mean"][offset:].reshape(2, -1)
    errors = np.sqrt(stats["variance_mean"][offset:]).reshape(2, -1)
    if not np.allclose(scores.sum(axis=1), stats["mean"][:offset], rtol=1e-12, atol=0):
        raise ValueError("fine spectra disagree with exact escape totals")
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        yield dict(
            bin=i,
            lo_keV=lo,
            hi_keV=hi,
            lo_fraction=lo / energy,
            hi_fraction=hi / energy,
            count=scores[0, i],
            count_se=errors[0, i],
            energy_keV=scores[1, i],
            energy_se_keV=errors[1, i],
        )


def review(root):
    attempts, spectra, populations = [], [], []
    for directory in verified_attempts(root):
        arm, index, _job = directory.name.split("-")
        plan = root / "plan" / index
        request = read(plan / "request.json")
        pop = read(plan / f"{arm}.json")
        if (
            read(directory / f"{arm}.json") != pop
            or pop["scene"] != request["request_sha256"]
            or pop["edges_keV"] != request["fine_edges_keV"]
        ):
            raise ValueError(f"request or population changed: {directory}")
        energy = request["scene"]["energy_keV"]
        key = dict(
            attempt=directory.name,
            arm=arm,
            material=request["scene"]["material"],
            beam_keV=energy,
            repeat=pop["namespace"].split("/")[-1],
        )
        row = dict(key, request_sha256=pop["scene"], population_sha256=pop["sha256"])
        if not (directory / "assembled.json").exists():
            log = root / f"pyrite-22850_{index}.log"
            if arm != "pyrite" or "Failed to find CUDA headers" not in log.read_text():
                raise ValueError(f"unaccounted attempt: {directory}")
            row.update(status="failed-cuda-headers")
        else:
            summary, stats = profile(directory, plan, pop)
            row.update(summary)
            populations.append(pop)
            spectra.extend(
                dict(key, request_sha256=pop["scene"], **bin_row)
                for bin_row in spectrum(pop, stats, energy)
            )
        attempts.append(row)
    if (len(attempts), len(populations), len(spectra)) != (54, 36, 36 * 256):
        raise ValueError("incomplete six-scene profile inventory")
    admit_populations(*populations)
    return attempts, spectra


def residuals(spectra):
    """Align by request and repeat label. The two populations are independent."""
    pairs = {}
    for row in spectra:
        key = row["request_sha256"], row["repeat"], row["bin"]
        pair = pairs.setdefault(key, {})
        if row["arm"] in pair:
            raise ValueError("duplicate profile for a request, repeat and bin")
        pair[row["arm"]] = row
    for pair in pairs.values():
        left, right = pair["pyrite"], pair["geant4"]
        yield dict(
            pyrite=left["attempt"],
            geant4=right["attempt"],
            bin=left["bin"],
            count_difference=left["count"] - right["count"],
            energy_difference_keV=left["energy_keV"] - right["energy_keV"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    attempts, spectra = review(args.archive)
    args.output.mkdir(parents=True)
    checksums = []
    for name, rows in (
        ("attempts.csv", attempts),
        ("spectra.csv", spectra),
        ("residuals.csv", list(residuals(spectra))),
    ):
        path = args.output / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        checksums.append(f"{file_sha256(path)}  {name}\n")
    (args.output / "SHA256SUMS").write_text("".join(checksums))


if __name__ == "__main__":
    main()
