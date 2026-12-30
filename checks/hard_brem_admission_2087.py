"""Replay the sealed #2087 CUDA cone screen from complete incident families.

Use the parent of the three Slurm task directories for 25757 (tier A)
or 28076 (tier B). A valid rejection is a measurement. Missing or
inconsistent evidence aborts the replay.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.stats import t

from pyrite._util.hashing import canonical_json_digest, file_sha256
from pyrite.perf._reliable_replicates import _statistic

REVISION = "5c5d6c4feadb408c16c96638a0594d6b2355404d"
GRID = "093aec06a8944961457d0b848b10e5684f4c8eb4d246b02d9fd3968b785642c5"
PROVENANCE = {
    f"code_revision: {REVISION}",
    "code_dirty: False",
    "code_digest: 37845826749e1a823bc2134da51635532ebf94b855fac15cd413d2a48c4a49dd",
    "code_tables_digest: d642892b4ce283bdc555fd1dfbff741d3d366476f9c3f00773b84a2a882ffcf6",
    "6e523a32226a2c2065ef8f9ecea188fa8fb9b4292c7d23278bd12ed6c34757da  pixi.lock",
}
SEEDS = (20872001, 30872001, 40872001)
LOOKS = (262144, 524288)
EDGES = np.array([5e6, 10e6, 15e6, 20e6])
BANDS = ("5–20 MeV", "5–10 MeV", "10–15 MeV", "15–20 MeV")
# Each screen retains the original four-look multiplicity budget.
ALPHA = 0.01 / (len(BANDS) * 4)
TARGET = dict(min_realizations=2, max_centered_variance_share=0.35)


class Screen(NamedTuple):
    """Frozen acquisition design and receipts in Slurm array order."""

    tier: str
    job: int
    seeds: tuple[int, int, int]
    looks: tuple[int, int]
    block: int
    cap_s: int
    inputs: str
    results: tuple[str, str, str]
    # A separate Slurm receipt and allocation budget in GPU-seconds when frozen.
    allocation: tuple[str, int] | None = None


TIER_A = Screen(
    tier="A",
    job=25757,
    seeds=SEEDS,
    looks=LOOKS,
    block=512,
    cap_s=2600,
    inputs="07f40493a7587ef4c8a34e2354046602c29b37594b41aa3f8e92bed3c7d626b5",
    results=(
        "7905aefd4ed589f6f37d89e4ae1669c7282533e004a01650e66c6923e79234b7",
        "cd16f39e6915b83ef1d5c8930fea12b653dd46a7b486536b94afde290aef990f",
        "8e255823839aa7921aa55f3e0157f014926f4563651f8c4b7c2bb8a71382d951",
    ),
)


TIER_B = Screen(
    tier="B",
    job=28076,
    seeds=(20873001, 30873001, 40873001),
    looks=(786432, 1048576),
    block=1024,
    cap_s=4050,
    inputs="89f817576f00ea3f6b449dacf5ec45ef51a1f9bb9342c695d087ea9d629bf741",
    results=(
        "6b4c14a8b08f48021540bc471ed7310b95821fed84d7488e653167828f9bd255",
        "e5ef6928ff7cd7708c75601a3e2caf83f9cd421b098601290decc175b9eee8bf",
        "d44a0a768b23f898ec27e6f8bbc17f4e80e4905d8f88a2366d8b8562f9712e82",
    ),
    allocation=("d3d2a4be390fcccfcc8e9ad82a2e64e8790e0ae66d2c5f118d70eee5d5bd53fc", 3 * 70 * 60),
)


def _check_digest(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"digest mismatch for {path}")


def _check_manifest(path, digest):
    _check_digest(path, digest)
    entries = {}
    for line in path.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        _check_digest(path.parent / name, expected)
        entries[name] = expected
    return entries


def root_scores(path, roots, grid_sha256):
    """Preserve the separate contiguous integrated array used by the scorer."""
    with np.load(path, allow_pickle=False) as data:
        band = data["integrated"]
        bins = data["resolved"]
        grid = data["scorer_grid_eV"]
    if canonical_json_digest(grid.tolist()) != grid_sha256:
        raise ValueError("unexpected scoring grid")
    if band.shape != (roots,) or bins.shape != (roots, 3):
        raise ValueError("expected one band and three resolved masses per root")
    for values in (band, bins):
        if values.dtype != np.float64 or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("expected finite nonnegative FP64 root scores")
    # Same roundoff criterion as the archived #1902 scorer.
    if not np.allclose(bins.sum(axis=1), band, rtol=1e-8, atol=1e-24):
        raise ValueError("resolved masses differ from the band for an incident family")
    return band, bins


def readback_debit(path, band, bins):
    """Check the actual spectrum against the prefix before debiting the round trip."""
    means = bins.mean(axis=0)
    widths = np.diff(EDGES)
    with np.load(path, allow_pickle=False) as spectrum:
        if not np.array_equal(spectrum["energy_edges_eV"], EDGES):
            raise ValueError("unexpected bin edges")
        density = spectrum["bin_mean_photons_per_eV_sr_root"]
    if not np.array_equal(density, means / widths):
        raise ValueError("written density differs from its root prefix")
    output = density * widths
    return np.abs(np.r_[output.sum(), output] - np.r_[band.mean(), means])


def assess(values, *, allowance, debit, analog=None, alpha=ALPHA):
    """Evaluate one whole-root column. The analog comparator is in allowance units."""
    if not (np.isfinite([allowance, debit]).all() and allowance > 0 and debit >= 0):
        raise ValueError("invalid calibration or numerical debit")
    stats = _statistic(values, TARGET, alpha)
    mean = stats["interval_center"]
    share = stats["tail_evidence"]["max_centered_variance_share"]
    vov = stats["variance_statistic"]
    if stats["half_width"] is None or share is None:
        return dict(mean=mean, failed=["unresolved variance"])

    n = values.size
    centered = np.abs(values - mean)
    largest = int(centered.argmax())
    fraction = (stats["half_width"] + debit) / allowance
    failed = []
    if fraction > 1:
        failed.append("width")
    if vov > 0.25:
        failed.append("vov")
    if not stats["tail_pass"]:
        failed.append("share")
    row = dict(
        mean=mean,
        se=float(values.std(ddof=1) / np.sqrt(n)),
        guarded_vov=vov,
        centered_variance_share=share,
        largest_centered_root_ordinal=largest + 1,
        largest_root_shift_over_allowance=float(centered[largest] / n / allowance),
        allowance_fraction=fraction,
        numerical_debit=debit,
        failed=failed,
    )
    if analog is not None:
        if not np.isfinite(analog).all() or analog[1] < 0:
            raise ValueError("invalid analog comparison")
        delta = mean / allowance - analog[0]
        spread = t.ppf(1 - alpha / 2, n - 1) * np.hypot(row["se"] / allowance, analog[1])
        row.update(analog_delta_over_allowance=delta, combined_half_width_over_allowance=spread)
        if abs(delta) + spread > 1:
            failed.append("analog")
    return row


def _check_attempt(directory, report, seed, screen):
    if (directory / "exits.tsv").read_text().split() != [str(seed), "0"]:
        raise ValueError("missing or unsuccessful scorer exit")
    if "RTX 5080" not in (directory / "device.csv").read_text():
        raise ValueError("unexpected GPU")
    if not PROVENANCE.issubset((directory / "provenance.txt").read_text().splitlines()):
        raise ValueError("unexpected science deployment, tables or lock")
    _check_digest(directory / "launcher.sbatch", file_sha256(directory / "screen.sbatch"))
    expected = dict(
        arm="cone",
        backend="cuda",
        real_dtype="float64",
        seed=seed,
        revision=REVISION,
        units="photons/sr/original root",
        grid_sha256=GRID,
        bin_edges_eV=EDGES.tolist(),
        block=screen.block,
        roots=screen.looks[-1],
    )
    if (
        any(report[key] != value for key, value in expected.items())
        or report["counts"]["copies"] <= 0
        or report["counts"]["primary_rows"] <= 0
    ):
        raise ValueError("unexpected transport, score or stream identity")
    if tuple(row["roots"] for row in report["looks"]) != screen.looks:
        raise ValueError("incomplete or reordered looks")
    times = [
        0,
        *(row["acquisition_seconds"] for row in report["looks"]),
        report["process_through_write_s"],
    ]
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("invalid through-write timing")


def _compare_audit(row, archived):
    # Preserve the frozen replay tolerance for reductions. Decisions, root
    # ordinals and readback debits must agree exactly.
    for field in (
        "mean",
        "se",
        "guarded_vov",
        "centered_variance_share",
        "allowance_fraction",
        "analog_delta_over_allowance",
        "combined_half_width_over_allowance",
        "largest_root_shift_over_allowance",
    ):
        np.testing.assert_allclose(row[field], archived[field], rtol=1e-13, atol=0)
    # The archived scorer reports the analog comparison separately.
    passed = row["failed"] in ([], ["analog"])
    if (
        row["largest_centered_root_ordinal"] != archived["largest_centered_root_ordinal"]
        or archived["passed"] != passed
        or archived["analog_consistent"] != ("analog" not in row["failed"])
    ):
        raise ValueError("whole-family replay differs from the archived decision")


def _replay(directory, seed, inputs, results, screen):
    run = directory / "run"
    report = json.loads((run / "report.json").read_text())
    _check_attempt(directory, report, seed, screen)
    calibration = json.loads((directory / "calibration-22294.json").read_text())
    scales = calibration["scales"]
    if tuple(row["observable"] for row in scales) != BANDS:
        raise ValueError("unexpected calibration order")
    analog = json.loads((directory / "analog.json").read_text())
    audit = json.loads((directory / "audit.json").read_text())
    inventory = {name[4:]: digest for name, digest in results.items() if name.startswith("run/")}
    if (
        audit["calibration_sha256"] != inputs["calibration-22294.json"]
        or audit["inventory_sha256"] != canonical_json_digest(inventory)
        or inventory["whole-roots.npz"] != report["root_scores_sha256"]
    ):
        raise ValueError("audit does not identify these roots and calibration")
    band, bins = root_scores(run / "whole-roots.npz", report["roots"], GRID)
    elapsed = report["process_through_write_s"]
    looks = {}
    for look in report["looks"]:
        n = look["roots"]
        path = run / f"spectrum-{n}.npz"
        if inventory[path.name] != look["spectrum_sha256"]:
            raise ValueError("spectrum digest differs from its report")
        debit = readback_debit(path, band[:n], bins[:n])
        np.testing.assert_array_equal(debit, look["numerical_debit"])
        rows = {}
        for index, values in enumerate((band, *bins.T)):
            name = BANDS[index]
            row = assess(
                values[:n],
                allowance=scales[index]["absolute_allowance"],
                debit=float(debit[index]),
                analog=(analog["mean"][index], analog["se"][index]),
            )
            _compare_audit(row, audit["looks"][str(n)]["observables"][name])
            rows[name] = row
        looks[n] = rows
    passed = elapsed <= screen.cap_s and all(
        not row["failed"] for rows in looks.values() for row in rows.values()
    )
    if (
        audit["tier_passed"] != {screen.tier: passed}
        or audit["seed"] != seed
        or audit["elapsed_through_write_s"] != elapsed
        or audit["counts"] != report["counts"]
    ):
        raise ValueError(f"inconsistent tier {screen.tier} decision")
    return dict(
        seed=seed,
        root_scores_sha256=report["root_scores_sha256"],
        passed=passed,
        through_write_s=elapsed,
        within_budget=elapsed <= screen.cap_s,
        counts=report["counts"],
        looks=looks,
    )


def _allocated_hours(path, job, attempts, allocation):
    """Count the whole single-GPU allocation, including setup and post-write audit."""
    digest, limit_s = allocation
    _check_digest(path, digest)
    rows = csv.DictReader(path.read_text().splitlines(), delimiter="|")
    total_s = 0
    for index, (row, attempt) in enumerate(zip(rows, attempts, strict=True)):
        elapsed = int(row["ElapsedRaw"])
        if (
            row["JobID"] != f"{job}_{index}"
            or row["State"] != "COMPLETED"
            or row["ExitCode"] != "0:0"
            or "gres/gpu=1" not in row["AllocTRES"].split(",")
            or elapsed + 1 < attempt["through_write_s"]  # Slurm reports whole seconds.
        ):
            raise ValueError("unexpected Slurm allocation or incomplete task")
        total_s += elapsed
    if total_s > limit_s:
        raise ValueError("allocation including overhead exceeds the frozen GPU budget")
    return total_s / 3600


def audit_screen(root, screen=TIER_A):
    """Require all three attempts, including any that failed the first look."""
    attempts = []
    for index, seed in enumerate(screen.seeds):
        directory = root / f"{screen.job}_{index}"
        inputs = _check_manifest(directory / "SHA256SUMS", screen.inputs)
        results = _check_manifest(directory / "RESULT-SHA256", screen.results[index])
        attempts.append(_replay(directory, seed, inputs, results, screen))
    report = dict(
        revision=REVISION,
        input_manifest_sha256=screen.inputs,
        result_manifest_sha256=screen.results,
        admitted=all(row["passed"] for row in attempts),
        recurring_gpu_hours=sum(row["through_write_s"] for row in attempts) / 3600,
        attempts=attempts,
    )
    if screen.allocation is not None:
        report["allocated_gpu_hours"] = _allocated_hours(
            root / "sacct.txt", screen.job, attempts, screen.allocation
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    screens = {s.tier: s for s in (TIER_A, TIER_B)}
    parser.add_argument("--tier", choices=screens, default="A", help="Sealed screen (default A)")
    args = parser.parse_args()
    print(json.dumps(audit_screen(args.archive, screens[args.tier]), indent=2, allow_nan=False))
