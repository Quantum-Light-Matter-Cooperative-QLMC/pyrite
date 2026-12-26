"""Audit basal widths from a saved #1535 joint HOPG stopping benchmark.

Use every recorded row up to each arm's own stop. Pool equal-history
spectra by yield, preserving the dispersion of the run centroids. Delete
one whole seed at a time for the jackknife. These are descriptive checks
at the realized counts, with no change to targets or stopping decisions.
Optionally replay one seed on CPU to locate the largest contribution
to each reflection's second central moment on the original 10 eV grid.
With --paired compare complete equal-budget runs to analog, retaining
the same seed pairs for additive moments and nonlinear widths.
Use --include-continuation with --paired to compare every recorded
seed through the cap and holdout, including rows after an early stop.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.orientation_observables_1535 import GRID, WINDOWS, _paired_samples
from checks.orientation_roulette_1535 import ARMS, LINE_GROUPS, _moments, pilot_case, scene
from pyrite._util.hashing import file_sha256
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.cone_split_strata import copy_strata
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from pyrite.montecarlo.runner.fiber_emission import fiber_domain
from pyrite.montecarlo.runner.line_roulette import LineScreen
from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL
from pyrite.validation.check_records import current_revision


def _width_components(rows, label):
    """Combine within-run variances and squared offsets from the pooled centroid."""
    values = np.array(
        [[row[f"{label}_{k}"] for k in ("yield", "centroid_eV", "rms_eV")] for row in rows]
    )
    n = len(rows)
    if (
        n < 2
        or not np.isfinite(values).all()
        or np.any(values[:, 0] <= 0)
        or np.any(values[:, 2] < 0)
    ):
        raise ValueError(f"invalid {label} moments or fewer than two seeds")
    y, c, w = values.T

    def components(weights):
        p = weights / weights.sum()
        between = p * (c - p @ c) ** 2
        return p * w**2 + between, between

    parts, between = components(y)
    variance = parts.sum()
    if variance <= 0:
        raise ValueError(f"undefined {label} shares for zero pooled width")
    # Recenter each replicate. Removing the largest seed can shift the centroid.
    deleted = np.empty(n)
    for i in range(n):
        kept = y.copy()
        kept[i] = 0
        deleted[i] = np.sqrt(components(kept)[0].sum())
    return y, c, w, parts, between, deleted


def widths(rows, label):
    """Report one arm's widths and contribution shares."""
    _, _, w, parts, between, deleted = _width_components(rows, label)
    n = len(rows)
    variance = parts.sum()
    leader = int(parts.argmax())
    return dict(
        mean_rms_eV=float(w.mean()),
        mean_se_eV=0.0 if np.ptp(w) == 0 else float(w.std(ddof=1) / np.sqrt(n)),
        pooled_rms_eV=float(np.sqrt(variance)),
        jackknife_se_eV=float(deleted.std() * np.sqrt(n - 1)),
        between_centroids_fraction=float(between.sum() / variance),
        largest_seed=rows[leader]["seed"],
        largest_share=float(parts[leader] / variance),
    )


def paired_widths(arms, label, center):
    """Contrast each arm with analog, deleting the same seed on both sides."""
    seeds = [r["seed"] for r in arms["analog"]]
    if len(set(seeds)) != len(seeds) or any(
        [r["seed"] for r in rows] != seeds for rows in arms.values()
    ):
        raise ValueError("expected unique paired seeds in identical order")

    def measures(rows):
        y, c, w, parts, _, deleted = _width_components(rows, label)
        return (
            {
                "yield": y,
                "first_moment": y * (c - center),
                "second_moment": y * (w**2 + (c - center) ** 2),
                "mean_rms_eV": w,
            },
            float(np.sqrt(parts.sum())),
            deleted,
        )

    base, pooled, omitted = measures(arms["analog"])
    result = {"center_eV": center, "analog": {k: float(x.mean()) for k, x in base.items()}}
    result["analog"]["pooled_rms_eV"] = pooled
    for arm, rows in arms.items():
        if arm == "analog":
            continue
        metrics, width, deleted = measures(rows)
        report = {}
        for key, values in metrics.items():
            delta = values - base[key]
            squares = (delta - delta.mean()) ** 2
            total = squares.sum()
            report[key] = dict(
                delta=float(delta.mean()),
                se=float(delta.std(ddof=1) / np.sqrt(len(seeds))),
                top_three_variance_share=(
                    float(np.sort(squares)[-3:].sum() / total) if total else None
                ),
            )
        report["pooled_rms_eV"] = dict(
            delta=width - pooled, se=float((deleted - omitted).std() * np.sqrt(len(seeds) - 1))
        )
        result[arm] = report
    return result


def _complete_sample(data, *, include_continuation):
    extra = 0
    if include_continuation:
        extra = data.get("holdout_seeds", 0)
        if "config" in data or extra < 2:
            raise ValueError("continuation requires a timed benchmark with a holdout")
    if "config" in data:
        config = data["config"]
        if not config.get("lines"):
            raise ValueError("fixed pilots require --lines")
        rows, _ = _paired_samples(data, band_only=True)
        return config, rows
    # Never compare truncated prefixes or select a common minimum after stopping.
    expected = list(range(data["first_seed"], data["first_seed"] + data["cap"] + extra))
    rows = []
    for arm in ARMS:
        run = data["arms"][arm]
        sample = run["rows"]
        if include_continuation:
            if not data["minimum"] <= len(sample) <= data["cap"] or (
                len(sample) < data["cap"] and not run["reached"]
            ):
                raise ValueError(f"invalid {arm} stopping prefix")
            sample = sample + run.get("continuation", {}).get("rows", [])
        if [r["seed"] for r in sample] != expected or any(r["arm"] != arm for r in sample):
            raise ValueError(
                "all arms must run to the cap and requested holdout with identical seeds"
            )
        rows.extend(sample)
    return data, rows


def paired_audit(files, *, trace_arm=None, seed=None, include_continuation=False):
    """Use disjoint repeats from one revision, energy and sampling design."""
    arms = {arm: [] for arm in ARMS}
    seen = set()
    cohort = None
    for data in files:
        config, rows = _complete_sample(data, include_continuation=include_continuation)
        energy = config["energy_keV"]
        if energy not in (30, 300) or config["route"] != "joint" or config["histories"] != 128:
            raise ValueError("expected joint HOPG with 128 histories")
        source = "fixed" if "config" in data else "capped"
        if include_continuation:
            source = "continuation"
        identity = (energy, source, config["sha"])
        if cohort is not None and identity != cohort:
            raise ValueError("expected the same energy, sampling design and revision")
        cohort = identity
        seeds = {r["seed"] for r in rows}
        if seen.intersection(seeds):
            raise ValueError("overlapping seed ranges")
        seen.update(seeds)
        for row in rows:
            arms[row["arm"]].append(row)
    if cohort is None:
        raise ValueError("expected at least one complete sample")
    energy, source, sha = cohort
    # Only the center comes from the frozen window. Use the full reflection band.
    groups = {
        label: paired_widths(arms, label, sum(WINDOWS[energy][window]) / 2)
        for label, window in zip(LINE_GROUPS["basal"], ("main", "weak"), strict=True)
    }
    report = dict(energy_keV=energy, source=source, source_sha=sha, seeds=len(seen), groups=groups)
    if trace_arm:
        if seed not in seen:
            raise ValueError("seed outside paired sample")
        row = next(r for r in arms[trace_arm] if r["seed"] == seed)
        report["trace"] = dict(arm=trace_arm, seed=seed, groups=trace(row, energy, 128))
    return report


def audit(data):
    if data["route"] != "joint" or data["energy_keV"] not in (30, 300):
        raise ValueError("expected a joint HOPG stopping benchmark")
    first = data["first_seed"]
    results = {}
    for arm in ARMS:
        run = data["arms"][arm]
        rows = run["rows"]
        n = len(rows)
        if (
            not data["minimum"] <= n <= data["cap"]
            or (n < data["cap"] and not run["reached"])
            or any(row["arm"] != arm or row["seed"] != first + i for i, row in enumerate(rows))
        ):
            raise ValueError(f"invalid {arm} stopping prefix")
        groups = {}
        for label in LINE_GROUPS["basal"]:
            key = f"{label}_rms_eV"
            saved = run["metrics"][key]
            group = widths(rows, label)
            np.testing.assert_allclose(
                [group["mean_rms_eV"], group["mean_se_eV"]],
                [saved["mean"], saved["se"]],
                rtol=1e-12,
                atol=0,
            )
            groups[label] = dict(group, mean_target_eV=data["targets"][key])
        results[arm] = dict(seeds=n, reached=run["reached"], groups=groups)
    return results


def _weights(batch, row, n):
    """Replay the full screen once before restricting the diagnostic to basal lines."""
    if batch.case.get("line_roulette") is None:
        return np.ones(n)
    screen = LineScreen(batch.case, n)
    screen.score(batch)
    record = screen.record()
    if record["primaries_at_floor"] != row["at_floor"]:
        raise ValueError("roulette population changed on replay")
    np.testing.assert_allclose(
        (record["line_mass_estimate"] - record["line_mass_analog"]) / n,
        row["mass_error"],
        rtol=1e-9,
        atol=1e-12 * record["line_mass_analog"] / n,
    )
    return screen.kept / screen.probability


def _primary_bins(batch, case, weights):
    """Exact profile integrals over the bins, including both endpoint bins."""
    n = len(weights)
    bands = tuple(zip(GRID - 5, GRID + 5, strict=True))

    def bins(segments, count):
        audit = dict(
            start_eV=GRID[0],
            stop_eV=GRID[-1],
            n_electrons=count,
            mass_only=True,
            spectral_bands_eV=bands,
        )
        with np.errstate(over="ignore"):
            runner._cxr_for_segments(
                segments, GRID, case, batch.n_hat, None, None, Ne=count, truncation_audit=audit
            )
        if "electron_spectral_mass" not in audit:
            return np.zeros((count, len(GRID)))
        return np.asarray(audit["electron_spectral_mass"]).T

    primaries = bins(batch.segments, n)
    copies = np.zeros_like(primaries)
    for scale, view, count in copy_strata(batch.segments, n):
        # copy_strata scales a normalized score. Here the audit is still a sum.
        np.add.at(copies, view["_mosaic_copy_parents"], bins(view, count) * (scale * n / count))
    factor = weights[:, None] / n
    return (primaries + copies) * factor, copies * factor


def trace(row, energy, histories):
    """Replay one measured seed using the same orientation and copy addresses."""
    case = pilot_case(scene(energy, "joint", histories), row["arm"], row["seed"])
    tp = runner._transport_case(case, transport_core="per-electron")
    np.testing.assert_array_equal(tp["E_grid"], GRID)
    segs = tp["segs"]
    if len(segs.get("cone_split", {}).get("parent", ())) != row["copies"]:
        raise ValueError("copy population changed on replay")
    batch = EmissionBatch(segs, GRID, case, tp["n_hat"], electron_limit=histories)
    weights = _weights(batch, row, histories)
    domain = fiber_domain(case)
    # History roll acts only on nonbasal lines. Keep both Friedel partners,
    # projected thermal factors and the original sampled mosaic tilt sequence.
    basal = dict(case, B_ang2=domain._thermal_lookup().__getitem__, surface_hkl=(0, 0, 1))
    basal.pop("cxr_fiber")
    result = {}
    for label in LINE_GROUPS["basal"]:
        hkls = [h for h in domain.hkls if h[:2] == (0, 0) and abs(h[2]) == int(label)]
        mass, copies = _primary_bins(batch, dict(basal, hkl_list=hkls), weights)
        total, center, width = _moments(GRID, mass.sum(axis=0) / 10)
        saved = [row[f"{label}_{key}"] for key in ("yield", "centroid_eV", "rms_eV")]
        np.testing.assert_allclose([total, center, width], saved, rtol=FOURIER_RESIDUAL_TOL, atol=0)
        offset = (GRID - center) ** 2
        contributions = mass @ offset
        i = int(contributions.argmax())
        moment = contributions.sum()
        result[label] = dict(
            rms_eV=width,
            primary=i,
            yield_share=float(mass[i].sum() / total),
            moment_share=float(contributions[i] / moment),
            primary_copies_share=float(copies[i] @ offset / moment),
            all_copies_share=float(copies.sum(axis=0) @ offset / moment),
            largest_moment_bin_eV=float(GRID[np.argmax(mass[i] * offset)]),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", type=Path, nargs="+")
    parser.add_argument("--paired", action="store_true", help="Compare complete runs with analog")
    parser.add_argument(
        "--include-continuation",
        action="store_true",
        help="With --paired, include all later rows through the end of the holdout",
    )
    parser.add_argument("--trace", choices=ARMS, help="Replay this arm with --seed")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if (args.trace is None) != (args.seed is None):
        parser.error("supply --trace and --seed together")
    if args.include_continuation and not args.paired:
        parser.error("--include-continuation requires --paired")
    if args.paired:
        report = paired_audit(
            (json.loads(path.read_text()) for path in args.benchmarks),
            trace_arm=args.trace,
            seed=args.seed,
            include_continuation=args.include_continuation,
        )
        report.update(sha256=[file_sha256(p) for p in args.benchmarks], revision=current_revision())
        print(json.dumps(report, allow_nan=False))
        return
    if len(args.benchmarks) != 1:
        parser.error("multiple inputs require --paired")
    benchmark = args.benchmarks[0]
    data = json.loads(benchmark.read_text())
    report = dict(
        arms=audit(data),
        energy_keV=data["energy_keV"],
        first_seed=data["first_seed"],
        histories=data["histories"],
        source_sha=data["sha"],
        sha256=file_sha256(benchmark),
        revision=current_revision(),
    )
    if args.trace:
        rows = data["arms"][args.trace]["rows"]
        idx = args.seed - data["first_seed"]
        if not 0 <= idx < len(rows):
            parser.error("seed outside measured arm prefix")
        report["trace"] = dict(
            arm=args.trace,
            seed=args.seed,
            groups=trace(rows[idx], data["energy_keV"], data["histories"]),
        )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
