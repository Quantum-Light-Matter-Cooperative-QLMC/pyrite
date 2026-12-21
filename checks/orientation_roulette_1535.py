"""Remote CPU pilot for fixed-grid crystal variance reduction (#1535).

Run with --energy-keV 30, 300 (HOPG) or 5000 (thick h-BN control).
Report the cost of reducing the independent-seed variance of a sample
mean, relative to the analog mean squared. At fixed population, time
times variance estimates the cost of equal absolute precision under
independent replication. The projection assumes negligible bias. Keep
paired differences and raw observations for judging that assumption.
No production verdict or adaptive coverage claim.
"""

import argparse
import json
import resource
from itertools import chain
from pathlib import Path
from time import perf_counter

import numpy as np

from pyrite._cone_splitting import ConeSplitting
from pyrite._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette
from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.config import FiberAverage
from pyrite.detectors import EnergyBins
from pyrite.montecarlo.case import Case
from pyrite.montecarlo.runner import run_case
from pyrite.montecarlo.spectrum.cxr.fiber import FiberCXRModel

ARMS = ("analog", "split", "combined", "roulette")
HISTORY_ROUTES = ("roll", "roll-mc", "joint")
FIBER_ROUTES = ("fiber", "fiber-mc", *HISTORY_ROUTES)


def scene(energy, route, n):
    thick = energy == 5000
    if thick and route != "control":
        raise ValueError("5 MeV h-BN is a perfect-crystal control only")
    sweep = Sweep(
        material="hbn" if thick else "hopg",
        beam=BeamSpec(energy_keV=float(energy)),
        tilt_deg=10.0 if thick else 30.0,
        tilt_azim_deg=100.0 if thick else 0.0,
        thickness_ang=1e7 if thick else 1e4,
        n_families=2,
        n_electrons=n,
        n_electrons_brem=n,
        energy_bins=EnergyBins(cxr=np.arange(200.0, 12000.0, 10.0)),
        mosaic=route in ("mc", "mc-sampled", "fiber-mc", "roll-mc", "joint"),
        mosaic_route="mc-sampled" if route in ("mc-sampled", "joint") else "mc",
        mosaic_nodes=2,
    )
    case = dict(build_cases(sweep, n_electrons=n, n_electrons_brem=n)[0])
    case["line_quadrature"] = "bin-mean"
    if route in FIBER_ROUTES:
        sampling = "history" if route in HISTORY_ROUTES else "quadrature"
        model = FiberCXRModel.from_numerics(
            FiberAverage(cutoff_invang=4, azimuth_count=2, roll_sampling=sampling)
        )
        case["cxr_fiber"] = model.case_record()
    return case


def measure(base, arm, seed):
    case = {**base, "seed": seed}
    if arm in ("split", "combined"):
        thick = case["E0_keV"] == 5000
        case["cone_split"] = ConeSplitting(
            cone_factor=2.0 if thick else 1.0,
            target_weight=0.01 if thick else 0.05,
            min_energy_fraction=0.4 if thick else 0.0,
        ).to_dict()
    if arm in ("roulette", "combined"):
        policy = LineRoulette(floor=0.5, pilot_histories=max(2, case["Ne"] // 8))
        case["line_roulette"] = policy.to_dict()
        if arm == "combined":
            case["line_roulette"]["model"] = SPLIT_ROULETTE_MODEL
    request = Case(**case)
    start = perf_counter()
    result = run_case(request, transport_core="per-electron")
    elapsed = perf_counter() - start
    grid = np.asarray(result["E_grid"])
    spec = np.asarray(result["spec"])
    # Uniform bin means. Report band moments only, including overlapping peaks.
    weight = spec * (grid[1] - grid[0])
    total = float(weight.sum())
    if not total > 0:
        raise ValueError("no line signal in the chosen band")
    center = float(weight @ grid / total)
    # Unlike yield_band, these are whole-profile masses. Compare roulette
    # with its own unthinned screen, conditional on this transport and seed.
    screen = result.get("line_roulette")
    audit = {}
    if screen is not None:
        n = case["Ne"]
        audit = dict(
            mass_error=(screen["line_mass_estimate"] - screen["line_mass_analog"]) / n,
            predicted_variance=screen["added_mass_variance"] / n**2,
        )
    return dict(
        arm=arm,
        seed=seed,
        seconds=elapsed,
        copies=result.get("cone_split", {}).get("copies", 0),
        at_floor=result.get("line_roulette", {}).get("primaries_at_floor", 0),
        yield_band=total,
        centroid_eV=center,
        rms_width_eV=float(np.sqrt(weight @ (grid - center) ** 2 / total)),
        spectrum=spec.tolist(),
        **audit,
    )


def _mass_check(sample):
    """Independent-seed residuals for the mean and conditional second moment."""
    errors = np.array([r["mass_error"] for r in sample])
    predicted = np.array([r["predicted_variance"] for r in sample])
    residuals = errors**2 - predicted
    return dict(
        mean_error=float(errors.mean()),
        mean_error_se=float(errors.std(ddof=1) / np.sqrt(len(sample))),
        mean_squared_error=float(np.mean(errors**2)),
        mean_predicted_variance=float(predicted.mean()),
        second_moment_delta=float(residuals.mean()),
        second_moment_se=float(residuals.std(ddof=1) / np.sqrt(len(sample))),
    )


def summary(rows, keys=("yield_band", "centroid_eV", "rms_width_eV")):
    metrics = {}
    for arm in ARMS:
        sample = [r for r in rows if r["arm"] == arm]
        times = [r["seconds"] for r in sample]
        report = dict(seconds=float(np.mean(times)), sd_seconds=float(np.std(times, ddof=1)))
        if "mass_error" in sample[0]:
            report["whole_profile_roulette"] = _mass_check(sample)
        for key in keys:
            values = np.array([r[key] for r in sample])
            reference = np.array([r[key] for r in rows if r["arm"] == "analog"])
            diff = values - reference
            cost = report["seconds"] * values.var(ddof=1)
            report[key] = dict(
                mean=float(values.mean()),
                variance=float(values.var(ddof=1)),
                paired_delta=float(diff.mean()),
                paired_se=float(diff.std(ddof=1) / np.sqrt(len(diff))),
                cost=float(cost),
                projected_gain=(
                    float(metrics["analog"][key]["cost"] / cost)
                    if arm != "analog" and cost > 0
                    else None
                ),
            )
        metrics[arm] = report
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy-keV", type=int, choices=(30, 300, 5000), required=True)
    parser.add_argument(
        "--route", choices=("control", "mc", "mc-sampled", *FIBER_ROUTES), required=True
    )
    parser.add_argument("--histories", type=int, default=128)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument(
        "--first-seed", type=int, default=1, help="First measured seed (0 warms up)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    if args.first_seed < 1:
        parser.error("first measured seed must be positive")
    if args.seeds < 2 or args.histories < 4:
        parser.error("need at least two seeds and four histories")
    base = scene(args.energy_keV, args.route, args.histories)
    rows = []
    measured = range(args.first_seed, args.first_seed + args.seeds)
    for seed in chain((0,), measured):
        for arm in np.roll(ARMS, seed % len(ARMS)).tolist():
            row = measure(base, arm, seed)
            if seed:
                rows.append(row)
        print("completed seed", seed, flush=True)
    metrics = summary(rows)
    payload = dict(
        config=vars(args),
        warmup_seed=0,
        rows=rows,
        metrics=metrics,
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    args.out.write_text(json.dumps(payload, default=str, allow_nan=False))
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
