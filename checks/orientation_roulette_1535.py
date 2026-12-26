"""Remote CPU pilot for fixed-grid crystal variance reduction (#1535).

Run with --energy-keV 30, 300 (HOPG) or 5000 (thick h-BN control).
Report the cost of reducing the independent-seed variance of a sample
mean, relative to the analog mean squared. At fixed population, time
times variance estimates the cost of equal absolute precision under
independent replication. The projection assumes negligible bias. Keep
paired differences and raw observations for judging that assumption.
With --families, time retained transport and full scoring only. Replay
basal and nonbasal lines separately on that transport after timing.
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
from pyrite.montecarlo import runner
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


def _moments(grid, spec):
    """Uniform bin means, including both endpoint bins."""
    weight = spec * (grid[1] - grid[0])
    total = float(weight.sum())
    if not total > 0:
        raise ValueError("no line signal in the chosen band")
    center = float(weight @ grid / total)
    return total, center, float(np.sqrt(weight @ (grid - center) ** 2 / total))


LINE_GROUPS = {"basal": ("002", "004"), "nonbasal": ("100", "101", "102")}


def _record_group(metrics, name, hkls, grid, spectrum):
    metrics[f"{name}_yield"], metrics[f"{name}_centroid_eV"], metrics[f"{name}_rms_eV"] = _moments(
        grid, spectrum
    )
    metrics[f"{name}_hkls"] = hkls


def _family_replay(case, transport, full, *, resolved=False):
    """Replay only the line tally on each closed subset, in a single-process CPU pilot."""
    from unittest.mock import patch

    from pyrite.montecarlo.runner import fiber_emission
    from pyrite.montecarlo.runner.diffracted_brem import case_diffracted_brem
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL

    domain = fiber_emission.fiber_domain(case)
    original = fiber_emission.fiber_lines

    def lines(segs, grid, request, n_hat, layers, groove, Ne, extras, tables):
        args = segs, grid, request, n_hat, layers, groove, Ne, extras, tables
        if (extras[1] or {}).get("mass_only"):
            return original(*args)
        # Scope the subset to line scoring. Continuum and screen see the full model.
        with patch.object(fiber_emission, "fiber_domain", return_value=subset):
            return original(*args)

    grid = np.asarray(full["E_grid"])
    # The runner adds the same diffracted bremsstrahlung to every spec.
    # Its catalog reflections are independent of the fiber partition.
    dbr = case_diffracted_brem(
        case, transport["segs"], grid, transport["n_hat"], transport["Ne_brem"]
    )
    total = dbr.copy()
    metrics = {"dbr_spectrum": dbr.tolist()}
    # At the pilot cutoff there is just one nonzero in-plane shell.
    # Keep both Friedel partners and all six rolls of each reflection.
    groups = {}
    for h, k, ell in domain.hkls:
        family = "basal" if (h, k) == (0, 0) else "nonbasal"
        label = f"{h * h + h * k + k * k}0{abs(ell)}" if resolved else family
        groups.setdefault(label, []).append((h, k, ell))
    spectra = {}
    for name, hkls in groups.items():
        subset = domain.model.domain(hkls)
        with patch.object(fiber_emission, "fiber_lines", lines):
            part = runner._spectrum_case(case, transport)
        for key in ("line_roulette", "cone_split", "brem_lattice_share"):
            if part.get(key) != full.get(key):
                raise ValueError(f"{name} replay changed {key}")
        for key in ("E_grid", "brem", "brem_wide"):
            np.testing.assert_array_equal(part[key], full[key])
        spectrum = np.asarray(part["spec"]) - dbr
        total += spectrum
        spectra[name] = spectrum
        _record_group(metrics, name, subset.hkls, grid, spectrum)
    if resolved:
        for family, labels in LINE_GROUPS.items():
            members = tuple(h for h in domain.hkls if (h[:2] == (0, 0)) == (family == "basal"))
            summed = np.sum([spectra[label] for label in labels], axis=0)
            _record_group(metrics, family, members, grid, summed)
    residual = float(np.max(np.abs(total - full["spec"])) / np.max(full["spec"]))
    if not residual <= FOURIER_RESIDUAL_TOL:
        raise ValueError(f"family sum disagrees with full spectrum: {residual}")
    return dict(family_peak_residual=residual, **metrics)


def pilot_case(base, arm, seed):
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
    return Case(**case)


def measure(base, arm, seed, *, families=False, lines=False):
    request = pilot_case(base, arm, seed)
    start = perf_counter()
    if families or lines:
        transport = runner._transport_case(request, transport_core="per-electron")
        result = runner._spectrum_case(request, transport)
    else:
        result = run_case(request, transport_core="per-electron")
    elapsed = perf_counter() - start
    grid = np.asarray(result["E_grid"])
    spec = np.asarray(result["spec"])
    total, center, width = _moments(grid, spec)
    # Unlike yield_band, these are whole-profile masses. Compare roulette
    # with its own unthinned screen, conditional on this transport and seed.
    screen = result.get("line_roulette")
    audit = _family_replay(request, transport, result, resolved=lines) if families or lines else {}
    if screen is not None:
        n = request["Ne"]
        audit.update(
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
        rms_width_eV=width,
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
    parser.add_argument(
        "--families", action="store_true", help="Replay basal and nonbasal fiber lines after timing"
    )
    parser.add_argument("--lines", action="store_true", help="Resolve five fiber reflection groups")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    if (args.families or args.lines) and args.route not in FIBER_ROUTES:
        parser.error("--families or --lines requires a fiber route")
    if args.first_seed < 1:
        parser.error("first measured seed must be positive")
    if args.seeds < 2 or args.histories < 4:
        parser.error("need at least two seeds and four histories")
    base = scene(args.energy_keV, args.route, args.histories)
    rows = []
    measured = range(args.first_seed, args.first_seed + args.seeds)
    for seed in chain((0,), measured):
        for arm in np.roll(ARMS, seed % len(ARMS)).tolist():
            row = measure(base, arm, seed, families=args.families, lines=args.lines)
            if seed:
                rows.append(row)
        print("completed seed", seed, flush=True)
    keys = ["yield_band", "centroid_eV", "rms_width_eV"]
    if args.families or args.lines:
        parts = list(LINE_GROUPS)
        if args.lines:
            parts.extend(chain.from_iterable(LINE_GROUPS.values()))
        keys.extend(f"{part}_{key}" for part in parts for key in ("yield", "centroid_eV", "rms_eV"))
    metrics = summary(rows, keys)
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
