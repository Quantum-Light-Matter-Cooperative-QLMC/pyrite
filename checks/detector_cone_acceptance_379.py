"""Detector-cone splitting end to end through the production run path (#379).

Historical defaults are a 90 degree detector, cone factor 8 and target weight
0.001. Use --detector-deg 15 for #1533 and supply the intended split settings.
Use analog references measured at the same detector angle.

Remote only. Every arm is one production ``run_case`` of a case built by the
default material sweep (``campaign.config.material_sweep`` + ``build_cases``: the
same lowering a profile run uses, so a refused default line bandwidth falls back
and rescores as in production; an explicit policy would re-raise) with the public option's case key ``cone_split = ConeSplitting(...).to_dict()``
(exactly what ``Numerics(cone_split=...)`` lowers), so transport, the adaptive
monitor, grid resolution, every spectrum tally, the line-yield audit and the
provenance record all run as in a user's run.

Modes:

* ``adaptive``: one split run under ``adaptive_precision`` (target RSE on the
  ``cxr`` line monitor plus ``brem``) to ``--max-histories``. Records the
  realized N, stop reason, ``statistics_limited``, the monitor statistics, the
  post-scoring line-yield statistics, the split provenance and wall time. With
  ``--reference cxr=MEAN,CV2`` and an analog full-run timing arm
  (``--analog-ne``) it reports the FOM gain ``CV2_ref t_analog / (CV2_split t_split)``
  per primary as a historical-reference projection. With ``--analog-adaptive``
  it also runs the analog arm to the same target and reports the measured
  time-to-target ratio only if both arms pass their precision guards and, when
  measuring CXR, their post-scoring line-yield audits.
* ``fixed``: analog and split full runs at a fixed N on each seed, arm order
  alternating by seed. Integrated line, brem and characteristic yields per arm
  and seed; per-observable split/analog ratio and a seed-level z (SE from the
  spread of seed values), and a paired ±5% equivalence test. Agreement at 1-2 MeV,
  where analog resolves the cone population. ``--arms analog`` with ``--analog-core lockstep|per-electron``
  scores the analog arm alone on a pinned transport core: under ``auto`` a CPU
  analog arm runs ``lockstep`` while a split arm always runs ``per-electron``,
  so the two cores' analog references can be compared on the same seeds (#1533).

Measurement only; no ledger verdict.

    python checks/detector_cone_acceptance_379.py adaptive --energy-keV 5000 \
        --thickness-ang 1e7 --target-rse 0.1 --max-histories 40000 \
        --reference cxr=5.3e-7,1.9e4 --analog-ne 64 --out out/accept-5mev.json
    python checks/detector_cone_acceptance_379.py fixed --energy-keV 2000 \
        --cone-factor 2 --target-weight 1e-2 --ne 512 --seeds 0 1 2 3 4 5 \
        --out out/agree-2mev.json
"""

import argparse
import dataclasses
import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np

YIELDS = (("cxr", "E_grid", "spec"), ("characteristic", "E_grid", "spec_characteristic"))


def policy(args):
    from pyrite._cone_splitting import ConeSplitting

    return ConeSplitting(
        cone_factor=args.cone_factor,
        min_energy_fraction=args.min_energy_fraction,
        angle_scale=None if math.isinf(args.angle_scale) else args.angle_scale,
        target_weight=args.target_weight,
        max_copies_per_electron=args.max_copies_per_electron,
    )


def build(args, ne, seed, split, precision=None):
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.sweep import build_cases

    sweep = material_sweep(
        args.material,
        thickness_ang=float(args.thickness_ang),
        energy_keV=float(args.energy_keV),
        tilt_deg=float(args.tilt),
        tilt_azim_deg=float(args.azimuth),
        theta_obs_deg=float(args.detector_deg),
    )
    if args.line_resolution is not None:
        # As Numerics(line_resolution=...) lowers it: the bandwidth stays defaulted.
        policy_ = {**(sweep.cxr_grid_policy or {}), "resolution": args.line_resolution}
        sweep = dataclasses.replace(sweep, cxr_grid_policy=policy_)
    case = dict(build_cases(sweep, n_electrons=int(ne), n_electrons_brem=int(ne))[0])
    case["seed"] = int(seed)
    if split:
        option = policy(args)
        option.validate_case(case)
        case["cone_split"] = option.to_dict()
    if precision is not None:
        case["adaptive_precision"] = precision.to_dict()
    return case


def _integral(energy, values):
    values = np.asarray(values, dtype=float)
    return float(np.trapezoid(values, np.asarray(energy, dtype=float))) if values.size else 0.0


def yields(out):
    found = {name: _integral(out[grid], out[key]) for name, grid, key in YIELDS if key in out}
    found["brem"] = _integral(
        out.get("E_grid_brem", out["E_grid"]), out.get("brem_wide", out["brem"])
    )
    return found


def _small(value, depth=0):
    """JSON-safe copy of a record without large arrays."""
    if isinstance(value, dict):
        return {str(k): _small(v, depth + 1) for k, v in value.items() if depth < 6}
    if isinstance(value, (list, tuple)):
        return [_small(v, depth + 1) for v in value[:64]]
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 64 else f"<array {value.shape}>"
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)[:200]


def run_one(case, transport_core="auto", *, spectra_path=None):
    from pyrite._backend import BACKEND
    from pyrite.montecarlo.runner import run_case

    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = run_case(case, record_timing=True, transport_core=transport_core)
        BACKEND.synchronize()
    wall = time.perf_counter() - started
    records = {
        key: _small(value)
        for key, value in out.items()
        if isinstance(value, dict) and key != "timing"
    }
    row = {
        "wall_s": wall,
        "backend": BACKEND.name,
        "device": BACKEND.device.name,
        "phase_s": {
            phase: float(out[key])
            for phase in ("transport", "spectrum")
            if (key := f"_t_{phase}") in out
        },
        "grids": {
            key: {"points": grid.size, "min_eV": float(grid[0]), "max_eV": float(grid[-1])}
            for key in ("E_grid", "E_grid_brem")
            if (grid := out.get(key)) is not None and grid.size
        },
        "spectrum_dtype": str(out["spec"].dtype),
        "yields": yields(out),
        "warnings": sorted({f"{type(w.message).__name__}: {str(w.message)[:300]}" for w in caught}),
        "records": records,
    }
    if spectra_path is not None:
        keys = ("E_grid", "spec", "spec_characteristic", "E_grid_brem", "brem_wide")
        np.savez(spectra_path, **{key: out[key] for key in keys if key in out})
        row["spectra"] = spectra_path.name
    return row


def spectra_path(args, seed, arm):
    if args.save_spectra:
        out = Path(args.out)
        return out.with_name(f"{out.stem}-{seed}-{arm}.npz")
    return None


def adaptive(args, report, save):
    from pyrite._precision import Precision

    def settings(low, high):
        brem = (
            dict(brem_target_rse=args.target_rse, brem_min_histories=low, brem_max_histories=high)
            if {"cxr", "brem"} <= set(args.observables)
            else {}
        )
        return Precision(
            target_rse=args.target_rse,
            min_histories=low,
            max_histories=high,
            observables=tuple(args.observables),
            **brem,
        )

    seed = args.seeds[0]
    # Warm the same transport cores used by the measured adaptive arms.
    analog_core = "per-electron" if args.analog_core == "auto" else args.analog_core
    report["warmup_s"] = {
        label: run_one(build(args, args.warmup, seed, split), core)["wall_s"]
        for label, split, core in (("analog", False, analog_core), ("split", True, "auto"))
    }
    if args.analog_ne:
        fixed_count = settings(args.analog_ne, args.analog_ne)
        row = run_one(build(args, args.analog_ne, seed, False, fixed_count), analog_core)
        report["analog_timing"] = {"ne": args.analog_ne, **row}
        save()
    precision = settings(args.min_histories, args.max_histories)
    report["split"] = run_one(
        build(args, args.max_histories, seed, True, precision),
        spectra_path=spectra_path(args, seed, "split"),
    )
    report["summary"] = adaptive_summary(args, report)
    save()
    if args.analog_adaptive:
        analog_max = args.analog_max_histories or args.max_histories
        analog_precision = settings(args.min_histories, analog_max)
        report["analog_adaptive"] = run_one(
            build(args, analog_max, seed, False, analog_precision),
            analog_core,
            spectra_path=spectra_path(args, seed, "analog-adaptive"),
        )
        if all(
            reaches_target(report[arm], args.observables, args.target_rse)
            for arm in ("split", "analog_adaptive")
        ):
            report["summary"]["measured_time_to_target_ratio"] = (
                report["analog_adaptive"]["wall_s"] / report["split"]["wall_s"]
            )


def _line(row):
    sampling = row["records"].get("adaptive_sampling", {})
    return sampling, sampling.get("statistics", {}).get("cxr", {})


def line_audit(row):
    records = row["records"]
    grid = records.get("line_grid_resolved", records.get("line_grid_diagnostic", {}))
    return grid.get("truncation_audit", {}).get("cxr_yield_statistics", {})


def reaches_target(row, observables, target):
    sampling, _ = _line(row)
    checks = [sampling.get("statistics", {}).get(name, {}) for name in observables]
    if "cxr" in observables:
        checks.append(line_audit(row))
    return sampling.get("statistics_limited") is False and all(
        check.get("statistics_limited") is not True
        and (rse := check.get("relative_se")) is not None
        and rse <= target
        for check in checks
    )


def adaptive_summary(args, report):
    sampling, stats = _line(report["split"])
    realized = sampling.get("realized_electrons")
    summary = {
        "realized_electrons": realized,
        "stop_reason": sampling.get("stop_reason"),
        "statistics_limited": sampling.get("statistics_limited"),
        "line_rse": stats.get("relative_se"),
        "post_scoring_line": line_audit(report["split"]),
        "line_mean": stats.get("mean"),
        "wall_s": report["split"]["wall_s"],
        "monitor_s": stats.get("elapsed_s"),
        "copies": report["split"]["records"].get("cone_split", {}).get("copies"),
    }
    reference = args.reference.get("cxr")
    if not (reference and realized and stats.get("relative_se") and args.analog_ne):
        return summary
    mean, cv2 = reference
    cv2_split = stats["relative_se"] ** 2 * realized
    _, analog = _line(report["analog_timing"])
    # Whole-run wall per primary (spectrum included) and monitor-only per primary.
    t_split = {"wall": report["split"]["wall_s"] / realized}
    t_analog = {"wall": report["analog_timing"]["wall_s"] / args.analog_ne}
    if stats.get("elapsed_s") and analog.get("elapsed_s"):
        t_split["monitor"] = stats["elapsed_s"] / realized
        t_analog["monitor"] = analog["elapsed_s"] / args.analog_ne
    summary.update(
        reference={"mean": mean, "cv2": cv2},
        cv2_split=cv2_split,
        s_per_primary={"analog": t_analog, "split": t_split},
        reference_mean_ratio=stats["mean"] / mean,
        projected_fom_gain={k: (cv2 * t_analog[k]) / (cv2_split * t_split[k]) for k in t_split},
    )
    return summary


def fixed(args, report, save):
    arms = {"both": (False, True), "analog": (False,), "split": (True,)}[args.arms]
    # A split case always runs per-electron; the pin applies to the analog arm only.
    core = {False: args.analog_core, True: "auto"}
    report["warmup_s"] = {
        str(split): run_one(build(args, args.warmup, args.seeds[0], split), core[split])["wall_s"]
        for split in arms
    }
    rows = report.setdefault("rows", [])
    for index, seed in enumerate(args.seeds):
        for split in arms if index % 2 == 0 else arms[::-1]:
            row = run_one(
                build(args, args.ne, seed, split),
                core[split],
                spectra_path=spectra_path(args, seed, "split" if split else "analog"),
            )
            rows.append({"split": split, "seed": seed, "ne": args.ne, "core": core[split], **row})
            print(json.dumps({"seed": seed, "split": split, **row["yields"]}), flush=True)
            save()
    report["summary"] = agreement(rows)


def paired_equivalence(analog, split, *, margin=0.05):
    """Invert the paired t statistic for a 90% Fieller interval of the mean ratio."""
    from scipy.stats import t

    ne = len(analog)
    if ne < 2:
        return None
    # With a noisy denominator the confidence set can be unbounded. Such a
    # result cannot establish equivalence at a finite ratio margin.
    critical_sq = float(t.ppf(0.95, ne - 1)) ** 2
    a_mean, s_mean = float(analog.mean()), float(split.mean())
    covariance = np.cov(analog, split, ddof=1) / ne
    a_var, cov, s_var = map(float, (covariance[0, 0], covariance[0, 1], covariance[1, 1]))
    denom = a_mean**2 - critical_sq * a_var
    ci = None
    if a_mean > 0 and denom > 0:
        center = (a_mean * s_mean - critical_sq * cov) / denom
        width = math.sqrt(max(0.0, center**2 - (s_mean**2 - critical_sq * s_var) / denom))
        ci = [center - width, center + width]
    return {
        "paired_seeds": ne,
        "margin": margin,
        "ratio_ci90": ci,
        "equivalent": ci is not None and 1 - margin < ci[0] and ci[1] < 1 + margin,
    }


def agreement(rows):
    by_arm = {
        split: {r["seed"]: r["yields"] for r in rows if r["split"] is split}
        for split in (False, True)
    }
    paired = sorted(by_arm[False].keys() & by_arm[True].keys())
    out = {}
    for name in rows[0]["yields"]:
        arm = {}
        for label, split in (("analog", False), ("split", True)):
            values = np.array([r["yields"][name] for r in rows if r["split"] is split])
            if values.size == 0:
                continue
            se = values.std(ddof=1) / math.sqrt(values.size) if values.size > 1 else math.nan
            arm[label] = {
                "mean": float(values.mean()),
                "se": float(se),
                "seed_values": values.tolist(),
                "wall_s": float(sum(r["wall_s"] for r in rows if r["split"] is split)),
            }
        if len(arm) < 2:
            out[name] = arm
            continue
        a, b = arm["analog"], arm["split"]
        diff = math.hypot(a["se"], b["se"])
        out[name] = {
            **arm,
            "ratio": b["mean"] / a["mean"] if a["mean"] else None,
            "z": (b["mean"] - a["mean"]) / diff if diff else None,
            "equivalence": paired_equivalence(
                np.array([by_arm[False][seed][name] for seed in paired]),
                np.array([by_arm[True][seed][name] for seed in paired]),
            ),
        }
    return out


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["adaptive", "fixed"])
    parser.add_argument("--material", default="hbn")
    parser.add_argument("--energy-keV", type=float, default=5000.0)
    parser.add_argument("--thickness-ang", type=float, default=1e7)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument(
        "--detector-deg",
        type=float,
        default=90.0,
        help="angle off the beam in degrees (default 90)",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--ne", type=int, default=256, help="fixed mode: primaries per arm")
    parser.add_argument("--target-rse", type=float, default=0.1)
    parser.add_argument("--min-histories", type=int, default=1000)
    parser.add_argument("--max-histories", type=int, default=40000)
    parser.add_argument("--observables", nargs="+", default=["cxr", "brem"])
    parser.add_argument("--arms", choices=["both", "analog", "split"], default="both")
    parser.add_argument(
        "--analog-core",
        choices=["auto", "lockstep", "per-electron"],
        default="auto",
        help="analog transport core (adaptive auto uses per-electron on CPU)",
    )
    parser.add_argument("--analog-ne", type=int, default=0, help="adaptive: analog timing arm")
    parser.add_argument(
        "--analog-adaptive", action="store_true", help="adaptive: run both arms to target"
    )
    parser.add_argument("--analog-max-histories", type=int, help="adaptive: separate analog budget")
    parser.add_argument(
        "--save-spectra", action="store_true", help="save native grid and spectrum NPZs"
    )
    parser.add_argument("--reference", action="append", default=[], metavar="NAME=MEAN,CV2")
    parser.add_argument("--cone-factor", type=float, default=8.0)
    parser.add_argument("--min-energy-fraction", type=float, default=0.4)
    parser.add_argument("--angle-scale", type=float, default=1.0)
    parser.add_argument("--target-weight", type=float, default=1e-3)
    parser.add_argument("--max-copies-per-electron", type=int, default=1024)
    parser.add_argument(
        "--line-resolution",
        choices=["sinc-oversampled", "sinc-nyquist"],
        default=None,
        help="Numerics.line_resolution; sinc-nyquist keeps line area (integrated yields)",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    references = {}
    for item in args.reference:
        name, _, values = item.partition("=")
        mean, cv2 = (float(v) for v in values.split(","))
        references[name] = (mean, cv2)
    args.reference = references
    if args.mode == "fixed" and (args.ne < 2 or len(args.seeds) < 2):
        parser.error("fixed mode needs --ne >= 2 and at least two seeds")
    if args.mode == "fixed" and args.analog_adaptive:
        parser.error("--analog-adaptive requires adaptive mode")
    if args.mode == "adaptive" and len(args.seeds) != 1:
        parser.error("adaptive mode needs exactly one seed per invocation")
    if args.analog_max_histories is not None and (
        not args.analog_adaptive or args.analog_max_histories < args.min_histories
    ):
        parser.error("--analog-max-histories requires --analog-adaptive and must be >= the minimum")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique")
    return args


def main():
    args = parse_args()
    report = {
        "args": vars(args),
        "deployment": os.getenv("CODE_SHA"),
        "max_grid_points": os.getenv("PYRITE_ENERGY_GRID_MAX_POINTS"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save():
        pending = out.with_suffix(out.suffix + ".tmp")
        pending.write_text(json.dumps(report, indent=2, default=float))
        pending.replace(out)

    try:
        (adaptive if args.mode == "adaptive" else fixed)(args, report, save)
        save()
        print(json.dumps(report["summary"], indent=1, default=float), flush=True)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise


if __name__ == "__main__":
    main()
