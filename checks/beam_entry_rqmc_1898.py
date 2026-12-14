"""Fixed-budget additive beam-entry sampling pilot (#1898).

Run with an explicit PYRITE_MC_BACKEND, a pinned catalog, and one output
directory per backend, fixture parameters, and grid policy. Raw spectra are stored by
independent replicate for analysis and replay.
"""

import argparse
import json
import platform
from math import cos, isfinite, log, radians, sqrt
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np

from pyrite._backend import BACKEND
from pyrite.campaign.geometry import BlazedGrooves, Footprint, Slab
from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.adaptive import AdaptiveSettings, band_weights, case_measure
from pyrite.montecarlo.transport.entry_design import (
    condition_rectangular_positions,
    make_entry_design,
)

_LINE = np.unique(np.r_[np.arange(1400, 3201, 5), np.arange(1700, 1780.25, 0.25)])
_BREM = np.linspace(1000, 20_000, 191)
_BANDS = {"characteristic": (1700, 1780), "cxr": (1400, 3200), "brem": (2000, 8000)}
_ARRAYS = ("E_grid", "spec", "spec_characteristic", "E_grid_brem", "brem_wide")
_ARMS = ("iid", "stratified", "sobol")
_CONDITIONAL_ARMS = {
    "conditional": "sobol",
    "conditional-iid": "iid",
    "conditional-stratified": "stratified",
    "conditional-halton": "halton",
}
_FIXTURES = ("grazing", "spread", "grooved", "point")
# Independent root domains for fixed-budget replicates and the ordinary IID reference.
_SEED = 18_980_127
_REF_SEED = 18_980_517


def pilot_case(
    fixture, size, *, automatic, production_reflections=False, tilt_deg=None, spot_fwhm_mm=None
):
    """Build one Si case with a common explicit grid or ordinary automatic line grid."""
    if fixture != "grazing" and (tilt_deg is not None or spot_fwhm_mm is not None):
        raise ValueError("tilt and spot overrides require the grazing fixture")
    geometry = {"tilt_deg": 30.0, "width": None, "height": None}
    beam = BeamSpec.isotropic(None, energy_keV=30.0)
    if fixture == "grazing":
        tilt_deg = 85.0 if tilt_deg is None else tilt_deg
        spot_fwhm_mm = 1.0 if spot_fwhm_mm is None else spot_fwhm_mm
        if not 0 < tilt_deg < 90:
            raise ValueError("emission tilt must be strictly between 0 and 90 degrees")
        if not isfinite(spot_fwhm_mm) or spot_fwhm_mm <= 0:
            raise ValueError("spot FWHM must be finite and positive")
        beam = BeamSpec.isotropic(spot_fwhm_mm, energy_keV=30.0)
        geometry = {"tilt_deg": tilt_deg, "footprint": Footprint(1.0, 1.0)}
    elif fixture == "grooved":
        geometry = {
            "tilt_deg": 30.0,
            "tilt_azim_deg": 180.0,
            "entrance_face": BlazedGrooves(2000.0),
            "footprint": Footprint(1.0, 1.0),
        }
    elif fixture == "spread":
        beam = BeamSpec.isotropic(None, energy_keV=30.0, energy_spread_frac=0.02)
    sweep = Sweep(
        target=Slab("silicon", thickness_ang=10_000.0, **geometry),
        beam=beam,
        n_electrons=size,
        n_electrons_brem=size,
        # The fixed cap is independent of the sampled histories, keeping
        # each replicate a sum of intensities over the same reflections.
        n_families=None if production_reflections else 4,
    )
    models = {"inelastic_model": "continuous", "straggling": False} if fixture == "grooved" else {}
    (case,) = build_cases(sweep, **models)
    case = {**case, "E_grid_brem": _BREM}
    if not automatic:
        case = {**case, "E_grid": _LINE, "E_grid_line": _LINE}
        case.pop("line_grid_policy", None)
    return case


def run_replicate(case, arm, scramble, *, core, conditioned=False, measure=(), output=None):
    """Run complete spectra, optionally collecting paired per-history band values."""
    count = case["Ne"]
    begin = perf_counter()
    ordinary = arm == "reference"
    design = make_entry_design(
        "iid" if ordinary else arm, count, _REF_SEED if ordinary else _SEED, scramble
    )
    weight = 1.0
    if conditioned:
        # The finite-spot fixture uses an isotropic beam and zero azimuth.
        sigma = case["beam_fwhm_mm"] / (2 * sqrt(2 * log(2)))
        limits = (
            0.5 * case["crystal_width_mm"] * cos(radians(case["tilt_deg"])) / sigma,
            0.5 * case["crystal_height_mm"] / sigma,
        )
        design, weight = condition_rectangular_positions(design, limits)

    engine = {} if ordinary else {"_entry_design": design}
    point_seconds = perf_counter() - begin
    first_case = {**case, "seed": design.continuation_seed(0)}
    transport = runner._transport_case(first_case, transport_core=core, engine_options=engine)
    transport_seconds = perf_counter() - begin - point_seconds
    segments = transport["segs"]
    if conditioned and segments["n_missed"]:
        raise RuntimeError("conditional source produced a footprint miss")
    spectrum = runner._spectrum_case(first_case, transport)
    values = {key: np.asarray(spectrum[key]) for key in _ARRAYS}
    for key in ("spec", "spec_characteristic", "brem_wide"):
        values[key] = values[key] * weight
    scoring_seconds = perf_counter() - begin - point_seconds - transport_seconds

    metadata = {
        "arm": f"conditional-{arm}" if conditioned else arm,
        "backend": BACKEND.name,
        "core": core,
        "platform": platform.platform(),
        "tilt_deg": case["tilt_deg"],
        "beam_fwhm_mm": case["beam_fwhm_mm"],
        "design": {"generator": "ordinary-iid", "seed": first_case["seed"]}
        if ordinary
        else design.provenance(),
        "continuation_seeds": [first_case["seed"]],
        "incident_draws": count,
        "interacting": count - segments["n_missed"],
        "segments": len(segments["L_ang"]),
        "hit_probability_weight": weight,
        "point_seconds": point_seconds,
        "transport_seconds": transport_seconds,
        "scoring_seconds": scoring_seconds,
    }
    if output is not None:
        np.savez(output, **values)
    metadata["seconds"] = perf_counter() - begin
    metadata["peak_rss_kib"] = getrusage(RUSAGE_SELF).ru_maxrss
    metadata["automatic_line_grid"] = "line_grid_policy" in case
    metadata["reflection_selection"] = (
        "production" if "reflection_selection" in case else "four-fixed-families"
    )
    if measure:
        diagnostic_begin = perf_counter()
        second_seed = design.continuation_seed(1)
        second_case = {**case, "seed": second_seed}
        second = runner._transport_case(second_case, transport_core=core, engine_options=engine)
        for name, collect in measure:
            left = collect(0, count, segments)[name]
            right = collect(0, count, second["segs"])[name]
            values[f"variance_{name}"] = np.stack((left, right))
        metadata["continuation_seeds"].append(second_seed)
        metadata["variance_diagnostic_seconds"] = perf_counter() - diagnostic_begin
        if output is not None:
            np.savez(
                output.with_suffix(".pairs.npz"),
                **{k: v for k, v in values.items() if k.startswith("variance_")},
            )
    if output is not None:
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def measure_bands(case):
    """Use existing per-primary scorers for the two-continuation diagnostic."""
    for name, band in _BANDS.items():
        settings = AdaptiveSettings(
            target_rse=0.1,
            max_histories=case["Ne"],
            min_histories=2,
            observables=(name,),
            band_eV=band,
        )
        yield name, case_measure(case, settings)


def read_replicates(directory):
    """Read usable full spectra and project onto the common reporting grid."""
    groups = {}
    for path in sorted(directory.glob("*.json")):
        metadata = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz")) as arrays:
            line = arrays["E_grid"]
            continuum = arrays["E_grid_brem"]
            spectra = (
                np.interp(_LINE, line, arrays["spec"], left=0, right=0),
                np.interp(_LINE, line, arrays["spec_characteristic"], left=0, right=0),
                np.interp(_BREM, continuum, arrays["brem_wide"], left=0, right=0),
            )
        groups.setdefault(metadata["arm"], []).append((metadata, spectra))
    return groups


def half_max_width(energy, values):
    """Width of the contiguous half-maximum interval around the tallest peak."""
    peak = int(np.argmax(values))
    half = values[peak] / 2
    left = np.flatnonzero(values[:peak] <= half)
    right = np.flatnonzero(values[peak + 1 :] <= half) + peak + 1
    if half <= 0 or not len(left) or not len(right):
        return np.nan
    i, j = left[-1], right[0]
    low = np.interp(half, values[i : i + 2], energy[i : i + 2])
    high = np.interp(half, values[j - 1 : j + 1][::-1], energy[j - 1 : j + 1][::-1])
    return float(high - low)


def metrics(cxr, characteristic, brem):
    """Band yields and the pooled Si K window's centroid and line width."""
    lo, hi = _BANDS["characteristic"]
    selection = (_LINE >= lo) & (_LINE <= hi)
    energy, line = _LINE[selection], characteristic[selection]
    yield_k = np.trapezoid(line, energy)
    return np.array(
        [
            cxr @ band_weights(_LINE, *_BANDS["cxr"]),
            yield_k,
            brem @ band_weights(_BREM, *_BANDS["brem"]),
            np.trapezoid(energy * line, energy) / yield_k if yield_k > 0 else np.nan,
            half_max_width(energy, line),
        ]
    )


def ensemble(records, rng, *, draws=1000):
    """Resample whole scrambles; evaluate nonlinear metrics on pooled spectra."""
    metadata, spectra = zip(*records, strict=True)
    stacks = tuple(np.stack(component) for component in zip(*spectra, strict=True))
    count = len(records)
    indices = rng.integers(count, size=(draws, count))
    boot = np.stack(
        [metrics(*(values[index].mean(axis=0) for values in stacks)) for index in indices]
    )
    center = metrics(*(values.mean(axis=0) for values in stacks))
    individual = np.stack([metrics(*row) for row in spectra])
    wall = np.array([row["seconds"] for row in metadata])
    populations = {
        name: sum(row[name] for row in metadata) for name in ("incident_draws", "interacting")
    }
    stages = {
        name: float(np.mean([row[name] for row in metadata]))
        for name in ("point_seconds", "transport_seconds", "scoring_seconds")
    }
    return center, boot, individual, wall, {"replicates": count, **populations, **stages}


def confidence(values):
    """Percentile bounds, undefined when the pooled line metric is undefined."""
    if np.all(np.isfinite(values)):
        return np.percentile(values, [2.5, 97.5]).tolist()
    return None


def variance_components(directory, rng):
    """Bootstrap independent IID campaigns with both continuations kept paired."""
    groups = sorted(directory.glob("iid-*.pairs.npz"))
    if len(groups) < 2:
        return {}
    spectra = {name: [] for name in _BANDS}
    for path in groups:
        with np.load(path) as archive:
            for name, samples in spectra.items():
                samples.append(archive[f"variance_{name}"])
    indices = rng.integers(len(groups), size=(1000, len(groups)))
    report = {}
    for name, samples in spectra.items():
        # S = Cov(Y1,Y2), C = E[(Y1-Y2)^2]/2. A negative empirical S is
        # retained rather than treated as evidence of a vanishing source term.
        pairs = np.stack(samples)
        values = np.stack([paired_variance(pairs[index]) for index in indices])
        source, continuation, share, ceiling = paired_variance(pairs)
        report[name] = {
            "source": finite(source),
            "continuation": finite(continuation),
            "source_share": finite(share),
            "source_share_ci95": confidence(values[:, 2]),
            "equal_count_ceiling": finite(ceiling),
            "ceiling_ci95": confidence(values[:, 3]),
        }
    return report


def paired_variance(pairs):
    left, right = pairs.transpose(1, 0, 2).reshape(2, -1)
    source = float(np.cov(left, right)[0, 1])
    continuation = float(np.mean((left - right) ** 2) / 2)
    total = source + continuation
    return [
        source,
        continuation,
        source / total if total > 0 else np.nan,
        total / continuation if continuation > 0 else np.nan,
    ]


def finite(value):
    return float(value) if np.isfinite(value) else None


def summarize(directory):
    """Describe each method and its difference from the independent IID reference."""
    rng = np.random.default_rng(1898)
    ensembles = {arm: ensemble(rows, rng) for arm, rows in read_replicates(directory).items()}
    reference = ensembles.get("reference")
    names = ("cxr_yield", "characteristic_yield", "brem_yield", "centroid_eV", "fwhm_eV")
    arms = {}
    for arm, (center, boot, individual, wall, counts) in ensembles.items():
        info = {"wall_mean_s": float(wall.mean()), "wall_total_s": float(wall.sum()), **counts}
        for i, name in enumerate(names):
            values = individual[:, i]
            # For nonlinear metrics use the variance of the pooled bootstrap,
            # scaled to one replicate; for means use the sample variance.
            variance = np.nan
            if len(values) > 1:
                variance = (
                    np.var(values, ddof=1) if i < 3 else len(values) * np.var(boot[:, i], ddof=1)
                )
            difference = (
                None
                if reference is None or arm == "reference"
                else confidence(boot[:, i] - reference[1][:, i])
            )
            interval = confidence(boot[:, i]) if len(values) > 1 else None
            tolerance = 0.05 * abs(center[i]) if i < 3 else 0.25
            meets_target = (
                None
                if interval is None
                else max(abs(center[i] - bound) for bound in interval) <= tolerance
            )
            info[name] = {
                "mean": finite(center[i]),
                "ci95": interval,
                "pilot_interval_meets_target": None if meets_target is None else bool(meets_target),
                "difference_from_reference_ci95": difference,
                "fom": finite(1 / (variance * wall.mean())) if variance > 0 else None,
                "replicate_sd": finite(np.sqrt(variance)),
                # Prespecified planning tolerances, not a stopping policy.
                "target": {"relative": 0.05} if i < 3 else {"absolute_eV": 0.25},
            }
        arms[arm] = info
    return {"arms": arms, "variance_decomposition": variance_components(directory, rng)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=_FIXTURES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--histories", type=int, default=256)
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--reference-histories", type=int)
    parser.add_argument("--reference-replicates", type=int, default=0)
    parser.add_argument(
        "--arm", action="append", choices=(*_ARMS, "halton", *_CONDITIONAL_ARMS, "reference")
    )
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--tilt-deg", type=float, help="tilt for the grazing fixture (default 85)")
    parser.add_argument(
        "--spot-fwhm-mm", type=float, help="isotropic spot FWHM for the grazing fixture (default 1)"
    )
    parser.add_argument(
        "--production-reflections",
        action="store_true",
        help="include the ordinary trajectory-dependent reflection selector",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.output), indent=2, allow_nan=False))
        return
    arms = args.arm or (*_ARMS, *(("conditional",) if args.fixture == "grazing" else ()))
    if args.fixture != "grazing" and any(arm in _CONDITIONAL_ARMS for arm in arms):
        parser.error("conditional arms require the grazing fixture")
    if args.replicates < 1 or args.offset < 0:
        parser.error("replicates must be positive and offset must be non-negative")
    if args.reference_replicates and "reference" in arms:
        parser.error("--reference-replicates cannot be combined with --arm reference")
    core = "cuda" if BACKEND.name != "cpu" else "per-electron"
    case_options = {
        "automatic": args.automatic,
        "production_reflections": args.production_reflections,
        "tilt_deg": args.tilt_deg,
        "spot_fwhm_mm": args.spot_fwhm_mm,
    }
    try:
        case = pilot_case(args.fixture, args.histories, **case_options)
        ref = pilot_case(args.fixture, args.reference_histories or args.histories, **case_options)
    except ValueError as exc:
        parser.error(str(exc))
    measure = tuple(measure_bands(case)) if args.measure else ()
    args.output.mkdir(parents=True, exist_ok=True)
    warm_key = args.offset + args.replicates + args.reference_replicates
    if args.reference_replicates and "reference" not in arms:
        run_replicate(ref, "reference", warm_key, core=core)
    for arm in arms:
        run_replicate(
            ref if arm == "reference" else case,
            _CONDITIONAL_ARMS.get(arm, arm),
            warm_key,
            core=core,
            conditioned=arm in _CONDITIONAL_ARMS,
        )
    jobs = []
    for k in range(args.offset, args.offset + args.replicates):
        # Rotate the execution order so slow drift is not charged to one arm.
        order = k % len(arms)
        jobs.extend((k, arm) for arm in (*arms[order:], *arms[:order]))
    jobs.extend(
        (k, "reference") for k in range(args.offset, args.offset + args.reference_replicates)
    )
    for scramble, arm in jobs:
        output = args.output / f"{arm}-{scramble:04}.npz"
        if output.with_suffix(".json").exists():
            raise FileExistsError(f"replicate already exists: {output}")
        metadata = run_replicate(
            ref if arm == "reference" else case,
            _CONDITIONAL_ARMS.get(arm, arm),
            scramble,
            core=core,
            conditioned=arm in _CONDITIONAL_ARMS,
            measure=measure if arm == "iid" else (),
            output=output,
        )
        print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
