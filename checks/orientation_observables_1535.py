"""Line-spectrum window and Eagle XO charge diagnostics for #1535.

Use the fixed 10 eV bin means from orientation_roulette_1535. Windows were
chosen from the first 16 analog seeds and can include overlapping families.
Shape metrics describe individual runs. Projected costs use recorded run
times only and exclude this deterministic postprocessing. No acquisition
noise, exposure, acceptance rescaling or continuum is added. The saved
line spectrum includes diffracted bremsstrahlung where enabled.

With --stopping-targets, replay early stopping on independent fixed-budget
pilots. Width targets apply to means of run widths. Holdout drift is a
signed difference in target units, without a coverage interpretation.
With --benchmark and --holdout-seeds, continue every arm through the
cap and a disjoint holdout without revising any stopping decision.
"""

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from checks.orientation_roulette_1535 import ARMS, LINE_GROUPS, measure, scene, summary
from pyrite._util.hashing import file_sha256
from pyrite.detectors.eaglexo_response import get_response

GRID = np.arange(200.0, 12000.0, 10.0)
WINDOWS = {
    30: {"main": (800, 1300), "weak": (1700, 2350)},
    300: {"main": (2200, 2750), "weak": (4500, 5350)},
    5000: {"main": (3300, 4000)},
}


def _spectrum(spec):
    spec = np.asarray(spec, dtype=float)
    if spec.shape != GRID.shape or not np.isfinite(spec).all() or np.any(spec < 0):
        raise ValueError("expected a finite nonnegative pilot spectrum on the 10 eV grid")
    return spec


def observables(spec, energy):
    """Half-open windows in eV and full-band BN-coated CCD charge in e per input normalization."""
    return _window_charge(_spectrum(spec), energy)


def _window_charge(spec, energy):
    # Integrate full bins including endpoints, as for the pilot's band yield.
    detector = get_response(GRID, coating="BN", resolve_energy=False)
    values = {"eagle_charge_e": float(detector.charge_density(spec).sum() * 10)}
    for name, (lo, hi) in WINDOWS[energy].items():
        mask = (GRID >= lo) & (GRID < hi)
        grid = GRID[mask]
        weights = 10 * spec[mask]
        total = float(weights.sum())
        if total <= 0:
            raise ValueError(f"empty {name} window, cannot estimate paired shape")
        center = float(weights @ grid / total)
        values[f"{name}_yield"] = total
        values[f"{name}_centroid_eV"] = center
        values[f"{name}_rms_eV"] = float(np.sqrt(weights @ (grid - center) ** 2 / total))
    return values


def _paired_samples(payload, *, band_only=False):
    """Pair by seed even if the pilot rows were reordered."""
    config = payload["config"]
    first = config.get("first_seed", 1)
    count = config["seeds"]
    rows = payload["rows"]
    expected = [(arm, seed) for arm in ARMS for seed in range(first, first + count)]
    indexed = {(r["arm"], r["seed"]): r for r in rows}
    if (
        first < 1
        or count < 2
        or payload["warmup_seed"] != 0
        or len(rows) != len(expected)
        or indexed.keys() != set(expected)
    ):
        raise ValueError("expected one row per arm per measured seed")
    samples = []
    for key in expected:
        row = indexed[key]
        spec = _spectrum(row["spectrum"])
        values = {} if band_only else _window_charge(spec, config["energy_keV"])
        if not np.isclose(spec.sum() * 10, row["yield_band"], rtol=1e-12, atol=0):
            raise ValueError("spectrum disagrees with pilot band yield")
        if not np.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError("invalid pilot timing")
        samples.append({**row, **values})
    return samples, tuple(values)


def analyze(payload):
    return summary(*_paired_samples(payload))


def _sample(base, arm, seed):
    """Include all diagnostic replays and detector processing in the stopping clock."""
    energy = base["E0_keV"]
    row = measure(base, arm, seed, lines=energy != 5000)
    row.update(observables(row["spectrum"], energy))
    return row


def _precision(rows, targets):
    return _column_precision({k: np.array([r[k] for r in rows]) for k in targets})


def _column_precision(columns):
    report = {}
    for key, values in columns.items():
        report[key] = dict(
            mean=float(values.mean()),
            se=0.0 if np.ptp(values) == 0 else float(values.std(ddof=1) / np.sqrt(len(values))),
        )
    return report


def _meets(metrics, targets):
    return all(0 < metrics[k]["se"] <= t for k, t in targets.items())


def stopping_audit(rows, targets, minimum):
    """Compare first crossing and a fixed two-block check against untouched later seeds."""
    boundary = 2 * minimum
    if minimum < 2 or len(rows) < 3 * minimum:
        raise ValueError("need two complete blocks and at least one block for the holdout")
    if not targets or not all(np.isfinite(t) and t > 0 for t in targets.values()):
        raise ValueError("expected finite positive targets")
    if not all(np.isfinite(row[key]) for row in rows for key in targets):
        raise ValueError("expected finite run metrics")

    left = _precision(rows[:minimum], targets)
    right = _precision(rows[minimum:boundary], targets)
    both = _precision(rows[:boundary], targets)
    confirmed = all(_meets(block, targets) for block in (left, right, both))
    passed = {
        n: _meets(_precision(rows[:n], targets), targets) for n in range(minimum, len(rows) + 1)
    }
    first = next((n for n in range(minimum, boundary + 1) if passed[n]), None)
    holdout = _precision(rows[boundary:], targets)

    def loss_after(stop):
        return next((n for n in range(stop + 1, len(rows) + 1) if not passed[n]), None)

    def drift(prefix):
        return {k: (holdout[k]["mean"] - prefix[k]["mean"]) / t for k, t in targets.items()}

    return dict(
        first_crossing=first,
        first_loss=loss_after(first) if first is not None else None,
        first_drift=drift(_precision(rows[:first], targets)) if first is not None else None,
        confirmed=confirmed,
        confirmed_loss=loss_after(boundary) if confirmed else None,
        confirmed_drift=drift(both) if confirmed else None,
        first_block=left,
        second_block=right,
        combined_blocks=both,
        holdout=holdout,
        full=_precision(rows, targets),
    )


def _continuation(result, cap, targets, first_loss):
    """Separate the timed decision prefix from all later measurements."""
    rows = result["rows"]
    stop = result.pop("stop")
    holdout = _precision(rows[cap:], targets)
    drift = None
    if result["reached"]:
        drift = {
            k: (holdout[k]["mean"] - result["metrics"][k]["mean"]) / t for k, t in targets.items()
        }
    result["rows"] = rows[:stop]
    result["continuation"] = dict(
        rows=rows[stop:],
        first_loss=first_loss,
        drift=drift,
        cap_seconds=sum(r["end_to_end_seconds"] for r in rows[:cap]),
        full_seconds=sum(r["end_to_end_seconds"] for r in rows),
        cap_metrics=_precision(rows[:cap], targets),
        holdout_metrics=holdout,
        full_metrics=_precision(rows, targets),
    )


def benchmark(base, first, cap, targets, minimum, *, holdout_seeds=0):
    """Stop each arm independently at the first simultaneous SE crossing.

    The independent unit is one fixed-population seed. A zero sample variance
    cannot certify a rare signal. Repeated looks give no coverage guarantee.
    With a holdout, keep measuring to cap + holdout_seeds. Only the final
    holdout_seeds enter the independent comparison with the stopped mean.
    """
    if not 2 <= minimum <= cap:
        raise ValueError("need a minimum of at least two seeds within the cap")
    if holdout_seeds < 0 or holdout_seeds == 1:
        raise ValueError("holdout requires at least two seeds or zero to disable")
    arms = {arm: dict(rows=[], seconds=0.0, reached=False) for arm in ARMS}
    # Keep contiguous columns so long runs can reuse the original sample SE
    # calculation without rebuilding every prefix from Python dictionaries.
    total = cap + holdout_seeds
    values = {arm: {key: np.empty(total) for key in targets} for arm in ARMS}
    losses = dict.fromkeys(ARMS)
    for seed in range(first, first + total):
        for arm in np.roll(ARMS, seed % len(ARMS)).tolist():
            result = arms[arm]
            if result["reached"] and not holdout_seeds:
                continue
            start = perf_counter()
            rows = result["rows"]
            rows.append(_sample(base, arm, seed))
            n = len(rows)
            deciding = not result["reached"] and n <= cap
            for key, column in values[arm].items():
                column[n - 1] = rows[-1][key]
            if n >= minimum:
                metrics = _column_precision({k: v[:n] for k, v in values[arm].items()})
                passed = _meets(metrics, targets)
                if deciding:
                    result.update(metrics=metrics, reached=passed)
                    if holdout_seeds:
                        result["stop"] = n
                elif result["reached"] and not passed and losses[arm] is None:
                    losses[arm] = n
            rows[-1]["end_to_end_seconds"] = perf_counter() - start
            if deciding:
                result["seconds"] += rows[-1]["end_to_end_seconds"]
        print("completed seed", seed, flush=True)
        if not holdout_seeds and all(a["reached"] for a in arms.values()):
            break
    data = dict(arms=arms, targets=targets, first_seed=first, minimum=minimum, cap=cap)
    if holdout_seeds:
        data["holdout_seeds"] = holdout_seeds
        for arm, result in arms.items():
            _continuation(result, cap, targets, losses[arm])
    return data


def _targets(calibration):
    if not calibration:
        # Fixed absolute band SE. Keep this separate from the tail audit.
        targets = {"yield_band": 1e-8}
    else:
        keys = ["yield_band", "centroid_eV", "rms_width_eV", "eagle_charge_e"]
        keys.extend(
            key for key in calibration[0] if key.endswith(("_yield", "_centroid_eV", "_rms_eV"))
        )
        # Freeze common absolute errors before measuring any arm.
        targets = {k: 0.02 * float(np.mean([row[k] for row in calibration])) for k in keys}
    if not all(np.isfinite(t) and t > 0 for t in targets.values()):
        raise ValueError("invalid precision target")
    return targets


def audit_pilot(payload, reference):
    """Require the original calibration and all resolved metrics before replay."""
    config = payload["config"]
    energy = config["energy_keV"]
    thick = energy == 5000
    route = "control" if thick else "joint"
    minimum = 64 if thick else 16
    if (
        energy not in WINDOWS
        or energy != reference["energy_keV"]
        or config["route"] != route
        or reference["route"] != route
        or config["histories"] != 128
        or reference["histories"] != 128
        or reference["minimum"] != minimum
        or config["first_seed"] < 145
        or (not thick and not config.get("lines"))
    ):
        raise ValueError(
            "expected a matching fixed-budget pilot with fresh seeds and resolved lines"
        )
    calibration = reference["calibration"]
    expected = [] if thick else [("analog", seed) for seed in range(81, 89)]
    if [(r["arm"], r["seed"]) for r in calibration] != expected:
        raise ValueError("unexpected calibration seeds")
    targets = reference["targets"]
    if targets != _targets(calibration):
        raise ValueError("saved targets disagree with calibration")
    if not thick:
        groups = ["main", "weak", *LINE_GROUPS, *LINE_GROUPS["basal"], *LINE_GROUPS["nonbasal"]]
        keys = {f"{group}_{k}" for group in groups for k in ("yield", "centroid_eV", "rms_eV")}
        if targets.keys() != keys | {"yield_band", "centroid_eV", "rms_width_eV", "eagle_charge_e"}:
            raise ValueError("expected all 31 HOPG targets")
    samples, _ = _paired_samples(payload, band_only=thick)
    arms = {
        arm: stopping_audit([r for r in samples if r["arm"] == arm], targets, minimum)
        for arm in ARMS
    }
    return dict(minimum=minimum, targets=targets, arms=arms)


def _run_benchmark(args):
    thick = args.benchmark == 5000
    route = "control" if thick else "joint"
    base = scene(args.benchmark, route, 128)
    for arm in ARMS:
        _sample(base, arm, 0)
    calibration = [] if thick else [_sample(base, "analog", seed) for seed in range(81, 89)]
    targets = _targets(calibration)
    data = benchmark(
        base,
        args.first_seed,
        args.cap,
        targets,
        64 if thick else 16,
        holdout_seeds=args.holdout_seeds,
    )
    data.update(
        energy_keV=args.benchmark,
        route=route,
        histories=128,
        sha=args.sha,
        warmup_seed=0,
        calibration=calibration,
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    with args.out.open("w") as stream:
        json.dump(data, stream, allow_nan=False)
    for arm, result in data["arms"].items():
        print(arm, len(result["rows"]), result["reached"], result["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilots", type=Path, nargs="*")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--benchmark",
        type=int,
        choices=(30, 300, 5000),
        help="Run timed CPU stopping benchmark at this beam energy in keV",
    )
    mode.add_argument(
        "--stopping-targets", type=Path, help="Replay fixed pilots using a saved benchmark JSON"
    )
    parser.add_argument("--sha")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--first-seed", type=int, default=145)
    parser.add_argument("--cap", type=int, default=128)
    parser.add_argument(
        "--holdout-seeds",
        type=int,
        default=0,
        help="Continue all arms through the cap and this many additional seeds",
    )
    args = parser.parse_args()
    if args.holdout_seeds and (not args.benchmark or args.holdout_seeds < 2):
        parser.error("--holdout-seeds requires --benchmark and at least two additional seeds")
    if args.benchmark:
        if args.pilots or not args.sha or not args.out:
            parser.error("benchmark requires --sha and --out without pilot files")
        if args.first_seed < 145 or args.cap < (64 if args.benchmark == 5000 else 16):
            parser.error("avoid pilot seeds 0–144 and allow the minimum seed count")
        _run_benchmark(args)
        return
    if not args.pilots:
        parser.error("supply pilot files or --benchmark")
    if args.stopping_targets:
        reference = json.loads(args.stopping_targets.read_text())
        digest = file_sha256(args.stopping_targets)
    for path in args.pilots:
        payload = json.loads(path.read_text())
        config = payload["config"]
        result = dict(
            config=config,
            sha256=file_sha256(path),
            windows_eV=WINDOWS[config["energy_keV"]],
        )
        if args.stopping_targets:
            result.update(targets_sha256=digest, stopping=audit_pilot(payload, reference))
        else:
            result["metrics"] = analyze(payload)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
