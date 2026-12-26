"""Line-spectrum window and Eagle XO charge diagnostics for #1535.

Use the fixed 10 eV bin means from orientation_roulette_1535. Windows were
chosen from the first 16 analog seeds and can include overlapping families.
Shape metrics describe individual runs. Projected costs use recorded run
times only and exclude this deterministic postprocessing. No acquisition
noise, exposure, acceptance rescaling or continuum is added. The saved
line spectrum includes diffracted bremsstrahlung where enabled.
"""

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from checks.orientation_roulette_1535 import ARMS, measure, scene, summary
from pyrite._util.hashing import file_sha256
from pyrite.detectors.eaglexo_response import get_response

GRID = np.arange(200.0, 12000.0, 10.0)
WINDOWS = {
    30: {"main": (800, 1300), "weak": (1700, 2350)},
    300: {"main": (2200, 2750), "weak": (4500, 5350)},
    5000: {"main": (3300, 4000)},
}


def observables(spec, energy):
    """Half-open windows in eV and full-band BN-coated CCD charge in e per input normalization."""
    spec = np.asarray(spec, dtype=float)
    if spec.shape != GRID.shape or not np.isfinite(spec).all() or np.any(spec < 0):
        raise ValueError("expected a finite nonnegative pilot spectrum on the 10 eV grid")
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


def analyze(payload):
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
        spec = np.asarray(row["spectrum"], dtype=float)
        values = observables(spec, config["energy_keV"])
        if not np.isclose(spec.sum() * 10, row["yield_band"], rtol=1e-12, atol=0):
            raise ValueError("spectrum disagrees with pilot band yield")
        if not np.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError("invalid pilot timing")
        samples.append({**row, **values})
    return summary(samples, tuple(values))


def _sample(base, arm, seed):
    """Include all diagnostic replays and detector processing in the stopping clock."""
    energy = base["E0_keV"]
    row = measure(base, arm, seed, lines=energy != 5000)
    row.update(observables(row["spectrum"], energy))
    return row


def _precision(rows, targets):
    report = {}
    for key in targets:
        values = np.array([row[key] for row in rows])
        report[key] = dict(
            mean=float(values.mean()),
            se=0.0 if np.ptp(values) == 0 else float(values.std(ddof=1) / np.sqrt(len(rows))),
        )
    return report


def benchmark(base, first, cap, targets, minimum):
    """Stop each arm independently at the first simultaneous SE crossing.

    The independent unit is one fixed-population seed. A zero sample variance
    cannot certify a rare signal. Repeated looks give no coverage guarantee.
    """
    arms = {arm: dict(rows=[], seconds=0.0, reached=False) for arm in ARMS}
    for seed in range(first, first + cap):
        for arm in np.roll(ARMS, seed % len(ARMS)).tolist():
            result = arms[arm]
            if result["reached"]:
                continue
            start = perf_counter()
            rows = result["rows"]
            rows.append(_sample(base, arm, seed))
            if len(rows) >= minimum:
                metrics = _precision(rows, targets)
                result["metrics"] = metrics
                result["reached"] = all(0 < metrics[k]["se"] <= t for k, t in targets.items())
            rows[-1]["end_to_end_seconds"] = perf_counter() - start
            result["seconds"] += rows[-1]["end_to_end_seconds"]
        print("completed seed", seed, flush=True)
        if all(a["reached"] for a in arms.values()):
            break
    return dict(arms=arms, targets=targets, first_seed=first, minimum=minimum, cap=cap)


def _run_benchmark(args):
    thick = args.benchmark == 5000
    route = "control" if thick else "joint"
    base = scene(args.benchmark, route, 128)
    for arm in ARMS:
        _sample(base, arm, 0)
    calibration = []
    if thick:
        # Fixed absolute band SE. Keep this separate from the tail audit.
        targets = {"yield_band": 1e-8}
    else:
        calibration = [_sample(base, "analog", seed) for seed in range(81, 89)]
        keys = ["yield_band", "centroid_eV", "rms_width_eV", "eagle_charge_e"]
        keys.extend(
            key for key in calibration[0] if key.endswith(("_yield", "_centroid_eV", "_rms_eV"))
        )
        # Freeze common absolute errors before measuring any arm.
        targets = {k: 0.02 * float(np.mean([row[k] for row in calibration])) for k in keys}
    if not all(np.isfinite(t) and t > 0 for t in targets.values()):
        raise ValueError("invalid precision target")
    data = benchmark(base, args.first_seed, args.cap, targets, 64 if thick else 16)
    data.update(
        energy_keV=args.benchmark,
        route=route,
        histories=128,
        sha=args.sha,
        warmup_seed=0,
        calibration=calibration,
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    args.out.write_text(json.dumps(data, allow_nan=False))
    for arm, result in data["arms"].items():
        print(arm, len(result["rows"]), result["reached"], result["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilots", type=Path, nargs="*")
    parser.add_argument(
        "--benchmark",
        type=int,
        choices=(30, 300, 5000),
        help="Run timed CPU stopping benchmark at this beam energy in keV",
    )
    parser.add_argument("--sha")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--first-seed", type=int, default=145)
    parser.add_argument("--cap", type=int, default=128)
    args = parser.parse_args()
    if args.benchmark:
        if args.pilots or not args.sha or not args.out:
            parser.error("benchmark requires --sha and --out without pilot files")
        if args.first_seed < 145 or args.cap < (64 if args.benchmark == 5000 else 16):
            parser.error("avoid pilot seeds 0–144 and allow the minimum seed count")
        _run_benchmark(args)
        return
    if not args.pilots:
        parser.error("supply pilot files or --benchmark")
    for path in args.pilots:
        payload = json.loads(path.read_text())
        config = payload["config"]
        result = dict(
            config=config,
            sha256=file_sha256(path),
            windows_eV=WINDOWS[config["energy_keV"]],
            metrics=analyze(payload),
        )
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
