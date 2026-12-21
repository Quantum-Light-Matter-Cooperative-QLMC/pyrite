"""Offline line-spectrum window and Eagle XO charge diagnostics for #1535.

Use the fixed 10 eV bin means from orientation_roulette_1535. Windows were
chosen from the first 16 analog seeds and can include overlapping families.
Shape metrics describe individual runs. Projected costs use recorded run
times only and exclude this deterministic postprocessing. No acquisition
noise, exposure, acceptance rescaling or continuum is added. The saved
line spectrum includes diffracted bremsstrahlung where enabled.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.orientation_roulette_1535 import ARMS, summary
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilots", type=Path, nargs="+")
    args = parser.parse_args()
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
