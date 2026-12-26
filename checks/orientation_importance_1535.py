"""Frozen CPU check of joint HOPG orientation importance sampling (#1535).

Enumerate one jittered roll and lattice shift per equal-probability cell
per parent. Each cell retains the full reflection set, both correlated
tilts and all weighted descendants. Compare one draw per parent under
two laws, conditional on the paths and within-cell jitter. Only the
unthinned whole-profile CXR mass is studied. No production sampler,
resolved-feature precision or time-to-precision claim.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.orientation_draws_1899 import injected
from checks.orientation_roulette_1535 import pilot_case, scene
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
from pyrite.montecarlo.runner.line_roulette import LineScreen
from pyrite.montecarlo.runner.split_line_roulette import _measure_domains
from pyrite.montecarlo.spectrum.cxr._fiber_history import SECTOR_RAD, HistoryRollSeed
from pyrite.montecarlo.spectrum.cxr._mosaic_sampled import MOSAIC_CHILD, _history_shifts
from pyrite.montecarlo.transport.kinematics import child_stream_root
from pyrite.validation.check_records import current_revision


def cells(draws):
    """Four roll quarters times same/opposite tilt signs, in that order.

    With two lattice points the second tilt flips both signs. Their
    relation is invariant, so the cells distinguish different pairs.
    Preserve the fractional position inside each roll and y interval.
    """
    roll, x, y = draws.T
    quarter = (4 * roll).astype(int)
    opposite = (x < 0.5) != (y < 0.5)
    native = 2 * quarter + opposite
    bank = np.repeat(draws[:, None, :], 8, axis=1)
    for j in range(8):
        bank[:, j, 0] += (j // 2 - quarter) / 4
        flip = opposite != j % 2
        bank[flip, j, 2] += np.where(y[flip] < 0.5, 0.5, -0.5)
    return bank, native


def panel(energy, histories, seed):
    """Rescore one split transport, checking each parent's original draw."""
    case = pilot_case(scene(energy, "joint", histories), "combined", seed)
    transport = runner._transport_case(case, transport_core="per-electron")
    grid = transport["E_grid"]
    segs = transport["segs"]
    batch = EmissionBatch(segs, grid, case, transport["n_hat"], electron_limit=histories)

    def score():
        screen = LineScreen(case, histories)
        _measure_domains(screen, batch, (grid[0], grid[-1]), None)
        return screen.mass

    ids = np.arange(histories)
    roll = HistoryRollSeed(seed).for_ids(ids) / SECTOR_RAD
    shift = _history_shifts(child_stream_root(seed, *MOSAIC_CHILD), ids)
    draws = np.column_stack((roll, shift))
    bank, native = cells(draws)
    original = score()
    mass = np.empty((histories, 8))
    for j in range(8):
        with injected(lambda _seed, parents, cell=j: bank[parents, cell]):
            mass[:, j] = score()
    np.testing.assert_allclose(mass[ids, native], original, rtol=1e-12, atol=0)
    return dict(
        seed=seed,
        copies=len(segs["cone_split"]["parent"]),
        draws=draws.tolist(),
        native_cell=native.tolist(),
        native_mass=original.tolist(),
        mass=mass.tolist(),
    )


def compare(calibration, mass):
    """Exact conditional moments of the population mean over independent cell draws."""
    rms = np.sqrt(np.mean(calibration**2, axis=0))
    average = mass.mean(axis=1)
    uniform = np.full(mass.shape[1], 1 / mass.shape[1])
    q = 0.9 * rms / rms.sum() + 0.1 * uniform if rms.any() else uniform

    def variance(prob):
        # Each selected parent gets the single likelihood ratio (1/K)/q_j.
        values = mass * (uniform / prob)
        np.testing.assert_allclose(values @ prob, average, rtol=1e-14, atol=0)
        return float(np.sum((values - average[:, None]) ** 2 * prob) / len(mass) ** 2)

    return dict(
        probability=q.tolist(),
        mean_mass=float(average.mean()),
        uniform_variance=variance(uniform),
        proposal_variance=variance(q),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy-keV", type=int, choices=(30, 300), required=True)
    parser.add_argument("--histories", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.histories < 4:
        parser.error("need at least four histories")
    calibration = panel(args.energy_keV, args.histories, 2)
    held_out = panel(args.energy_keV, args.histories, 1)
    result = compare(np.asarray(calibration["mass"]), np.asarray(held_out["mass"]))
    payload = dict(
        revision=current_revision(),
        energy_keV=args.energy_keV,
        histories=args.histories,
        calibration=calibration,
        held_out=held_out,
        result=result,
    )
    args.out.write_text(json.dumps(payload, allow_nan=False))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
