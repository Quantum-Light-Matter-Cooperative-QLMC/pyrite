"""Batch spectra from PyRITE's production continuum for the Faddegon Pb case."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from pilot import ANG_PER_CM, BEAM_EV, PHOTON_CUTOFF_EV, RADIUS_CM, STACK_CM

import pyrite as pr
from pyrite.config import FixedSampling, KernelTuning, RadiationNumerics
from pyrite.detectors import EnergyBins, PointDetector
from pyrite.geometry import Footprint, Layer, Stack
from pyrite.transport import simulate_trajectories

ANGLES_DEG = (3.5, 4.0, 4.5)
ENERGY_EV = np.geomspace(PHOTON_CUTOFF_EV, BEAM_EV, 129)
ENERGY_EV[[0, -1]] = PHOTON_CUTOFF_EV, BEAM_EV
# Disjoint from the seeds used in the discrete pilot.
FIRST_SEED = 1_042_000


def run_batch(batch_size, seed):
    """Reuse one production trajectory population at all three angles."""
    disk_sigma_mm = 0.875
    beam = pr.Beam(
        energy_keV=BEAM_EV / 1e3,
        transverse=pr.beams.Spot(disk_sigma_mm * np.sqrt(8 * np.log(2))),
        longitudinal=pr.beams.PointBunch(),
    )
    # Stack represents contiguous layers, so the vacuum interval collapses.
    layers = [Layer(key, (hi - lo) * ANG_PER_CM) for key, lo, hi in STACK_CM]
    side_mm = 20 * RADIUS_CM
    target = Stack(
        layers, tilt_deg=0, allow_normal_incidence=True, footprint=Footprint(side_mm, side_mm)
    )
    # The public case builder currently lacks shell keys for passive layers.
    physics = pr.Physics(
        cxr_source="none",
        inelastic_model="continuous",
        straggling=True,
        radiative_cutoff_eV=1000,
    )
    numerics = pr.Numerics(
        sampling=FixedSampling(cxr_histories=batch_size, brem_histories=batch_size),
        radiation=RadiationNumerics(energy_bins=EnergyBins(brem=ENERGY_EV)),
        seed=seed,
        execution=KernelTuning(transport_core="per-electron"),
    )
    tracks = simulate_trajectories(beam, target, physics=physics, numerics=numerics)
    densities = []
    yields = []
    for angle in ANGLES_DEG:
        brem = pr.score_spectra(tracks, PointDetector(angle)).brem
        if brem.sampling != "nodes":
            raise RuntimeError("expected the production continuum to be a node density")
        np.testing.assert_array_equal(brem.photon_energy_eV, ENERGY_EV)
        band = brem.integrate((PHOTON_CUTOFF_EV, BEAM_EV))
        if not band.complete or not np.all(np.isfinite(brem.density)):
            raise RuntimeError("production continuum is incomplete or nonfinite")
        densities.append(brem.density)
        yields.append(band.inside)
    return np.stack(densities), np.array(yields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--first-batch", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.batches < 1 or args.first_batch < 0:
        parser.error("positive batch size and count, and a nonnegative first batch, are required")

    spectra, yields, seeds = [], [], []
    with warnings.catch_warnings():
        warnings.filterwarnings("once", message="thick-target screen:.*")
        for batch in range(args.first_batch, args.first_batch + args.batches):
            seed = FIRST_SEED + batch
            density, band = run_batch(args.batch_size, seed)
            spectra.append(density)
            yields.append(band)
            seeds.append(seed)
            print(f"batch {batch}: integrated yields {band.tolist()}", flush=True)
    with args.output.with_suffix(".partial").open("wb") as temp:
        np.savez_compressed(
            temp,
            angles_deg=ANGLES_DEG,
            energy_eV=ENERGY_EV,
            density=np.stack(spectra),
            integrated_yield=np.stack(yields),
            seeds=np.array(seeds),
            settings=json.dumps(
                {
                    "batch_size": args.batch_size,
                    "first_batch": args.first_batch,
                    "batches": args.batches,
                },
                sort_keys=True,
            ),
        )
    args.output.with_suffix(".partial").replace(args.output)


if __name__ == "__main__":
    main()
