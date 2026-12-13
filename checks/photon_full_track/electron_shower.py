"""Capture the production photon aperture for the #2048 electron-source pilot."""

import argparse
import gzip
import re
from pathlib import Path

import numpy as np
from annihilation_escape import _write
from cases import APERTURE_MM, DISTANCE_MM, LATERAL_MM, MM
from compare import _parse
from coupled_shower import EDGES_EV, ENERGY_MEV, PHOTON_CUTOFF_EV, THICKNESS_MM, tally
from coupled_shower import macro as incident_photon_macro

import pyrite as pr
from pyrite._util.hashing import file_sha256
from pyrite.config import FixedSampling, KernelTuning

FILTER_THICKNESS_MM = 1.0
FILTER_CENTER_MM = 6.5


def scene(histories, samples_per_primary, seed, *, feedback, filtered):
    """Build a finite W slab, with an optional named W plate across a vacuum gap."""
    if histories < 1 or samples_per_primary < 1 or not 0 <= seed < 2**64:
        raise ValueError("positive history/proposal counts and an unsigned seed are required")

    beam = pr.Beam(
        energy_keV=ENERGY_MEV * 1000,
        transverse=pr.beams.PointSpot(),
        longitudinal=pr.beams.PointBunch(),
    )
    target = pr.geometry.Slab(
        "tungsten",
        thickness_ang=THICKNESS_MM * MM,
        tilt_deg=0.0,
        allow_normal_incidence=True,
        footprint=pr.geometry.Footprint(LATERAL_MM, LATERAL_MM),
    )
    pose = pr.detectors.PlanarPose((0, 0, THICKNESS_MM + DISTANCE_MM))
    detector = pr.detectors.PlanarDetector(pose, size_mm=(APERTURE_MM, APERTURE_MM))
    filters = ()
    if filtered:
        filters = (
            pr.geometry.FilterPlate(
                "tungsten",
                FILTER_THICKNESS_MM,
                (LATERAL_MM, LATERAL_MM),
                pr.detectors.PlanarPose((0, 0, FILTER_CENTER_MM)),
            ),
        )
    physics = pr.Physics(
        cxr_source="none",
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=1000.0,
        radiative_cutoff_eV=1000.0,
        elastic_model="elsepa",
        atomic_electron_deflection="kawrakow",
        straggling=False,
        photon_transport=pr.PhotonTransport(
            EDGES_EV,
            n_samples=histories * samples_per_primary,
            charged_feedback=feedback,
            photon_cutoff_eV=PHOTON_CUTOFF_EV,
            electron_cutoff_eV=1000.0,
            source_ceiling_eV=ENERGY_MEV * 1e6,
        ),
    )
    numerics = pr.Numerics(
        seed=seed,
        sampling=FixedSampling(cxr_histories=histories, brem_histories=histories),
        execution=KernelTuning(transport_core="per-electron"),
    )
    return pr.Scene(beam, target, detector, filters=filters, physics=physics, numerics=numerics)


def run_pyrite(histories, samples_per_primary, seed, *, feedback, filtered):
    """Score once via the public production selector and retain weighted bin integrals."""
    result = pr.simulate(
        scene(histories, samples_per_primary, seed, feedback=feedback, filtered=filtered)
    )
    tally = result.aperture
    if tally.n_primaries != histories or tally.n_proposals != histories * samples_per_primary:
        raise RuntimeError("electron population or source proposal budget changed during scoring")
    widths = np.diff(tally.edges_eV)
    return dict(
        schema="photon-coupled-electron-pilot.v1",
        seed=seed,
        events=tally.n_primaries,
        proposals=tally.n_proposals,
        feedback=tally.charged_feedback,
        filtered=filtered,
        edges_eV=tally.edges_eV.tolist(),
        direct_per_primary=(tally.direct_per_primary_eV * widths).tolist(),
        redistributed_per_primary=(tally.redistributed_per_primary_eV * widths).tolist(),
        out_of_bin_per_primary=tally.unbinned_detected_per_primary,
        source_identity=tally.source_identity_digest,
        observation_identity=tally.observation_identity_digest,
        provenance=tally.provenance,
    )


def macro(events, seed, feedback):
    """Use an isolated, ancestry-selective TestEm5 build with a 1 keV stop."""
    return (
        incident_photon_macro(events, seed, feedback, 1)
        .replace("/gun/particle gamma", "/gun/particle e-")
        .replace(
            "/process/em/lowestElectronEnergy 10 keV", "/process/em/lowestElectronEnergy 1 keV"
        )
        .replace("/run/initialize", "/process/eLoss/fluct false\n/run/initialize")
        + "/run/dumpCouples\n"
    )


def reduce_geant4(log, events, seed, feedback, *, filtered=False):
    """Reduce the primary-bremsstrahlung lineage from the patched reference."""
    with gzip.open(log, "rt") as stream:
        text = stream.read()
        summary = re.search(
            r"The run was\s+(\d+) e- of\s+4(?:\.0+)? MeV through 4 mm +of Tungsten", text
        )
    if summary is None or int(summary[1]) != events:
        raise ValueError("reference log has no matching completed tungsten electron run")
    if ("2048 matched W filter: centre 6.5 mm, thickness 1 mm" in text) != filtered:
        raise ValueError("reference log does not match the requested filter geometry")
    history, energy, position, direction, _, direct = _parse(
        [log], THICKNESS_MM, events, source_creator="eBrem"
    )
    return dict(
        tally(history, energy, position, direction, direct, events),
        schema="photon-coupled-electron-reference.v1",
        seed=seed,
        feedback=feedback,
        filtered=filtered,
        log_sha256=file_sha256(log),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pyrite", "macro", "reduce-geant4"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--events", type=int, required=True)
    parser.add_argument("--samples-per-primary", type=int)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--feedback", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--filtered", action="store_true")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.mode == "macro":
        args.output.write_text(macro(args.events, args.seed, args.feedback))
    elif args.mode == "reduce-geant4":
        if args.log is None:
            parser.error("reduce-geant4 requires --log")
        _write(
            args.output,
            reduce_geant4(args.log, args.events, args.seed, args.feedback, filtered=args.filtered),
        )
    else:
        if args.samples_per_primary is None:
            parser.error("pyrite requires --samples-per-primary")
        _write(
            args.output,
            run_pyrite(
                args.events,
                args.samples_per_primary,
                args.seed,
                feedback=args.feedback,
                filtered=args.filtered,
            ),
        )


if __name__ == "__main__":
    main()
