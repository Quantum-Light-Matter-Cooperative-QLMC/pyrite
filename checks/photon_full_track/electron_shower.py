"""Capture the production photon aperture for the #2048 electron-source benchmark.

Validation: photon-coupled-shower-benchmark
"""

import argparse
import gzip
import re
import sys
from pathlib import Path

import numpy as np
from annihilation_escape import _load, _write
from cases import APERTURE_MM, DISTANCE_MM, LATERAL_MM, MM
from compare import _gate, _mean_se, _parse
from coupled_shower import BLOCKS, EDGES_EV, ENERGY_MEV, PHOTON_CUTOFF_EV, THICKNESS_MM, tally
from coupled_shower import macro as incident_photon_macro

import pyrite as pr
from pyrite._util.hashing import file_sha256
from pyrite.config import FixedSampling, KernelTuning, RadiationNumerics

FILTER_THICKNESS_MM = 1.0
FILTER_CENTER_MM = 6.5


def scene(histories, samples_per_primary, seed, *, feedback, filtered, directional_nodes=None):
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
    radiation = RadiationNumerics()
    if directional_nodes is not None:
        if directional_nodes < 2:
            raise ValueError("directional grid requires at least two nodes")
        grid = np.geomspace(PHOTON_CUTOFF_EV, ENERGY_MEV * 1e6 - 1, directional_nodes)
        radiation = RadiationNumerics(energy_bins=pr.detectors.EnergyBins(brem=grid))
    numerics = pr.Numerics(
        radiation=radiation,
        seed=seed,
        sampling=FixedSampling(cxr_histories=histories, brem_histories=histories),
        execution=KernelTuning(transport_core="per-electron"),
    )
    return pr.Scene(beam, target, detector, filters=filters, physics=physics, numerics=numerics)


def run_pyrite(histories, samples_per_primary, seed, *, feedback, filtered, directional_nodes=None):
    """Score once via the public production selector and retain weighted bin integrals."""
    result = pr.simulate(
        scene(
            histories,
            samples_per_primary,
            seed,
            feedback=feedback,
            filtered=filtered,
            directional_nodes=directional_nodes,
        )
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
        directional_nodes=directional_nodes,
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


def _arm(records, schema, *, feedback, filtered):
    """Validate one scene, arm and binning. Each independent shard seed is unique."""
    n_bins = len(EDGES_EV) - 1
    records = sorted(records, key=lambda row: row["seed"])
    if len({row["seed"] for row in records}) != len(records) or len(records) < 2:
        raise ValueError("need at least two uniquely seeded shards per arm")
    counts = {"direct": [], "redist": []}
    sizes = []
    for row in records:
        n = row["events"]
        if (
            row["schema"] != schema
            or row["filtered"] is not filtered
            or row["feedback"] is not feedback
            or tuple(row["edges_eV"]) != EDGES_EV
            or n < 1
        ):
            raise ValueError("electron shower arm has incompatible scene, schema or exposure")
        if schema == "photon-coupled-electron-pilot.v1":
            counts["direct"].append(np.asarray(row["direct_per_primary"])[None, :] * n)
            counts["redist"].append(np.asarray(row["redistributed_per_primary"])[None, :] * n)
            sizes.append(n)
        else:
            if n < BLOCKS or n % BLOCKS:
                raise ValueError("reference exposure must divide evenly into its history blocks")
            for name in counts:
                values = np.asarray(row["apertures"]["T"][name])
                if values.shape != (BLOCKS, n_bins) or values.dtype.kind not in "iu":
                    raise ValueError("reference arm must contain integer aperture counts per block")
                counts[name].append(values)
            sizes.extend([n // BLOCKS] * BLOCKS)

    counts = {label: np.concatenate(parts, axis=0) for label, parts in counts.items()}
    if any(
        values.shape != (len(sizes), n_bins) or not np.isfinite(values).all() or (values < 0).any()
        for values in counts.values()
    ):
        raise ValueError("aperture arm contains invalid bin counts")
    return records, np.asarray(sizes), counts


def compare(pyrite_on, pyrite_off, geant4_on, geant4_off, *, filtered):
    """Report paired PyRITE and independent Geant4 uncertainty for the feedback effect."""
    py = "photon-coupled-electron-pilot.v1"
    ge = "photon-coupled-electron-reference.v1"
    p_ids, pn, p = _arm(pyrite_on, py, feedback=True, filtered=filtered)
    p0_ids, _, p0 = _arm(pyrite_off, py, feedback=False, filtered=filtered)
    g_ids, gn, g = _arm(geant4_on, ge, feedback=True, filtered=filtered)
    g0_ids, g0n, g0 = _arm(geant4_off, ge, feedback=False, filtered=filtered)
    pairing = ("seed", "events", "proposals", "directional_nodes", "source_identity")
    if any(
        any(a[key] != b[key] for key in pairing) for a, b in zip(p_ids, p0_ids, strict=True)
    ) or not np.array_equal(p["direct"], p0["direct"]):
        raise ValueError(
            "PyRITE arms must share source identity, proposal budget and direct tallies"
        )
    if {row["seed"] for row in g_ids} & {row["seed"] for row in g0_ids}:
        raise ValueError("Geant4 arms must use independent seeds")

    windows = [(k, k + 1) for k in range(len(EDGES_EV) - 1)] + [(2, len(EDGES_EV) - 1)]
    report = []
    for lo, hi in windows:
        pdirect = _mean_se(p["direct"][:, lo:hi].sum(axis=1), pn)
        gdirect = _mean_se(g["direct"][:, lo:hi].sum(axis=1), gn)
        pr_on = p["redist"][:, lo:hi].sum(axis=1)
        pr_off = p0["redist"][:, lo:hi].sum(axis=1)
        g_on = g["redist"][:, lo:hi].sum(axis=1)
        g_off = g0["redist"][:, lo:hi].sum(axis=1)
        gr, gre = _mean_se(g_on, gn)
        gr0, gre0 = _mean_se(g_off, g0n)
        report.append(
            dict(
                edges_eV=[EDGES_EV[lo], EDGES_EV[hi]],
                pyrite_direct=pdirect,
                geant4_direct=gdirect,
                pyrite_redistributed=_mean_se(pr_on, pn),
                geant4_redistributed=(gr, gre),
                pyrite_feedback_delta=_mean_se(pr_on - pr_off, pn),
                geant4_feedback_delta=(gr - gr0, float(np.hypot(gre, gre0))),
                geant4_redistributed_counts=int(g_on.sum()),
            )
        )
    return dict(
        filtered=filtered,
        pyrite_histories=int(pn.sum()),
        geant4_histories=int(gn.sum()),
        geant4_control_histories=int(g0n.sum()),
        units="photons per incident electron",
        windows=report,
    )


def qualify_contiguous(report):
    """Apply the frozen held-out acceptance rules for the contiguous electron scene."""
    if report["filtered"]:
        raise ValueError("the contiguous electron gates require the unfiltered scene")
    windows = {tuple(row["edges_eV"]): row for row in report["windows"]}
    broad = windows[100_000, EDGES_EV[-1]]
    peak = windows[504_000, 520_000]
    exposure = (
        report["pyrite_histories"] >= 768
        and min(report["geant4_histories"], report["geant4_control_histories"]) >= 2_400_000
        and peak["geant4_redistributed_counts"] >= 1000
    )
    gates = {
        "direct_above_100kev": _gate(broad["pyrite_direct"], broad["geant4_direct"], 0.10),
        "redistributed_above_100kev": _gate(
            broad["pyrite_redistributed"], broad["geant4_redistributed"], 0.10
        ),
        "511kev_feedback_increment": _gate(
            peak["pyrite_feedback_delta"], peak["geant4_feedback_delta"], 0.10
        ),
    }
    py_delta, py_se = peak["pyrite_feedback_delta"]
    g_delta, g_se = peak["geant4_feedback_delta"]
    sensitivity = bool(py_se > 0 and g_se > 0 and py_delta > 5 * py_se and g_delta > 5 * g_se)
    return dict(
        exposure=exposure,
        sensitivity=sensitivity,
        gates=gates,
        pass_=exposure and sensitivity and all(gate["pass_"] for gate in gates.values()),
    )


def _compare_command(argv):
    parser = argparse.ArgumentParser(description=compare.__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--filtered", action="store_true")
    parser.add_argument("--qualify-contiguous", action="store_true")
    for arm in ("pyrite-on", "pyrite-off", "geant4-on", "geant4-off"):
        parser.add_argument(f"--{arm}", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    arms = (args.pyrite_on, args.pyrite_off, args.geant4_on, args.geant4_off)
    report = compare(*[[_load(path) for path in arm] for arm in arms], filtered=args.filtered)
    if args.qualify_contiguous:
        report["qualification"] = qualify_contiguous(report)
    _write(args.output, report)
    return 0 if report.get("qualification", {}).get("pass_", True) else 1


def main():
    if sys.argv[1:2] == ["compare"]:
        return _compare_command(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pyrite", "macro", "reduce-geant4"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--events", type=int, required=True)
    parser.add_argument("--samples-per-primary", type=int)
    parser.add_argument("--directional-nodes", type=int)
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
                directional_nodes=args.directional_nodes,
            ),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
