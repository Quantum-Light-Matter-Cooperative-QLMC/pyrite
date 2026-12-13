"""Contiguous tungsten incident-photon feedback pilot for issue #2048."""

import argparse
import gzip
import re
from pathlib import Path

import numpy as np
from annihilation_escape import _write
from cases import LATERAL_MM, MM, apertures, hits
from compare import _parse
from pyrite_bench import _transport_kwargs

from pyrite._util.hashing import file_sha256

ENERGY_MEV = 4.0
THICKNESS_MM = 4.0
PHOTON_CUTOFF_EV = 1_000.0
CHARGED_CUTOFF_EV = 10_000.0
BLOCKS = 100
EDGES_EV = (1_000, 10_000, 100_000, 504_000, 520_000, 1_000_000, 4_100_000)
SOURCE_MM = -1e-6


def macro(events: int, seed: int, feedback: bool, production_cut_nm: int) -> str:
    """Geant4 11.4.2 Penelope arm, with a separate charged-stacking control."""
    if events < 1 or seed < 1 or production_cut_nm not in (1, 10):
        raise ValueError("positive events and seed and a 1 or 10 nm production cut are required")
    return f"""/control/verbose 0
/run/verbose 0
/run/numberOfThreads 1
/random/setSeeds {seed} 2048
/testem/det/setAbsMat Tungsten
/testem/det/setAbsThick {THICKNESS_MM:g} mm
/testem/det/setAbsYZ {LATERAL_MM:g} mm
/testem/phys/addPhysics empenelope
/process/em/fluo true
/process/em/auger true
/process/em/deexcitationIgnoreCut true
/process/em/pixe true
/process/em/lowestElectronEnergy {CHARGED_CUTOFF_EV / 1000:g} keV
/run/setCut {production_cut_nm} nm
/run/initialize
/testem/gun/setDefault
/gun/particle gamma
/gun/energy {ENERGY_MEV:g} MeV
/gun/position {SOURCE_MM - THICKNESS_MM / 2:.7f} 0 0 mm
/gun/direction 1 0 0
/testem/stack/killSecondaries {0 if feedback else 3}
/run/printProgress 0
/run/beamOn {events}
"""


def tally(history, energy, position, direction, direct, events):
    """Integer aperture hits in fixed energy bins and independent history blocks."""
    if events < BLOCKS or events % BLOCKS:
        raise ValueError(f"events must be a positive multiple of {BLOCKS}")
    if np.any(history < 0) or np.any(history >= events):
        raise ValueError("history id outside the declared range")
    block = history // (events // BLOCKS)
    detectors = {}
    for name, aperture in apertures(THICKNESS_MM).items():
        hit = hits(aperture, position, direction)
        parts = {}
        for label, selected in (("direct", hit & direct), ("redist", hit & ~direct)):
            counts = np.histogram2d(
                block[selected], energy[selected], bins=(np.arange(BLOCKS + 1), EDGES_EV)
            )[0]
            parts[label] = counts.astype(np.int64).tolist()
        detectors[name] = parts
    return dict(events=events, edges_eV=EDGES_EV, apertures=detectors)


def reduce_geant4(log: Path, events: int, seed: int, feedback: bool, production_cut_nm: int):
    """Reduce a completed patched TestEm5 shard, retaining the reference lineage tag."""
    with gzip.open(log, "rt") as stream:
        text = stream.read()
    summary = re.search(r"The run was\s+(\d+) gamma of\s+4(?:\.0+)? MeV", text)
    if summary is None or int(summary[1]) != events or " of Tungsten" not in text:
        raise ValueError("Geant4 run summary does not match the tungsten pilot")
    history, energy, position, direction, creator, direct = _parse(
        [log], THICKNESS_MM, events, source_creator="primary"
    )
    annihilation = creator == "annihil"
    if not feedback and annihilation.any():
        raise ValueError("annihilation photons in the charged-stacking-off arm")
    result = tally(history, energy, position, direction, direct, events)
    tagged = tally(
        history[annihilation],
        energy[annihilation],
        position[annihilation],
        direction[annihilation],
        direct[annihilation],
        events,
    )
    for aperture, parts in result["apertures"].items():
        parts["annihilation_creator"] = tagged["apertures"][aperture]["redist"]
    return dict(
        result,
        engine="geant4-testem5-empenelope",
        feedback=feedback,
        seed=seed,
        production_cut_nm=production_cut_nm,
        log_sha256=file_sha256(log),
    )


def run_pyrite(events: int, seed: int, first_history: int, feedback: bool) -> dict:
    """Transport one shard with explicit feedback selection and retain energy terms."""
    from pyrite.montecarlo.transport.photon_coupling import (
        coupled_ledger_residual_eV,
        track_coupled_histories,
    )
    from pyrite.montecarlo.transport.photon_feedback import cascade_feedback_stage
    from pyrite.montecarlo.transport.photon_histories import (
        ledger_residual_eV,
        track_photon_histories,
    )

    if events < BLOCKS or events % BLOCKS or first_history < 0:
        raise ValueError("invalid shard size or history offset")

    transport, composition, tables = _transport_kwargs("W") if feedback else ({}, None, {})
    if not feedback:
        from annihilation_escape import composition as photon_composition

        composition = photon_composition("W")
    layers = [(0.0, THICKNESS_MM * MM, composition)]
    lateral = LATERAL_MM * MM
    if feedback:
        transport.update(
            inelastic_model="shell-soft-hard",
            inelastic_cutoff_eV=1_000.0,
            inelastic_materials=["tungsten"],
            secondary_threshold_eV=CHARGED_CUTOFF_EV,
        )
        stage = cascade_feedback_stage(
            layers,
            photon_cutoff_eV=PHOTON_CUTOFF_EV,
            width_ang=lateral,
            height_ang=lateral,
            **transport,
        )

    exits = {key: [] for key in ("history_id", "energy_eV", "position_ang", "direction", "direct")}
    budgets = {}
    for start in range(0, events, 100):
        n = min(100, events - start)
        history = first_history + np.arange(start, start + n)
        args = (
            np.tile([0.0, 0.0, SOURCE_MM * MM], (n, 1)),
            np.tile([0.0, 0.0, 1.0], (n, 1)),
            np.full(n, ENERGY_MEV * 1e6),
            np.ones(n),
            history,
            np.zeros(n, dtype=np.int64),
            layers,
        )
        geometry = dict(
            seed=seed, photon_cutoff_eV=PHOTON_CUTOFF_EV, width_ang=lateral, height_ang=lateral
        )
        if feedback:
            result = track_coupled_histories(*args, charged_stage=stage, **geometry)
            residual = coupled_ledger_residual_eV(result.ledger)
            source = (result.exits["round"] == 0) & (result.exits["generation"] == 0)
        else:
            result = track_photon_histories(*args, electron_cutoff_eV=CHARGED_CUTOFF_EV, **geometry)
            residual = ledger_residual_eV(result.ledger)
            source = result.exits["generation"] == 0
        if not result.ledger["complete"].all() or np.any(abs(residual) > 1e-6):
            raise RuntimeError("unresolved photon histories or energy ledger imbalance")
        for key, parts in exits.items():
            parts.append(source if key == "direct" else result.exits[key])
        for key, values in result.ledger.items():
            if key.endswith("_eV"):
                budgets.setdefault(key, []).append(values)

    rows = {key: np.concatenate(parts) for key, parts in exits.items()}
    record = tally(
        rows["history_id"] - first_history,
        rows["energy_eV"],
        rows["position_ang"],
        rows["direction"],
        rows["direct"],
        events,
    )
    return dict(
        record,
        engine="pyrite-cpu",
        seed=seed,
        first_history=first_history,
        feedback=feedback,
        tables=tables,
        energy_eV={
            key: np.concatenate(parts).reshape(BLOCKS, -1).sum(axis=1).tolist()
            for key, parts in budgets.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("macro", "pyrite", "reduce-geant4"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--events", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--feedback", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--first-history", type=int, default=0)
    parser.add_argument("--production-cut-nm", type=int, choices=(1, 10), default=1)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.engine == "macro":
        args.output.write_text(macro(args.events, args.seed, args.feedback, args.production_cut_nm))
    elif args.engine == "reduce-geant4":
        if args.log is None:
            parser.error("reduce-geant4 requires --log")
        _write(
            args.output,
            reduce_geant4(
                args.log,
                args.events,
                args.seed,
                args.feedback,
                args.production_cut_nm,
            ),
        )
    else:
        _write(args.output, run_pyrite(args.events, args.seed, args.first_history, args.feedback))


if __name__ == "__main__":
    main()
