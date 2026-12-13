"""Contiguous tungsten incident-photon feedback benchmark for issue #2048.

Validation: photon-coupled-shower-benchmark
"""

import argparse
import gzip
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
from annihilation_escape import _load, _write
from cases import LATERAL_MM, MM, apertures, hits
from compare import _gate, _mean_se, _parse
from pyrite_bench import _transport_kwargs

from pyrite._util.hashing import file_sha256

ENERGY_MEV = 4.0
THICKNESS_MM = 4.0
PHOTON_CUTOFF_EV = 1_000.0
CHARGED_CUTOFF_EV = 10_000.0
BLOCKS = 100
EDGES_EV = (1_000, 10_000, 100_000, 504_000, 520_000, 1_000_000, 4_100_000)
SOURCE_MM = -1e-6
MIN_REFERENCE_COUNTS = 1_000
PRODUCTION_CUTS_NM = (1, 10, 300)
GATES = (
    ("direct-transmission", "T", "direct", 5, 0.02),
    ("mid-continuum-transmission", "T", "redist", 2, 0.10),
    ("upper-continuum-transmission", "T", "redist", 4, 0.10),
    ("annihilation-window-transmission", "T", "redist", 3, 0.10),
    ("annihilation-window-reflection", "R", "redist", 3, 0.10),
)


def macro(events: int, seed: int, feedback: bool, production_cut_nm: int) -> str:
    """Geant4 11.4.2 Penelope arm, with a separate charged-stacking control."""
    if events < 1 or seed < 1 or production_cut_nm not in PRODUCTION_CUTS_NM:
        raise ValueError("positive events and seed and a supported production cut are required")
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


def _reference_energy(text):
    """Read TestEm5's reported per-event means at the precision of its summary."""
    fields = {
        "mean_deposited_eV": r"Total energy deposit in absorber per event\s*=",
        "mean_deposited_plus_leaked_eV": r"Energy balance\s*:\s+edep \+ eleak\s*=",
    }
    scale = {"eV": 1, "keV": 1e3, "MeV": 1e6}
    values = {}
    for name, field in fields.items():
        match = re.search(field + r"\s*([\d.eE+-]+)\s+(eV|keV|MeV)\b", text)
        if match is None:
            raise ValueError(f"missing TestEm5 energy summary field {name}")
        values[name] = float(match[1]) * scale[match[2]]
    return values


def _reference_energy_blocks(text, history, energy, events):
    """Keep every primary in the checked reference energy-partition denominator."""
    deposit = []
    charged = []
    worker_prefix = re.compile(r"^G4WT\d+\s*>\s*")
    for line in text.splitlines():
        line = worker_prefix.sub("", line)
        if line.startswith("DEP "):
            _, event, value = line.split()
            deposit.append((int(event), float(value)))
        elif line.startswith("CHG "):
            _, event, track, kinetic, rest = line.split()
            charged.append((int(event), int(track), float(kinetic), float(rest)))
    if not deposit and not charged:
        return None

    deposit.sort()
    if [row[0] for row in deposit] != list(range(events)):
        raise ValueError("expected exactly one energy deposit record per primary")
    deposited = np.array([row[1] for row in deposit])
    n = len(charged)
    ids = [(row[0], row[1]) for row in charged]
    if len(set(ids)) != n or any(not 0 <= event < events for event, _ in ids):
        raise ValueError("invalid or duplicated charged boundary record")
    escaped = np.zeros(events)
    positron_rest = np.zeros(events)
    for event, _, kinetic, rest in charged:
        escaped[event] += kinetic
        positron_rest[event] += rest
    parts = {
        "deposited_eV": deposited,
        "escaped_photon_eV": np.bincount(history, weights=energy, minlength=events),
        "escaped_charged_kinetic_eV": escaped,
        "escaped_positron_rest_eV": positron_rest,
    }
    if not all(np.isfinite(row).all() and (row >= 0).all() for row in parts.values()):
        raise ValueError("invalid energy in reference accounting record")
    parts["unaccounted_eV"] = ENERGY_MEV * 1e6 - sum(parts.values())
    return {key: values.reshape(BLOCKS, -1).sum(axis=1).tolist() for key, values in parts.items()}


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
        energy_summary=_reference_energy(text),
        energy_eV=_reference_energy_blocks(text, history, energy, events),
    )


class _AnnihilationRecorder:
    """Track emitted keys without changing draws, weights, or the shower ledger."""

    transports_positrons = True
    requires_stack_only = True

    def __init__(self, stage):
        self.stage = replace(stage, retain_annihilation=True)
        self.threshold_eV = stage.threshold_eV
        self.keys = set()

    def __call__(self, rows, seed):
        from pyrite.montecarlo.transport.photon_histories import daughter_stream_key

        emitted = self.stage(rows, seed)
        photons = emitted.photons
        keep = photons["from_annihilation"] & (photons["energy_eV"] > self.stage.photon_cutoff_eV)
        self.keys.update(
            daughter_stream_key(rows["key"][parent], ordinal)
            for parent, ordinal in zip(
                photons["parent"][keep], photons["ordinal"][keep], strict=True
            )
        )
        return emitted


def _annihilation_exits(keys, interactions, exits):
    """Follow the outgoing scattered photon, excluding vacancy fluorescence."""
    from pyrite.montecarlo.transport.photon_histories import (
        PHOTON_CHANNEL_ORDER,
        daughter_stream_key,
    )

    scattering = {PHOTON_CHANNEL_ORDER.index(name) for name in ("coherent", "incoherent")}
    for key, channel in zip(interactions["key"], interactions["channel"], strict=True):
        if key in keys and channel in scattering:
            keys.add(daughter_stream_key(key, 0))
    return np.array([key in keys for key in exits["key"]], dtype=bool)


def run_pyrite(
    events: int, seed: int, first_history: int, feedback: bool, *, creators=False
) -> dict:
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

    if feedback and creators:
        stage = _AnnihilationRecorder(stage)
    exits = {key: [] for key in ("history_id", "energy_eV", "position_ang", "direction", "direct")}
    annihilation = []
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
            if creators:
                stage.keys.clear()
            result = track_coupled_histories(*args, charged_stage=stage, **geometry)
            if creators:
                annihilation.append(
                    _annihilation_exits(stage.keys, result.interactions, result.exits)
                )
            residual = coupled_ledger_residual_eV(result.ledger)
            source = (result.exits["round"] == 0) & (result.exits["generation"] == 0)
        else:
            result = track_photon_histories(*args, electron_cutoff_eV=CHARGED_CUTOFF_EV, **geometry)
            residual = ledger_residual_eV(result.ledger)
            source = result.exits["generation"] == 0
            if creators:
                annihilation.append(np.zeros(source.size, dtype=bool))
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
    if creators:
        selected = np.concatenate(annihilation)
        tagged = tally(
            rows["history_id"][selected] - first_history,
            rows["energy_eV"][selected],
            rows["position_ang"][selected],
            rows["direction"][selected],
            rows["direct"][selected],
            events,
        )
        for aperture, parts in record["apertures"].items():
            parts["annihilation_creator"] = tagged["apertures"][aperture]["redist"]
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


def _arm(records, engine, feedback):
    """Check sorted shard identities and assemble block exposure for one arm."""
    if not records:
        raise ValueError(f"missing {engine} feedback={feedback} arm")
    records = sorted(records, key=lambda row: (row["seed"], row.get("first_history", 0)))
    sizes = []
    last_stop = {}
    reference = engine == "geant4-testem5-empenelope"
    for row in records:
        events = row["events"]
        seed = row["seed"]
        first = row.get("first_history", 0)
        if (
            row["engine"] != engine
            or row["feedback"] is not feedback
            or tuple(row["edges_eV"]) != EDGES_EV
            or events < BLOCKS
            or events % BLOCKS
            or (reference and (row["production_cut_nm"] != 1 or seed in last_stop))
            or first < last_stop.get(seed, 0)
        ):
            raise ValueError(f"incompatible or overlapping {engine} shard")
        last_stop[seed] = first + events
        sizes.extend([events // BLOCKS] * BLOCKS)
    return records, np.array(sizes)


def _window(records, aperture, category, index):
    counts = [np.asarray(row["apertures"][aperture][category]) for row in records]
    if any(
        block.shape != (BLOCKS, len(EDGES_EV) - 1)
        or not np.issubdtype(block.dtype, np.integer)
        or np.any(block < 0)
        for block in counts
    ):
        raise ValueError("expected nonnegative integer counts for all history blocks")
    return np.concatenate([block[:, index] for block in counts])


def compare(pyrite_on, pyrite_off, geant4_on, geant4_off):
    """Apply the frozen aperture pilot gates to complete matched arm records."""
    p_on, pn = _arm(pyrite_on, "pyrite-cpu", True)
    p_off, _ = _arm(pyrite_off, "pyrite-cpu", False)
    g_on, gn = _arm(geant4_on, "geant4-testem5-empenelope", True)
    g_off, g0n = _arm(geant4_off, "geant4-testem5-empenelope", False)

    def p_ids(rows):
        return [(r["seed"], r["first_history"], r["events"]) for r in rows]

    if p_ids(p_on) != p_ids(p_off):
        raise ValueError("PyRITE feedback arms must use the same incident histories")
    if {r["seed"] for r in g_on} & {r["seed"] for r in g_off}:
        raise ValueError("Geant4 feedback arms must have independent seeds")

    gates = {}
    for name, aperture, category, index, tolerance in GATES:
        p = _window(p_on, aperture, category, index)
        g = _window(g_on, aperture, category, index)
        enough = int(g.sum()) >= MIN_REFERENCE_COUNTS
        gate = _gate(_mean_se(p, pn), _mean_se(g, gn), tolerance, gated=enough)
        gates[name] = dict(gate, reference_counts=int(g.sum()), qualified=enough)

    sensitivity = {}
    for aperture in ("T", "R"):
        window = (aperture, "redist", 3)
        pd, pse = _mean_se(_window(p_on, *window) - _window(p_off, *window), pn)
        ga, gase = _mean_se(_window(g_on, *window), gn)
        gb, gbse = _mean_se(_window(g_off, *window), g0n)
        gd, gse = ga - gb, float(np.hypot(gase, gbse))
        sensitivity[aperture] = dict(
            pyrite=(pd, pse), geant4=(gd, gse), pass_=bool(pd > 5 * pse and gd > 5 * gse)
        )
    passed = all(g["qualified"] and g["pass_"] for g in gates.values())
    return dict(
        gates=gates,
        sensitivity=sensitivity,
        pass_=passed and any(r["pass_"] for r in sensitivity.values()),
    )


def compare_annihilation_creators(pyrite, geant4):
    """Compare creator-tagged aperture yields in the frozen 504–520 keV window."""
    pyrite, pn = _arm(pyrite, "pyrite-cpu", True)
    geant4, gn = _arm(geant4, "geant4-testem5-empenelope", True)
    index = EDGES_EV.index(504_000)
    report = {}
    for aperture in ("T", "R"):
        p = _window(pyrite, aperture, "annihilation_creator", index)
        g = _window(geant4, aperture, "annihilation_creator", index)
        p_mean, p_se = _mean_se(p, pn)
        g_mean, g_se = _mean_se(g, gn)
        sigma = float(np.hypot(p_se, g_se))
        report[aperture] = dict(
            pyrite=(p_mean, p_se),
            geant4=(g_mean, g_se),
            pyrite_counts=int(p.sum()),
            geant4_counts=int(g.sum()),
            combined_se=sigma,
            difference_in_combined_se=(p_mean - g_mean) / sigma if sigma else None,
        )
    return dict(edges_eV=[EDGES_EV[index], EDGES_EV[index + 1]], apertures=report)


def main():
    import sys

    if sys.argv[1:2] == ["compare"]:
        parser = argparse.ArgumentParser(description=compare.__doc__)
        parser.add_argument("output", type=Path)
        for arm in ("pyrite-on", "pyrite-off", "geant4-on", "geant4-off"):
            parser.add_argument(f"--{arm}", type=Path, nargs="+", required=True)
        args = parser.parse_args(sys.argv[2:])
        report = compare(
            *[
                [_load(path) for path in paths]
                for paths in (args.pyrite_on, args.pyrite_off, args.geant4_on, args.geant4_off)
            ]
        )
        _write(args.output, report)
        return 0 if report["pass_"] else 1

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("macro", "pyrite", "reduce-geant4"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--events", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--feedback", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--first-history", type=int, default=0)
    parser.add_argument("--production-cut-nm", type=int, choices=PRODUCTION_CUTS_NM, default=1)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--creators", action="store_true")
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
        _write(
            args.output,
            run_pyrite(
                args.events,
                args.seed,
                args.first_history,
                args.feedback,
                creators=args.creators,
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
