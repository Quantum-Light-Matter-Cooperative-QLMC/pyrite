"""Score filter-born photon feedback on the production aperture and TestEm5.

The matched control prunes only photons with a gamma -> charged transition
in the downstream W plate anywhere in their ancestry. Each hit enters once,
including after re-entry. Counts in a block are sums, before dividing by its
incident electrons. See the named-filter protocol in README.md (#2063).
Validation: photon-named-filter-feedback
"""

import argparse
import gzip
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
from annihilation_escape import _write
from cases import LATERAL_MM, MM, apertures, hits
from compare import _parse
from coupled_shower import BLOCKS, EDGES_EV, THICKNESS_MM
from electron_shower import FILTER_CENTER_MM, FILTER_THICKNESS_MM, macro, run_pyrite

from pyrite._util.hashing import file_sha256

SCHEMA = "photon-named-filter.v1"
TARGET, FILTER = 1, 2
SAMPLES = 160
NODES = 64


def tag_births(position_ang, inherited):
    """Accumulate ancestry at the charged launch, before any material visits.

    The finite, disjoint W boxes are aligned to sample z. In particular a
    target birth followed by emission in the plate retains only the target
    bit. Empty vacuum cannot own a launch. Validation: photon-named-filter-feedback
    """
    x, y, z = np.asarray(position_ang).T / MM
    target = (z >= 0) & (z <= THICKNESS_MM)
    plate = abs(z - FILTER_CENTER_MM) <= FILTER_THICKNESS_MM / 2
    lateral = np.maximum(abs(x), abs(y)) <= LATERAL_MM / 2
    if not np.all(lateral & (target ^ plate)):
        raise ValueError("charged birth outside the two tungsten bodies")
    return inherited | np.where(plate, FILTER, TARGET)


def counts(block, energy_eV, weights, tags, *, blocks):
    """Raw aperture counts, clustered by history block with all zeros retained.

    For independent particle transport, removing filter-born charged daughters
    removes precisely their descendant subtrees. The paired control includes
    target-only feedback. Its difference from all hits is the sum of filter-only
    and mixed hits. Validation: photon-named-filter-feedback
    """
    block, energy, tags = map(np.asarray, (block, energy_eV, tags))
    if not np.isin(tags, (0, TARGET, FILTER, TARGET | FILTER)).all():
        raise ValueError("invalid ancestry tag")
    if np.any((block < 0) | (block >= blocks)) or not np.isfinite(energy).all():
        raise ValueError("invalid history block or photon energy")

    def tally(mask):
        selected = None if weights is None else np.asarray(weights)[mask]
        return np.bincount(block[mask], weights=selected, minlength=blocks).tolist()

    broad = (energy >= 100_000) & (energy < EDGES_EV[-1])
    plate = (tags & FILTER) != 0
    return dict(
        all=tally(broad),
        control=tally(broad & ~plate),
        target_only=tally(broad & (tags == TARGET)),
        filter_only=tally(broad & (tags == FILTER)),
        mixed=tally(broad & (tags == (TARGET | FILTER))),
        filter_peak=tally(plate & (energy >= 504_000) & (energy < 520_000)),
    )


def _record(engine, events, seed, veto, sums, births, crossings, **pins):
    if veto and any(sums["filter_only"] + sums["mixed"]):
        raise ValueError("filter ancestry survived the physical veto")
    return dict(
        schema=SCHEMA,
        engine=engine,
        events=events,
        seed=seed,
        veto=veto,
        counts=sums,
        births=births,
        crossings=crossings,
        **pins,
    )


def pyrite_block(events, seed, *, veto=False, verify=False):
    """Observe one single-process production score without editing transport.

    The continuum root kind is zero. Use this integer metadata field to carry
    two lineage bits through the existing parent map, scattering and subsequent
    photon rounds. The uninstrumented replay checks all aperture bins.
    """
    from pyrite.montecarlo.transport import photon_coupling as coupling
    from pyrite.montecarlo.transport.photon_histories import ELECTRON, POSITRON
    from pyrite.montecarlo.transport.photon_reentry import SceneFeedbackStage

    book, track = coupling._book_stage, coupling.track_coupled_histories
    navigate, contains = SceneFeedbackStage._next, SceneFeedbackStage.contains
    observed = []
    crossings = [0, 0]

    def tag(ledger, rows, result, cutoff):
        tagged = tag_births(rows["position_ang"], rows["source_kind"])
        return book(ledger, dict(rows, source_kind=tagged), result, cutoff)

    def trace(*args, **kwargs):
        stage = kwargs["charged_stage"]
        if (
            stage.material_indices != (0, 1)
            or len(stage.layers) != 1
            or tuple(stage.layers[0][:2]) != (0, THICKNESS_MM * MM)
            or stage.width_ang != LATERAL_MM * MM
            or stage.height_ang != LATERAL_MM * MM
            or tuple(map(tuple, stage.layers[0][2]))
            != tuple(map(tuple, stage.boxes[0].composition))
            or kwargs["max_rounds"] != 64
            or kwargs["max_generations"] != 1000
            or np.any(kwargs["source_kind"])
        ):
            raise ValueError("unexpected production scene or root source kind")
        result = track(*args, **kwargs)
        observed.append(result)
        return result

    def visits(stage, rows, previous=None):
        body, distance = navigate(stage, rows, previous)
        if previous is not None:
            for i in (0, 1):
                crossings[i] += int(
                    np.count_nonzero((previous == 1 - i) & (body == i) & np.isfinite(distance))
                )
        return body, distance

    def admit(stage, rows):
        inside = contains(stage, rows)
        if veto:
            inside &= tag_births(rows["position_ang"], 0) != FILTER
        return inside

    def simulate():
        return run_pyrite(
            events, SAMPLES, seed, feedback=True, filtered=True, directional_nodes=NODES
        )

    with (
        patch.object(coupling, "_book_stage", tag),
        patch.object(coupling, "track_coupled_histories", trace),
        patch.object(SceneFeedbackStage, "_next", visits),
        patch.object(SceneFeedbackStage, "contains", admit),
    ):
        score = simulate()
    if verify and score != simulate():
        raise RuntimeError("lineage instrumentation changed the production score")
    (history,) = observed
    if not np.all(history.ledger["complete"]) or not score["feedback"]:
        raise ValueError("incomplete charged feedback")
    charges = history.charged
    bodies = tag_births(charges["position_ang"], 0)
    launched = charges["fate"] == "launched"
    if not np.array_equal(launched, bodies != FILTER if veto else np.ones_like(launched)):
        raise ValueError("unexpected photon-born charged admission")
    births = [
        int(np.count_nonzero((bodies == body) & (charges["species"] == species)))
        for body in (TARGET, FILTER)
        for species in (ELECTRON, POSITRON)
    ]
    exits = history.exits
    selected = exits["detected"].astype(bool)
    tags = exits["source_kind"].astype(int)
    if not np.array_equal(tags != 0, exits["round"] > 0):
        raise ValueError("charged-round and ancestry tags disagree")
    sums = counts(
        np.zeros(selected.sum(), dtype=int),
        exits["energy_eV"][selected],
        exits["weight"][selected],
        tags[selected],
        blocks=1,
    )
    production = np.add(score["direct_per_primary"], score["redistributed_per_primary"])
    if not np.isclose(sums["all"][0], production[2:].sum() * events, atol=0, rtol=1e-11):
        raise ValueError("tagged counts do not reproduce the production aperture")
    return _record(
        "pyrite",
        events,
        seed,
        veto,
        sums,
        births,
        crossings,
        provenance=score["provenance"],
        verified_untagged=verify,
    )


# A neutral, non-interacting track sees each boundary exactly once. TestEm5
# places the target centre at x=0, so its filter occupies x in [4, 5] mm.
PROBES = {
    "forward": (-6, 0, 1),
    "reverse": (6, 0, -1),
    "miss": (-6, 25.01, 1),
}


def probe_macro(probe):
    x, y, dx = PROBES[probe]
    commands = macro(1, 206300, True).split("/gun/particle")[0]
    return commands + (
        f"/gun/particle geantino\n/gun/energy 4 MeV\n/gun/position {x} {y} 0 mm\n"
        f"/gun/direction {dx} 0 0\n/run/beamOn 1\n"
    )


def verify_paths(paths):
    """Require actual pre-step material, next physical volume and boundary x."""
    volumes = ["World", "Absorber", "World", "TungstenFilter", "World"]
    for name, (_, _, dx) in PROBES.items():
        names = volumes[::dx] if name != "miss" else ["World"]
        edges = {"forward": [-6, -2, 2, 4, 5, 8], "reverse": [6, 5, 4, 2, -2, -8], "miss": [-6, 8]}
        expected = [
            [volume, "G4_Galactic" if volume == "World" else "Tungsten", lo, hi, nxt]
            for volume, lo, hi, nxt in zip(
                names, edges[name][:-1], edges[name][1:], [*names[1:], "outside"], strict=True
            )
        ]
        if paths[name] != expected:
            raise ValueError(f"wrong Geant4 material boundary in {name}: {paths[name]}")


def read_paths(directory):
    paths = {}
    for name in PROBES:
        log = (directory / f"{name}.log").read_text()
        paths[name] = [
            [body, material, float(x0), float(x1), nxt]
            for body, material, x0, x1, nxt in re.findall(
                r"PATH (\S+) (\S+) (\S+) (\S+) (\S+)", log
            )
        ]
    verify_paths(paths)
    return paths


def _verify_reference(text, events):
    """Check the resolved reference settings and an end marker per primary."""
    required = (
        r"geant4-11-04-patch-02",
        r"PhysicsList::AddPhysicsList: <empenelope>",
        r"Checking overlaps for volume TungstenFilter:0 \(G4Box\) \.\.\. OK!",
        r"2048 matched W filter: centre 6.5 mm, thickness 1 mm",
        r"Lowest e\+e- kinetic energy\s+1 keV",
        r"Fluctuations of dE/dx are enabled\s+0",
        r"Fluorescence enabled\s+1",
        r"Auger electron cascade enabled\s+1",
        r"PIXE atomic de-excitation enabled\s+1",
        r"De-excitation module ignores cuts\s+1",
        r"Material : Tungsten\s+Range cuts\s+: +gamma +10 Ang +e- +10 Ang +e\+ +10 Ang.*\n"
        r"\s*Energy thresholds\s+: +gamma +990 eV +e- +990 eV +e\+ +990 eV",
        rf"The run was\s+{events} e- of 4 MeV through 4 mm +of Tungsten \(density: 19.3 g/cm3 \)",
    )
    for pattern in required:
        if not re.search(pattern, text):
            raise ValueError(f"reference missing {pattern}")
    if re.search(r"Overlap is detected|GeomNav|Fatal Exception|COMMAND NOT FOUND", text):
        raise ValueError("invalid reference geometry or commands")
    ids = [int(n) for n in re.findall(r"^DEP (\d+) ", text, re.MULTILINE)]
    if sorted(ids) != list(range(events)):
        raise ValueError("expected one end-of-event record per incident electron")


def geant4_blocks(log, commands, events, seed, *, veto=False):
    """Reduce the tagged exits to 100 equal incident-history blocks."""
    if events < BLOCKS or events % BLOCKS or commands.read_text() != macro(events, seed, not veto):
        raise ValueError("wrong reference exposure or macro")
    with gzip.open(log, "rt") as stream:
        text = re.sub(r"^G4WT\d+\s*>\s*", "", stream.read(), flags=re.MULTILINE)
    _verify_reference(text, events)
    history, energy, position, direction, _, direct = _parse([log], THICKNESS_MM, events)
    tags = np.array([int(m) for m in re.findall(r"^GAM (?:\S+ ){10}([0-3])$", text, re.MULTILINE)])
    if tags.shape != history.shape or np.any(direct & (tags != 0)):
        raise ValueError("missing or inconsistent Geant4 lineage tags")
    if np.any((history < 0) | (history >= events)):
        raise ValueError("invalid Geant4 history id")
    selected = hits(apertures(THICKNESS_MM)["T"], position, direction)
    sums = counts(
        history[selected] // (events // BLOCKS),
        energy[selected],
        None,
        tags[selected],
        blocks=BLOCKS,
    )
    volumes = ("Absorber", "TungstenFilter")
    births = [text.count(f"BIRTH {v} {species}\n") for v in volumes for species in ("e-", "e+")]
    crossings = [text.count(f"CROSS {v}\n") for v in volumes]
    return _record(
        "geant4",
        events,
        seed,
        veto,
        sums,
        births,
        crossings,
        macro_sha256=file_sha256(commands),
        log_sha256=file_sha256(log),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("pyrite", "macro", "reduce"):
        cmd = sub.add_parser(name)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--events", type=int, required=True)
        cmd.add_argument("--seed", type=int, required=True)
        cmd.add_argument("--veto", action="store_true")
        if name == "pyrite":
            cmd.add_argument("--verify-untagged", action="store_true")
        if name == "reduce":
            cmd.add_argument("--log", type=Path, required=True)
            cmd.add_argument("--macro", type=Path, required=True)
    sub.add_parser("probes")
    sub.add_parser("verify-paths")
    args = parser.parse_args()
    if args.action == "probes":
        for probe in PROBES:
            Path(f"{probe}.mac").write_text(probe_macro(probe))
    elif args.action == "verify-paths":
        _write(Path("paths.json"), read_paths(Path.cwd()))
    elif args.action == "macro":
        args.output.write_text(macro(args.events, args.seed, not args.veto))
    elif args.action == "pyrite":
        _write(
            args.output,
            pyrite_block(args.events, args.seed, veto=args.veto, verify=args.verify_untagged),
        )
    else:
        _write(
            args.output, geant4_blocks(args.log, args.macro, args.events, args.seed, veto=args.veto)
        )


if __name__ == "__main__":
    main()
