"""CPU/CUDA coupled-scene pilot for the Faddegon Pb angular benchmark (#1042).

Validation: faddegon-lead-bremsstrahlung
"""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from pyrite.materials import CATALOG
from pyrite.materials._composition import resolve_composition
from pyrite.montecarlo.transport.kinematics import stream_keys
from pyrite.montecarlo.transport.photon_coupling import (
    coupled_ledger_residual_eV,
    track_coupled_histories,
)
from pyrite.montecarlo.transport.photon_histories import daughter_stream_key, photon_stream_key
from pyrite.montecarlo.transport.photon_navigation import PhotonCylinder
from pyrite.montecarlo.transport.photon_reentry import scene_feedback_stage
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables, table_identity
from pyrite.xsgen.elsepa.catalog import resolve_layer_tables
from pyrite.xsgen.sbethe.catalog import resolve_composition_table

ANG_PER_CM = 1e8
BEAM_EV = 15.18e6
PHOTON_CUTOFF_EV = 145e3
CHARGED_CUTOFF_EV = 100e3
RADIUS_CM = 1.583
# Faddegon et al. (2008), Table I and Fig. 2. Bundled compositions and
# square footprints are pilot approximations.
STACK_CM = (
    ("alpha_ti", -3.313, -3.300),
    ("air", -3.300, -2.910),
    ("silicon", -2.910, -2.900),
    ("air", -2.900, -1.6051),
    ("ss304", -1.6051, -1.600),
    ("lead", 0.0, 9.13 / 11.34),
)
# LA-13440 Appendix B uses this grid with a 145 keV transport cutoff.
EDGES_MEV = np.array(
    [
        0.145,
        0.18,
        0.22,
        0.27,
        0.32,
        0.38,
        0.44,
        0.51,
        0.58,
        0.67,
        0.76,
        0.86,
        0.96,
        1.08,
        1.20,
        1.33,
        1.47,
        1.62,
        1.78,
        1.95,
        2.12,
        2.31,
        2.51,
        2.72,
        2.94,
        3.17,
        3.41,
        3.66,
        3.93,
        4.20,
        4.49,
        4.80,
        5.11,
        5.44,
        5.78,
        6.13,
        6.49,
        6.88,
        7.27,
        7.68,
        8.10,
        8.54,
        8.99,
        9.45,
        9.94,
        10.43,
        10.94,
        11.47,
        12.02,
        12.58,
        13.15,
        13.75,
        14.35,
        14.98,
        15.63,
    ]
)
# Radius, lower polar edge, upper polar edge. Narrowing the ring and
# changing the reference radius measure sensitivity to scoring geometry.
RINGS = ((100.0, 3.5, 4.5), (100.0, 3.75, 4.25), (340.0, 3.75, 4.25))


def prepare_scene(backend, vacuum_air, footprint_cm, radiative_cutoff_eV, *, cylinder=False):
    regions = [row for row in STACK_CM if not (vacuum_air and row[0] == "air")]
    keys = [key for key, _, _ in regions]
    compositions = [tuple(resolve_composition(key, catalog=CATALOG)) for key in keys]
    layers = [
        (lo * ANG_PER_CM, hi * ANG_PER_CM, composition)
        for (_, lo, hi), composition in zip(regions, compositions, strict=True)
    ]
    elements = sorted({element for composition in compositions for element, _ in composition})
    stopping = [
        resolve_composition_table(key, composition)
        for key, composition in zip(keys, compositions, strict=True)
    ]
    elastic = [resolve_layer_tables(composition) for composition in compositions]
    brems = load_bremsstrahlung_tables(elements)
    width_ang = footprint_cm * ANG_PER_CM
    boxes = ()
    if cylinder:
        top, bottom, composition = layers.pop()
        boxes = (
            PhotonCylinder(
                (0.0, 0.0, (top + bottom) / 2),
                RADIUS_CM * ANG_PER_CM,
                (bottom - top) / 2,
                composition,
            ),
        )
        width_ang = None  # Upstream absorbers are laterally unbounded.
    stage = scene_feedback_stage(
        layers,
        boxes=boxes,
        width_ang=width_ang,
        height_ang=width_ang,
        stopping_tables=[table.arrays() for table in stopping],
        elastic_tables=[[dict(element.arrays) for element in layer] for layer in elastic],
        bremslib_tables=brems,
        backend=backend,
        transport_core="cuda" if backend == "cuda" else "per-electron",
        transport_precision="fp64",
        energy_model="midpoint",
        atomic_electron_deflection="kawrakow",
        inelastic_model="shell-soft-hard",
        inelastic_materials=keys,
        inelastic_cutoff_eV=30e3,
        E_cut_keV=CHARGED_CUTOFF_EV * 1e-3,
        secondary_threshold_eV=CHARGED_CUTOFF_EV,
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=radiative_cutoff_eV,
        photon_cutoff_eV=PHOTON_CUTOFF_EV,
    )
    pins = {
        "stopping_keys": [table.key for table in stopping],
        "elastic_keys": [
            [[table.key for table in element.tables] for element in layer] for layer in elastic
        ],
        "bremslib": table_identity(brems),
    }
    return stage, pins


def launch_batch(n, seed):
    rng = np.random.default_rng(seed)
    rho = 0.175 * np.sqrt(rng.random(n)) * ANG_PER_CM
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    return {
        "position_ang": np.column_stack(
            (rho * np.cos(phi), rho * np.sin(phi), np.full(n, -3.314 * ANG_PER_CM))
        ),
        "direction": np.tile([0.0, 0.0, 1.0], (n, 1)),
        "kinetic_eV": np.full(n, BEAM_EV),
        # Explicit cascade keys determine transport independently of the batch seed
        # argument. Include the seed here so new batches draw new charged histories.
        "key": stream_keys(seed, n),
    }


class LayerTrace:
    """Passive CPU observer for the cylinder. All indices refer to STACK_CM.

    A scattered photon keeps its emission layer. A photon emitted by a
    feedback electron or positron gets its own layer, even when the root
    source_kind belongs to another material. No transport draws are added.
    """

    def __init__(self, stage):
        self.stage = stage
        self.birth = {}
        self.crossings = []
        self.entries = []

    def __getattr__(self, name):
        return getattr(self.stage, name)

    def initial(self, primary, seed):
        """Observe forward entries at the Pb front before photon feedback."""
        lead = self.stage.regions[-1]

        def observe(rows, visit_seed):
            front = (np.abs(rows["position_ang"][:, 2]) < 1e-6) & (rows["direction"][:, 2] > 0)
            self.entries.extend(
                np.column_stack(
                    (
                        rows["species"][front],
                        rows["kinetic_eV"][front],
                        rows["direction"][front, 2],
                    )
                )
            )
            return lead.stage(rows, visit_seed)

        regions = (*self.stage.regions[:-1], replace(lead, stage=observe))
        return replace(self.stage, regions=regions)(primary, seed)

    def __call__(self, rows, seed):
        """Record the launch key of each photon from charged feedback."""
        result = self.stage(rows, seed)
        photons = result.photons
        keep = photons["energy_eV"] > PHOTON_CUTOFF_EV
        parent = rows["key"][photons["parent"][keep]]
        keys = daughter_stream_key(parent, photons["ordinal"][keep])
        self.record(keys, photons["position_ang"][keep])
        return result

    def record(self, keys, positions):
        for key, z in zip(keys, positions[:, 2] / ANG_PER_CM, strict=True):
            # The slabs are disjoint in z. Fail on a gap or ambiguous interface.
            layers = [i for i, (_, lo, hi) in enumerate(STACK_CM) if lo <= z <= hi]
            if len(layers) != 1 or key in self.birth:
                raise ValueError(f"ambiguous emission at z={z} cm or duplicate photon key")
            self.birth[key] = layers[0]

    def scatter(self, interactions):
        # Compton and Rayleigh continuations are daughter zero in queue order.
        # Vacancy photons from this stack lie below the scoring threshold.
        for key in interactions["key"]:
            self.birth[daughter_stream_key(key, 0)] = self.birth[key]

    def score(self, exits, accepted, ring):
        for i in np.flatnonzero(accepted):
            self.crossings.append(
                (
                    exits["history_id"][i],
                    ring,
                    exits["energy_eV"][i],
                    self.birth[exits["key"][i]],
                    exits["round"][i],
                    exits["generation"][i],
                )
            )


def score_rings(exits, n, trace=None):
    """Count escapes by primary, energy and polar angle on reference spheres."""
    position_cm = exits["position_ang"] / ANG_PER_CM
    direction = exits["direction"]
    along = np.einsum("ij,ij->i", position_cm, direction)
    radius_sq = np.einsum("ij,ij->i", position_cm, position_cm)
    values = []
    for radius, lower, upper in RINGS:
        distance = -along + np.sqrt(along**2 + radius**2 - radius_sq)
        cosine = (position_cm[:, 2] + distance * direction[:, 2]) / radius
        cos_upper, cos_lower = np.cos(np.deg2rad([upper, lower]))
        accepted = (cosine >= cos_upper) & (cosine < cos_lower)
        if trace is not None:
            trace.score(exits, accepted, len(values))
        histogram, _, _ = np.histogram2d(
            exits["history_id"][accepted],
            exits["energy_eV"][accepted] * 1e-6,
            bins=(np.arange(n + 1), EDGES_MEV),
            weights=exits["weight"][accepted],
        )
        values.append(histogram)
    return np.stack(values)


def run_batch(stage, n, seed, backend, trace=None):
    primary = launch_batch(n, seed)
    charged = stage(primary, seed) if trace is None else trace.initial(primary, seed)
    total = charged.escaped_eV + charged.deposited_eV + charged.binding_eV + charged.radiated_eV
    np.testing.assert_allclose(total, primary["kinetic_eV"], rtol=2e-12, atol=1e-8)
    photons = charged.photons
    keep = photons["energy_eV"] > PHOTON_CUTOFF_EV
    if not np.any(keep):
        return np.zeros((len(RINGS), n, len(EDGES_MEV) - 1))
    if trace is not None:
        keys = photon_stream_key(seed + 1, photons["parent"][keep], photons["ordinal"][keep])
        trace.record(keys, photons["position_ang"][keep])
    coupled = track_coupled_histories(
        photons["position_ang"][keep],
        photons["direction"][keep],
        photons["energy_eV"][keep],
        np.ones(np.count_nonzero(keep)),
        photons["parent"][keep],
        photons["ordinal"][keep],
        stage.layers,
        boxes=stage.boxes,
        seed=seed + 1,
        photon_cutoff_eV=PHOTON_CUTOFF_EV,
        charged_stage=stage if trace is None else trace,
        width_ang=stage.width_ang,
        height_ang=stage.height_ang,
        backend=backend,
    )
    np.testing.assert_allclose(coupled_ledger_residual_eV(coupled.ledger), 0.0, atol=1e-6)
    if np.any(coupled.charged["fate"] == "unresolved"):
        raise RuntimeError("photon-born charged feedback exhausted its round budget")
    if trace is not None:
        trace.scatter(coupled.interactions)
    return score_rings(coupled.exits, n, trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--first-batch", type=int, default=0)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--vacuum-air", action="store_true")
    parser.add_argument(
        "--tag-layers",
        action="store_true",
        help="Record photon birth layers and forward charged entries at Pb.",
    )
    footprint = parser.add_mutually_exclusive_group()
    footprint.add_argument("--footprint-cm", type=float)
    footprint.add_argument(
        "--cylinder", action="store_true", help="Use the measured Pb cylinder and upstream slabs."
    )
    parser.add_argument("--radiative-cutoff-keV", type=float, default=CHARGED_CUTOFF_EV / 1e3)
    args = parser.parse_args()
    if args.batch_size < 1 or args.batches < 1 or args.first_batch < 0:
        parser.error("positive batch size and count, and a nonnegative first batch, are required")
    if args.tag_layers and not args.cylinder:
        parser.error("--tag-layers requires --cylinder")
    if args.cylinder and args.backend != "cpu":
        parser.error("the Pb cylinder requires the CPU backend")
    footprint_cm = 2 * RADIUS_CM if args.footprint_cm is None else args.footprint_cm
    if not math.isfinite(footprint_cm) or footprint_cm < 0.35:
        parser.error("the square footprint must contain the 0.35 cm beam spot")
    if not args.cylinder:
        args.footprint_cm = footprint_cm
    radiative_cutoff_eV = 1e3 * args.radiative_cutoff_keV
    if not 0 < radiative_cutoff_eV <= CHARGED_CUTOFF_EV:
        parser.error("the radiative cutoff must be positive and at most the charged cutoff")

    stage, pins = prepare_scene(
        args.backend, args.vacuum_air, footprint_cm, radiative_cutoff_eV, cylinder=args.cylinder
    )
    counts = []
    crossings, entries = [], []
    for batch in range(args.first_batch, args.first_batch + args.batches):
        trace = LayerTrace(stage) if args.tag_layers else None
        tally = run_batch(stage, args.batch_size, 104200 + 2 * batch, args.backend, trace)
        if trace is not None:
            offset = (batch - args.first_batch) * args.batch_size
            crossings.extend((offset + h, *row) for h, *row in trace.crossings)
            entries.extend((batch, *row) for row in trace.entries)
        counts.append(tally)
        print(f"batch {batch}: ring totals {tally.sum(axis=(1, 2)).tolist()}", flush=True)
    extra = {}
    if args.tag_layers:
        extra = dict(
            crossings=np.asarray(crossings).reshape(-1, 6),
            entries=np.asarray(entries).reshape(-1, 4),
            layers=json.dumps(STACK_CM),
        )
    else:
        del args.tag_layers
    np.savez_compressed(
        args.output,
        **extra,
        counts=np.concatenate(counts, axis=1),
        rings=RINGS,
        edges_MeV=EDGES_MEV,
        settings=json.dumps(pins | (vars(args) | {"output": str(args.output)}), sort_keys=True),
    )


if __name__ == "__main__":
    main()
