"""Capture primary electron transport for the frozen #1040 tungsten study."""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.mev_full_track.pyrite_bench import TARGETS, _composition
from pyrite._mixed_elastic_policy import MixedElasticParameters
from pyrite.montecarlo.transport import TransportLUTConfig
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from pyrite.montecarlo.transport.events import TERMINAL_EVENTS
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
from pyrite.xsgen.elsepa.catalog import PRODUCTION_ENERGIES_EV, joined_arrays, resolve_layer_tables
from pyrite.xsgen.elsepa.generate import element_request
from pyrite.xsgen.sbethe.catalog import resolve_composition_table
from pyrite.xsgen.store import require


def added_elsepa_energies(subdivisions):
    """New log-spaced knots in each native interval above the 10 keV cutoff."""
    native = np.asarray(PRODUCTION_ENERGIES_EV)
    lower = native[:-1][native[:-1] >= 10_000]
    upper = native[1:][native[:-1] >= 10_000]
    fractions = np.arange(1, subdivisions, 2) / subdivisions
    return (lower[:, None] * (upper / lower)[:, None] ** fractions).ravel()


def refined_elsepa(entry, subdivisions):
    """Join generated panels to the exact native rows on the same angular grid."""
    arrays = [entry.arrays]
    tables = list(entry.tables)
    if subdivisions > 1 and len(entry.tables) != 1:
        raise ValueError("the ELSEPA ladder requires a free-atom table")
    for rung in range(1, subdivisions.bit_length()):
        rung = 2**rung
        request, _ = element_request(entry.z, added_elsepa_energies(rung))
        table = require(request.key, hint="generate the #1040 ELSEPA refinement panels first")
        panel = joined_arrays(table.arrays())
        if not np.array_equal(panel["mu"], entry.arrays["mu"]):
            raise ValueError("refinement panel does not use the native ELSEPA angular grid")
        tables.append(table)
        arrays.append(panel)
    if len(arrays) == 1:
        return dict(entry.arrays), tables
    order = np.argsort(np.concatenate([panel["energy_eV"] for panel in arrays]))
    merged = {
        name: np.concatenate([panel[name] for panel in arrays])[order]
        for name in entry.arrays
        if name != "mu"
    }
    return dict(mu=entry.arrays["mu"], **merged), tables


def capture(args):
    key, element, density = _composition("w")
    composition = [(element, density)]
    (elastic,) = resolve_layer_tables(composition)
    elastic_arrays, elastic_tables = refined_elsepa(elastic, args.elsepa_energy_subdivisions)
    stopping = resolve_composition_table(key, composition)
    brem = None if args.radiation_off else load_bremsstrahlung_tables([element])
    options = dict(
        composition=composition,
        thickness_ang=TARGETS["w"][3],
        elastic_model="elsepa",
        elastic_tables=[[elastic_arrays]],
        stopping_tables=[stopping.arrays()],
        atomic_electron_deflection="kawrakow",
        energy_model="midpoint",
        max_dE_frac=args.max_de_frac,
        straggling=False,
        E_cut_keV=10.0,
        crystal_width_mm=10.0,
        crystal_height_mm=10.0,
        transport_core="per-electron",
        max_steps=args.max_steps,
        transport_lut_config=TransportLUTConfig(enabled=False),
        radiative_model="uncoupled",
        _complete_hard_photons=False,
    )
    if args.mixed:
        options["mixed_elastic"] = MixedElasticParameters(
            c1=args.max_de_frac, c2=args.max_de_frac, max_step_um=args.mixed_max_step_um
        )
    if brem is not None:
        options.update(
            radiative_model="bremslib-soft-hard",
            radiative_cutoff_eV=1000.0,
            bremslib_tables=brem,
        )
    path = args.output.with_suffix(".rows")
    with path.open("xb") as stream:
        for start in range(0, args.histories, args.batch):
            segments = simulate_trajectories(
                E0_keV=1000.0 * args.energy,
                Ne=min(args.batch, args.histories - start),
                seed=args.seed,
                _electron_start=start,
                **options,
            )
            rows_for_batch(segments, start).tofile(stream)
    print(
        json.dumps(
            {
                "seed": args.seed,
                "histories": args.histories,
                "energy_MeV": args.energy,
                "max_dE_frac": args.max_de_frac,
                "mixed_elastic": options.get("mixed_elastic"),
                "radiation_off": args.radiation_off,
                "density_atom_per_ang3": density,
                "sbethe": stopping.key,
                "elsepa": [[table.key for table in elastic_tables]],
                "elsepa_energy_subdivisions": args.elsepa_energy_subdivisions,
                "elsepa_manifest_sha256": [table.digest for table in elastic_tables],
                "bremslib": None if brem is None else brem[element].key,
            },
            default=str,
        )
    )


def rows_for_batch(segments, start):
    ids = np.asarray(segments["electron_id"])
    kind = np.asarray(segments["event_kind"])
    terminal = np.where(np.isin(kind, [int(event) for event in TERMINAL_EVENTS]), kind, 0)
    before = np.asarray(segments["E_end_keV"])
    hard = segments.get("hard_radiative_k_eV")
    after = before if hard is None else before - 1e-3 * np.asarray(hard)
    direction = np.asarray(segments["v_hat"])
    outgoing = direction.copy()
    outgoing[:-1] = np.where((ids[1:] == ids[:-1])[:, None], direction[1:], direction[:-1])
    return np.column_stack(
        (
            ids + start,
            np.asarray(segments["L_ang"]) * 1e-4,
            np.asarray(segments["r_mid"]) * 1e-4,
            direction,
            segments["E_start_keV"],
            before,
            np.maximum(after, 0.0),
            outgoing,
            terminal,
        )
    ).astype("<f8", copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("energy", type=int, choices=(3, 30, 100))
    parser.add_argument("histories", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-de-frac", type=float, default=0.05)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--mixed-max-step-um", type=float, default=1.0)
    parser.add_argument("--elsepa-energy-subdivisions", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--radiation-off", action="store_true")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=300_000)
    args = parser.parse_args()
    if min(args.histories, args.batch, args.max_steps) <= 0 or not 0 < args.max_de_frac <= (
        0.2 if args.mixed else 1.0
    ):
        parser.error("positive counts and a valid positive max-de-frac required")
    capture(args)


if __name__ == "__main__":
    main()
