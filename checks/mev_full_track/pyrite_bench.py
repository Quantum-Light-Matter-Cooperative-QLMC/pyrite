"""PyRITE side of the 3-100 MeV full-track benchmark against Geant4 TestEm5 (#439).

Usage:
  pyrite_bench.py CASE NE FIRST_BATCH OUT_NPZ [--elastic-npz TABLE_NPZ]
                  [--transport-core per-electron|lockstep]

Use --transport-core highenergy for the separate #440 CPU reference at
300 or 1000 MeV. It has no atomic-electron deflection.
Use highenergy-flight for the ordinary FP64 electron core with the candidate
banks and Kawrakow deflection. The separate highenergy-refined control
doubles upper radiative incident intervals per decade with identical seeds.

Runs the production transport stack on one case of ``make_macros.CASES``:
ELSEPA elastic scattering, SBETHE collision stopping, coupled BremsLib
radiative loss at a 1 keV hard cutoff (dielectric suppression on, as in every
coupled run), Kawrakow atomic-electron deflection, midpoint energy, no
straggling, a 10 keV electron stop and the per-electron CPU core (or
``--transport-core lockstep``, whose step-major rows are regrouped per
primary, #1618), on a
1 cm x 1 cm footprint as in the macros (``setAbsYZ``). Like the Geant4
reference, only the primary is transported.

Batch ``b`` (50 primaries) uses seed ``43900 + b``. Elastic scattering is
analog, so a primary scattered to grazing can need ~1e5 steps (W at 3 MeV);
``max_steps`` is 300,000 and batches stay small because rows are
preallocated as ``batch x max_steps``. The output holds, per
primary, the fate (0 transmitted, 1 reflected, 2 absorbed, 3 side exit), exit kinetic
energy and exit cosine to the beam axis; per hard photon, the primary index,
photon energy, pre-emission primary energy and cosine to the parent
direction; and the primary track length binned by row-mean energy on the
macros' h63 grid (1000 bins over ``[0, E0]``). ``--elastic-npz`` replaces
the production ELSEPA arrays with a table written by
``point_nucleus_table.py`` (single-element targets only).

Validation: mev-full-track-transport, high-energy-full-track
"""

import json
import sys
import time

import numpy as np

from pyrite.materials import CATALOG
from pyrite.montecarlo.transport import TransportLUTConfig
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from pyrite.montecarlo.transport.batching import resolve_transport_core
from pyrite.montecarlo.transport.events import (
    EVENT_CUTOFF,
    EVENT_EXIT_BOTTOM,
    EVENT_EXIT_SIDE,
    EVENT_EXIT_TOP,
    EVENT_HARD_RADIATIVE,
)
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
from pyrite.xsgen.elsepa.catalog import resolve_layer_tables
from pyrite.xsgen.sbethe.catalog import resolve_composition_table

AVOGADRO = 6.02214076e23
BATCH = 50
MAX_STEPS = 300_000
#: element -> (catalog/SBETHE key, density g/cm^3, atomic weight, thickness Angstrom)
TARGETS = {"w": ("W", 19.3, 183.84, 1.0e6), "si": ("silicon", 2.329, 28.085, 1.0e7)}
ENERGIES_MEV = (3, 10, 30, 50, 100)
CASES = {f"{t}_{e}mev": (t, float(e)) for t in TARGETS for e in ENERGIES_MEV}
HIGH_CASES = {f"{t}_{e}mev": (t, float(e)) for t in TARGETS for e in (300, 1000)}
FLIGHT_CASES = HIGH_CASES | {
    f"{t}_{e}mev": (t, float(e)) for t in TARGETS for e in (99, 100, 101, 3000, 10000)
}
TRACK_BINS = 1000


def _composition(target):
    key, rho, A, _ = TARGETS[target]
    if key == "silicon":
        # Catalog silicon: its SBETHE and muffin-tin ELSEPA tables are
        # identity-matched to this density (Geant4 G4_Si: 2.33 g/cm^3).
        return key, "Si", CATALOG.crystal("silicon").composition[0][1]
    return key, key, rho * AVOGADRO / A / 1e24


def _high_energy_case(case, ne, first_batch):
    """Separate validation driver with the same reduction schema. Validation: high-energy-slab"""
    from pyrite.validation.high_energy_slab import benchmark_slab, track

    target, energy_MeV = HIGH_CASES[case]
    initial = energy_MeV * 1e6
    _, element, _ = _composition(target)
    thickness = TARGETS[target][3]
    slab = benchmark_slab(element, initial)
    track_um = np.zeros(TRACK_BINS)
    fate, exits, cosines = [], [], []
    photons = []
    t0 = time.perf_counter()
    for start in range(0, ne, BATCH):
        seed = 44000 + first_batch + start // BATCH
        rng = np.random.default_rng(seed)
        for i in range(start, min(ne, start + BATCH)):
            h = track(slab, initial, thickness, rng, track_um=track_um)
            balance = h.terminal_eV + h.continuous_eV + sum(k for _, k, _ in h.photons)
            if not np.isclose(balance, initial, rtol=1e-10, atol=1e-4):
                raise RuntimeError(f"primary {i} failed energy closure")
            fate.append(h.fate)
            exits.append(0.0 if h.fate == 2 else h.terminal_eV)
            cosines.append(h.cos_exit)
            photons.extend((i, t, k, c) for t, k, c in h.photons)
    primary, t, k, c = np.asarray(photons).reshape(-1, 4).T
    return dict(
        fate=np.array(fate, dtype=np.int8),
        E_exit_eV=np.array(exits),
        cos_exit=np.array(cosines),
        photon_primary=primary.astype(np.int64),
        photon_T_eV=t,
        photon_k_eV=k,
        photon_cos=c,
        track_length_um=track_um,
        track_edges_keV=np.linspace(0, initial / 1e3, TRACK_BINS + 1),
        meta=json.dumps(
            dict(
                case=case,
                Ne=ne,
                first_batch=first_batch,
                density_per_ang3=slab.density_ang3,
                thickness_ang=thickness,
                sbethe="extended-electron-10GeV",
                elsepa="joined-HEBORN-10-per-decade",
                transport_core="highenergy",
                bremslib=slab.brem.key,
                radiative=dict(
                    plasma_energy_eV_by_layer=[slab.plasma_eV],
                    radiation_length_ang=slab.radiation_length_ang,
                    model="SB-Migdal-Schiff",
                    cutoff_eV=1000.0,
                ),
                runtime_s=time.perf_counter() - t0,
            ),
            default=str,
        ),
    )


def run_case(case, ne, first_batch, elastic_npz=None, transport_core="per-electron"):
    if transport_core == "highenergy":
        if elastic_npz is not None or ne <= 0 or first_batch < 0:
            raise ValueError(
                "highenergy requires a positive count, nonnegative first batch and native elastic panels"
            )
        return _high_energy_case(case, ne, first_batch)
    candidate = transport_core in ("highenergy-flight", "highenergy-refined")
    intervals = 80 if transport_core == "highenergy-refined" else 40
    if candidate and (elastic_npz is not None or ne <= 0 or first_batch < 0):
        raise ValueError(
            "highenergy-flight requires a positive count, nonnegative first batch and native elastic panels"
        )
    core = "per-electron" if candidate else transport_core
    resolved = resolve_transport_core(core, BATCH)
    if resolved != core:  # PYRITE_MC_TRANSPORT_CORE overrides the request
        raise RuntimeError(f"requested core {core!r} resolves to {resolved!r}")
    target, E0_MeV = (FLIGHT_CASES if candidate else CASES)[case]
    key, element, density = _composition(target)
    thickness = TARGETS[target][3]
    composition = [(element, density)]
    E0_keV = E0_MeV * 1e3
    if candidate:
        from pyrite.validation.high_energy_radiative import prepare_electron_layer
        from pyrite.validation.high_energy_slab import benchmark_slab

        # Keep the upper bank identical for the three switch diagnostics.
        maximum = max(101.0, E0_MeV)
        slab = benchmark_slab(element, maximum * 1e6)
        assert slab.joined_elastic is not None
        composition = [(element, slab.density_ang3)]
        density = slab.density_ang3
        elastic = [slab.joined_elastic]
        stopping = dict(
            stopping_energy_eV=slab.energy_eV,
            stopping_eV_per_angstrom=slab.stopping_eV_ang,
        )
        brem = {element: slab.brem}
        sbethe_id, elsepa_id = "extended-electron-10GeV", "joined-HEBORN-10-per-decade"
        nodes = np.geomspace(
            1e8, maximum * 1e6, 1 + int(np.ceil(intervals * np.log10(maximum / 100)))
        )
        layer = prepare_electron_layer(
            composition, brem, slab.sb, 1e4, nodes, slab.radiation_length_ang
        )
        extra = dict(
            _electron_radiative_layers=(layer,),
            max_dE_frac=0.005,
            radiative_moments="table",
            transport_precision="fp64",
        )
    else:
        sbethe = resolve_composition_table(key, composition)
        elsepa = resolve_layer_tables(composition)
        elastic = [dict(e.arrays) for e in elsepa]
        if elastic_npz is not None:
            with np.load(elastic_npz) as table:
                if [t.key for t in elsepa[0].tables] != [str(table["production_key"])]:
                    raise RuntimeError(
                        f"{elastic_npz} does not replace the {element} production table"
                    )
                elastic = [{name: table[name] for name in elastic[0]}]
        stopping = sbethe.arrays()
        brem = load_bremsstrahlung_tables([element])
        sbethe_id, elsepa_id = sbethe.key, [[t.key for t in e.tables] for e in elsepa]
        extra = {}
    kwargs = dict(
        elastic_model="elsepa",
        elastic_tables=[elastic],
        stopping_tables=[stopping],
        atomic_electron_deflection="kawrakow",
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=1000.0,
        bremslib_tables=brem,
        energy_model="midpoint",
        straggling=False,
        E_cut_keV=10.0,
        crystal_width_mm=10.0,
        crystal_height_mm=10.0,
        transport_core=core,
        max_steps=MAX_STEPS,
        transport_lut_config=TransportLUTConfig(enabled=False),
        **extra,
    )
    edges = np.linspace(0.0, E0_keV, TRACK_BINS + 1)
    track_um = np.zeros(TRACK_BINS)
    fate, E_exit, cos_exit = [], [], []
    ph_primary, ph_k, ph_T, ph_cos = [], [], [], []
    radiative = None
    t0 = time.perf_counter()
    for b, start in enumerate(range(0, ne, BATCH), start=first_batch):
        n = min(BATCH, ne - start)
        r = simulate_trajectories(
            E0_keV=E0_keV,
            Ne=n,
            composition=composition,
            thickness_ang=thickness,
            seed=(44000 if candidate else 43900) + b,
            **kwargs,
        )
        radiative = r["radiative"]
        # Lockstep rows are step-major; a stable sort keeps each history's order.
        order = np.argsort(np.asarray(r["electron_id"]), kind="stable")
        eid = np.asarray(r["electron_id"])[order]
        kind = np.asarray(r["event_kind"])[order]
        Es, Ee = np.asarray(r["E_start_keV"])[order], np.asarray(r["E_end_keV"])[order]
        v = np.asarray(r["v_hat"])[order]
        axis = np.asarray(r["initial_v_hat"])[0]
        L = np.asarray(r["L_ang"])[order]
        if np.any(np.diff(eid) < 0):
            raise RuntimeError("rows are not grouped by electron")
        last = np.r_[np.flatnonzero(np.diff(eid)), eid.size - 1]
        if last.size != n:
            raise RuntimeError(f"{last.size} terminal rows for {n} primaries")
        codes = np.full(n, -1, dtype=np.int8)
        codes[kind[last] == EVENT_EXIT_BOTTOM] = 0
        codes[kind[last] == EVENT_EXIT_TOP] = 1
        codes[kind[last] == EVENT_CUTOFF] = 2
        codes[kind[last] == EVENT_EXIT_SIDE] = 3
        if np.any(codes < 0):
            raise RuntimeError(f"unexpected terminal events {np.unique(kind[last])}")
        fate.append(codes)
        E_exit.append(np.where(codes == 2, 0.0, Ee[last] * 1e3))
        cos_exit.append(v[last] @ axis)
        all_k = np.asarray(r["hard_radiative_k_eV"])[order]
        # A photon may finish a history by putting the primary below cutoff.
        hard = np.flatnonzero(all_k > 0 if candidate else kind == EVENT_HARD_RADIATIVE)
        k = all_k[hard]
        n_hat = np.asarray(r["hard_radiative_direction"])[order][hard]
        ph_primary.append(start + eid[hard] - eid[0])
        ph_k.append(k)
        ph_T.append(Ee[hard] * 1e3)  # hard rows end at the pre-emission energy
        ph_cos.append(np.sum(n_hat * v[hard], axis=1))
        track_um += np.histogram(0.5 * (Es + Ee), edges, weights=L * 1e-4)[0]
        print(f"{case} batch {b}: {n} primaries, {kind.size} rows", flush=True)
    return dict(
        fate=np.concatenate(fate),
        E_exit_eV=np.concatenate(E_exit),
        cos_exit=np.concatenate(cos_exit),
        photon_primary=np.concatenate(ph_primary),
        photon_k_eV=np.concatenate(ph_k),
        photon_T_eV=np.concatenate(ph_T),
        photon_cos=np.concatenate(ph_cos),
        track_length_um=track_um,
        track_edges_keV=edges,
        meta=json.dumps(
            dict(
                case=case,
                Ne=ne,
                first_batch=first_batch,
                density_per_ang3=density,
                thickness_ang=thickness,
                sbethe=sbethe_id,
                elsepa=elsepa_id,
                elastic_override=None if elastic_npz is None else "point-nucleus",
                transport_core=transport_core,
                bremslib=brem[element].key,
                radiative={k: v for k, v in radiative.items() if k != "bremslib_tables"},
                runtime_s=time.perf_counter() - t0,
            ),
            default=str,
        ),
    )


def main(argv):
    elastic_npz, transport_core = None, "per-electron"
    if "--transport-core" in argv:
        i = argv.index("--transport-core")
        transport_core = argv[i + 1]
        argv = argv[:i] + argv[i + 2 :]
    if "--elastic-npz" in argv:
        i = argv.index("--elastic-npz")
        elastic_npz = argv[i + 1]
        argv = argv[:i] + argv[i + 2 :]
    case, ne, first, out = argv[0], int(argv[1]), int(argv[2]), argv[3]
    np.savez_compressed(out, **run_case(case, ne, first, elastic_npz, transport_core))


if __name__ == "__main__":
    main(sys.argv[1:])
