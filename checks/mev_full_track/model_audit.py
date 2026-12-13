"""Report-only #440 comparisons of existing models. Run as a module from the repo root.

Validation: high-energy-full-track, finite-foil-soft-radiation
"""

import argparse
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np

from checks.mev_full_track.compare import HIGH_CASES, REFERENCE, TARGETS, _egs_arrays
from pyrite._util.hashing import file_sha256
from pyrite.montecarlo.transport.hard_radiative import build_radiative_partition
from pyrite.validation.brem_sources import load_seltzer_berger
from pyrite.xsgen._run import run_program
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
from pyrite.xsgen.sbethe.deck import SbetheDeck
from pyrite.xsgen.sbethe.parse import parse_stopping
from pyrite.xsgen.sources import resolve_source
from pyrite.xsgen.toolchain import build

# NIST ESTAR text interface, collision MeV cm²/g at 300 and 1000 MeV.
ESTAR = {"Si": {300: 2.006, 1000: 2.099}, "W": {300: 1.498, 1000: 1.576}}
ESTAR_DELTA = {"Si": {300: 8.325, 1000: 10.72}, "W": {300: 7.433, 1000: 9.771}}


def switch(table, sb, plasma, length):
    """Compare the two sides at equal reduced energy, using a 1 keV cut."""
    report = {}
    for name, wp, x0 in (
        ("vacuum", 0, None),
        ("dielectric", plasma, None),
        ("joint", plasma, length),
    ):
        low, high = [
            build_radiative_partition(
                table,
                t,
                1e3,
                plasma_energy_eV=wp,
                seltzer_berger=sb,
                radiation_length_ang=x0 if t > 1e8 else None,
            )
            for t in (1e8, np.nextafter(1e8, np.inf))
        ]

        def scaled(p):
            return np.interp(
                [0.001, 0.5, 0.9, 0.99, 1.0],
                p.photon_grid_eV / p.incident_energy_eV,
                p.scaled_sdcs_mb,
            )

        # The last directly tabulated BremsLib node in the extension is 0.95.
        tip_low, tip_high = [
            build_radiative_partition(
                table,
                t,
                0.95 * t,
                plasma_energy_eV=wp,
                seltzer_berger=sb,
                radiation_length_ang=x0 if t > 1e8 else None,
            ).hard_stopping_cs_eV_cm2
            for t in (low.incident_energy_eV, high.incident_energy_eV)
        ]
        report[name] = dict(
            tip_change_over_low_total=(tip_high - tip_low) / low.total_stopping_cs_eV_cm2,
            hard_rate_ratio=high.hard_rate_cs_cm2 / low.hard_rate_cs_cm2,
            soft_stopping_ratio=high.soft_stopping_cs_eV_cm2 / low.soft_stopping_cs_eV_cm2,
            total_stopping_ratio=high.total_stopping_cs_eV_cm2 / low.total_stopping_cs_eV_cm2,
            scaled_sdcs_ratios=(scaled(high) / scaled(low)).tolist(),
        )
    return report


def quiet_losses(raw, case, index, energy):
    """Reapply the no-recorded-photon selection separately within each shard."""
    losses = {"pyrite": [], "egsnrc": []}
    for j in range(10):
        _, exit_egs, _, emitters_egs, _ = _egs_arrays(
            raw / f"{case}_{j}.log.gz", case, 101 + index + 4 * j, brems="NIST"
        )
        with np.load(raw / f"{case}_highenergy-flight_{j}.npz") as shard:
            meta = json.loads(str(shard["meta"]))
            if (meta["case"], meta["first_batch"], meta["transport_core"]) != (
                case,
                200 * j,
                "highenergy-flight",
            ):
                raise ValueError(f"wrong flight shard {case} {j}")
            for code, exits, ids in (
                ("pyrite", shard["E_exit_eV"], shard["photon_primary"]),
                ("egsnrc", exit_egs, emitters_egs),
            ):
                if (
                    exits.shape != (10000,)
                    or not np.issubdtype(ids.dtype, np.integer)
                    or np.any((ids < 0) | (ids >= 10000))
                    or not np.all(np.isfinite(exits))
                ):
                    raise ValueError(f"invalid primary range {case} {j}")
                mask = np.bincount(ids.astype(np.int64), minlength=10000) == 0
                losses[code].append((energy * 1e6 - exits[mask]) / 1e3)
    return {
        code: dict(count=sum(map(len, parts)), median_keV=float(np.median(np.concatenate(parts))))
        for code, parts in losses.items()
    }


def stopping(raw):
    controls = {r["case"]: r for r in json.loads((REFERENCE / "geant4_sb_only.json").read_text())}
    source = resolve_source("sbethe")
    binary = build(source, "sbethe")
    decks = {}
    records = {}
    for i, (case, (target, energy)) in enumerate(HIGH_CASES.items()):
        element, rho, _, cm = TARGETS[target]
        if element not in decks:
            z, excitation = {"Si": (14, 173.0), "W": (74, 727.0)}[element]
            deck = SbetheDeck(
                name=element, composition={z: 1.0}, density_g_cm3=rho, mean_excitation_eV=excitation
            )
            run = run_program(
                binary,
                data_dirs=source.data_dirs,
                stdin_text=deck.render(),
                outputs=("stp.dat", "stplogb.dat"),
            )
            decks[element] = (
                parse_stopping(run.outputs["stp.dat"]),
                np.loadtxt(BytesIO(run.outputs["stplogb.dat"])),
            )
        table, logs = decks[element]
        # Both beam energies are nodes on the original electron grid.
        (node,) = np.flatnonzero(table.energy_ev == energy * 1e6)
        (terms,) = logs[logs[:, 0] == energy * 1e6]
        thickness_ang = cm * 1e8
        ref = controls[case]
        records[case] = dict(
            **quiet_losses(raw, case, i, energy),
            geant4=dict(
                count=ref["no_emission_primaries"],
                median_keV=ref["no_emission_median_loss_eV"] / 1e3,
            ),
            estar_keV=ESTAR[element][energy] * rho * cm * 1e3,
            corrected_keV=table.stopping_ev_per_angstrom[node] * thickness_ang / 1e3,
            no_shell_keV=table.stopping_no_shell_ev_per_angstrom[node] * thickness_ang / 1e3,
            shell_per_electron=terms[4],
            sbethe_delta=2 * terms[5],
            estar_delta=ESTAR_DELTA[element][energy],
        )
    return records


# E146 hep-ex/9703016v1, Figs. 11(e,f), 12(b), 13(b). Each pair of windows
# has equal log width. See README for vector marker extraction and baselines.
WINDOWS = ((1, 20, 5), (10, 20, 5), (25, 43, 10))


def e146_shapes(source):
    """Read marker coordinates as text only. Each panel has a linear y axis.

    The plotting program draws some points twice in 11(f). Use one height
    per bin, verify horizontal registration and exclude the clipped low end.
    """
    digests = {
        11: "e0b05dcea3f16587c409c8d2ebfc981ba5c3259189fbcf47c3bd935114e51874",
        12: "e95de018fc00b2f67fcb1599f79c23fa657efc7bc783a2da6caf03b952a9c576",
        13: "a143e283c64caa8c546816dbfdcc2351051896e093a6b20b2ca71bd83b890a77",
    }
    figures = {}
    for number, digest in digests.items():
        path = source / f"fig{number}.ps"
        if file_sha256(path) != digest:
            raise ValueError(f"unexpected E146 source {path}")
        figures[number] = " ".join(path.read_text(encoding="ascii").split())
    result = {}
    for number, panel, x0, y0, width in (
        (11, "fig11e", 1179, 204, 726),
        (11, "fig11f", 1928, 204, 725),
        (12, "fig12b", 1123, 721, 839),
        (13, "fig13b", 1123, 721, 839),
    ):
        plot = figures[number].split(f"{x0} {y0} C ")[1].split(" NC ")[0]
        bins = {}
        for x, y in re.findall(r"(\d+) (\d+) m20", plot):
            position = (int(x) - x0) * 85 / width - 0.5
            index = round(position)
            height = int(y) - y0
            if abs(position - index) > 0.15 or bins.setdefault(index, height) != height:
                raise ValueError(f"ambiguous E146 marker in {panel}")
        ratios = []
        for a, b, n in WINDOWS if number == 11 else WINDOWS[:2]:
            if panel == "fig11f" and a == 1:
                ratios.append(None)
            else:
                ratios.append(
                    sum(bins[a + i] for i in range(n)) / sum(bins[b + i] for i in range(n))
                )
        result[panel] = ratios
    return result


def gold(table, sb, source):
    rows = json.loads((REFERENCE / "finite_foil.json").read_text())
    foil = next(
        r for r in rows if r["material"] == "Au" and r["angular_radius_over_inverse_gamma"] == 80
    )
    result = e146_shapes(source)
    edges = 2e5 * 10 ** (np.arange(54) / 25)
    for name, wp, length in (
        ("vacuum", 0, None),
        ("dielectric", foil["plasma_eV"], None),
        ("joint", foil["plasma_eV"], 3.344e7),
    ):

        def rate(cut, wp=wp, length=length):
            return build_radiative_partition(
                table,
                foil["kinetic_eV"],
                edges[cut],
                seltzer_berger=sb,
                plasma_energy_eV=wp,
                radiation_length_ang=length,
            ).hard_rate_cs_cm2

        result[name] = [(rate(a) - rate(a + n)) / (rate(b) - rate(b + n)) for a, b, n in WINDOWS]
    for j, depth in enumerate(foil["thickness_um"]):
        total = np.asarray(foil["per_log_eV"]["mean"])[:, j, foil["components"].index("total")]
        centers = np.sqrt(edges[:25] * edges[1:26])
        spectrum = np.interp(np.log(centers), np.log(foil["energy_eV"]), total)
        result[f"foil_{depth}um"] = [
            spectrum[a : a + n].sum() / spectrum[b : b + n].sum() for a, b, n in WINDOWS[:2]
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("e146", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = load_bremsstrahlung_tables(["W", "Si", "Au"])
    sb = load_seltzer_berger()
    jumps = {}
    for element, rho, mass, _ in TARGETS.values():
        plasma = 28.816 * np.sqrt(rho * tables[element].atomic_number / mass)
        jumps[element] = switch(tables[element], sb, plasma, {"Si": 9.37e8, "W": 3.504e7}[element])
    report = dict(switch=jumps, stopping=stopping(args.raw), gold=gold(tables["Au"], sb, args.e146))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
