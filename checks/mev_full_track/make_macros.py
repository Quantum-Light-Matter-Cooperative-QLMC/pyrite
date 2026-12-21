"""TestEm5 macros for the 3-100 MeV full-track benchmark (issue #439).

Each case is an electron pencil beam at normal incidence on a 1 cm lateral
slab. Physics matches PyRITE's production scope: ``empenelope``, no loss
fluctuations or fluorescence, a 10 keV electron stop, photons produced above
the 990 eV PenBrem floor (1 nm gamma range cut), no delta rays (1 km electron
range cut), and every secondary killed at creation without depositing energy
(``killSecondaries 2``), so only the primary is transported and the deposit
is its continuous loss.
"""

import argparse
from pathlib import Path

#: case -> (TestEm5 material, thickness, energy MeV); events per case below.
CASES = {
    f"{el}_{e}mev": (mat, thick, float(e))
    for el, mat, thick in (("w", "Tungsten", "100 um"), ("si", "Silicon", "1 mm"))
    for e in (3, 10, 30, 50, 100)
}
EVENTS = 100_000


def egs_inputs(histories, shard=0, *, brems="BH"):
    """PEGSless monoenergetic slabs for the EGSnrc v2026 control.

    Electron bounds include the pinned engine's rest energy in MeV.
    Photon production starts at 1 keV and tracking stops above the beam.
    """
    template = (Path(__file__).parent / "egsnrc/slab.egsinp.in").read_text()
    rest = 0.51099896430969238
    for i, (element, density, depth) in enumerate((("W", 19.3, 0.01), ("Si", 2.329, 0.1))):
        for j, energy in enumerate((300, 1000)):
            case = f"{element.lower()}_{energy}mev"
            yield (
                case,
                template.format(
                    element=element,
                    density=density,
                    depth=depth,
                    histories=histories,
                    brems=brems,
                    cutoff=rest + 0.010,
                    upper=rest + energy + 0.010,
                    photon_stop=energy + 0.010,
                    kinetic_mev=energy,
                    seed=101 + 2 * i + j + 4 * shard,
                ),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--high-energy", action="store_true")
    cohort.add_argument("--held-out", action="store_true", help="3 and 10 GeV TestEm5 only")
    parser.add_argument("--egsnrc", type=int, metavar="HISTORIES")
    parser.add_argument("--shard", type=int, choices=range(10))
    parser.add_argument("--egs-brems", choices=("BH", "NIST"), default="BH")
    args = parser.parse_args()
    if args.egs_brems != "BH" and args.egsnrc is None:
        parser.error("--egs-brems requires --egsnrc")
    if args.shard is not None and args.egsnrc is None:
        parser.error("--shard requires --egsnrc")
    high = args.high_energy
    if args.egsnrc is not None:
        if not high or args.egsnrc <= 0:
            parser.error("--egsnrc requires --high-energy and positive histories")
        for name, deck in egs_inputs(args.egsnrc, args.shard or 0, brems=args.egs_brems):
            if args.shard is not None:
                name += f"_{args.shard}"
            Path(name + ".egsinp").write_text(deck)
        raise SystemExit(0)
    cases = CASES
    if high or args.held_out:
        cases = {
            f"{el}_{e}mev": (mat, thick, float(e))
            for el, mat, thick in (("w", "Tungsten", "100 um"), ("si", "Silicon", "1 mm"))
            for e in ((3000, 10000) if args.held_out else (300, 1000))
        }
    for i, (name, (material, thickness, energy)) in enumerate(
        cases.items(), start=14 if args.held_out else len(CASES) if high else 0
    ):
        with open(f"{name}.mac", "w") as f:
            f.write(f"""# Geant4 TestEm5 v11.4.2 (8cc04f65), issue #{2065 if args.held_out else 440 if high else 439} MeV full-track reference.
# {energy:g} MeV e- pencil beam on {thickness} {material}; primary only.
/control/verbose 0
/run/verbose 0
/run/numberOfThreads 1
/random/setSeeds 43900 {i + 1}
/testem/det/setAbsMat {material}
/testem/det/setAbsThick {thickness}
/testem/det/setAbsYZ 1 cm
/testem/phys/addPhysics empenelope
/process/eLoss/fluct false
/process/em/fluo false
/process/em/lowestElectronEnergy 10 keV
/run/setCut 1 nm
/run/setCutForAGivenParticle e- 1 km
/run/initialize
/run/dumpCouples
/testem/gun/setDefault
/gun/particle e-
/gun/energy {energy:g} MeV
/testem/stack/killSecondaries 2
/analysis/setFileName {name}.csv
/analysis/h1/set 63 1000 0 {energy:g} MeV
/analysis/h1/setAscii 63
/run/printProgress 0
/run/beamOn {EVENTS}
""")
