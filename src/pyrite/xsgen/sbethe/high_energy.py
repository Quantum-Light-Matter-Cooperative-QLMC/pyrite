"""Validation-only electron collision stopping through 10 GeV.

Keep the released 1 GeV table keys and vendored SBETHE source intact.
"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .._run import run_program
from ..sources import resolve_source
from ..toolchain import build
from .deck import SbetheDeck
from .parse import SbetheStopping, parse_stopping


def high_energy_stopping(deck: SbetheDeck, *, source_path=None) -> SbetheStopping:
    """Run SBETHE's unchanged corrected Bethe law on an extended electron grid.

    Salvat (2024), doi:10.17632/7zw25f428t.2, BETHE and DENSIT. Only
    the electron EUP changes in a temporary build. Read stp.dat (positive
    collision stopping in eV/angstrom and MeV cm²/g) directly. At and below
    1 GeV the original grid and stopping values must be recovered.

    Validation: sbethe-corrected-stopping
    """
    if deck.projectile != "electron":
        raise ValueError("extended SBETHE grid requires an electron deck")
    source = resolve_source("sbethe", source_path)
    code = (source.root / "sbethe.f").read_bytes()
    start = code.index(b"CPART='electron  '")
    end = code.index(b"ELSE IF(IPROJ.EQ.2)", start)
    electron = code[start:end]
    if electron.count(b"EUP=1.0D9") != 1:
        raise ValueError("unrecognized SBETHE electron grid")
    extended = electron.replace(b"EUP=1.0D9", b"EUP=1.0D10")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "sbethe.f").write_bytes(code[:start] + extended + code[end:])
        binary = build(replace(source, root=root), "sbethe")
    run = run_program(
        binary, data_dirs=source.data_dirs, stdin_text=deck.render(), outputs=("stp.dat",)
    )
    stopping = parse_stopping(run.outputs["stp.dat"])
    if stopping.energy_ev[-1] != 1e10:
        raise ValueError("extended SBETHE stopping grid did not reach 10 GeV")
    return stopping
