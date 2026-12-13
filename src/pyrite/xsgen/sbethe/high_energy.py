"""Validation-only electron collision stopping through 10 GeV.

Keep the released 1 GeV table keys and vendored SBETHE source intact.
"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .._run import run_program
from ..sources import resolve_source
from ..store import resolve, store
from ..toolchain import build, find_toolchain
from .deck import SbetheDeck
from .generate import GenerationResult, material_request
from .parse import SbetheStopping, parse_integrated, parse_oscillator, parse_stopping, table_arrays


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
    binary = _extended_binary(source)
    run = run_program(
        binary, data_dirs=source.data_dirs, stdin_text=deck.render(), outputs=("stp.dat",)
    )
    return _extended_stopping(run.outputs["stp.dat"])


def _extended_binary(source):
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
        return build(replace(source, root=root), "sbethe")


def _extended_stopping(raw):
    stopping = parse_stopping(raw)
    if stopping.energy_ev[-1] != 1e10:
        raise ValueError("extended SBETHE stopping grid did not reach 10 GeV")
    return stopping


def generate_extended_material(deck: SbetheDeck, *, source_path=None) -> GenerationResult:
    """Stage all three native outputs for an electron cascade candidate."""
    if deck.projectile != "electron":
        raise ValueError("extended SBETHE grid requires an electron deck")
    request = material_request(
        deck.name,
        deck.composition,
        density_g_cm3=deck.density_g_cm3,
        mean_excitation_eV=deck.mean_excitation_eV,
        band_gap_eV=deck.band_gap_eV,
        source_path=source_path,
    )
    request = replace(request, model={**request.model, "electron_EUP_eV": 1e10})
    existing = resolve(request.key)
    if existing is not None:
        return GenerationResult(existing, generated=False)
    source = resolve_source("sbethe", source_path)
    run = run_program(
        _extended_binary(source),
        data_dirs=source.data_dirs,
        stdin_text=deck.render(),
        outputs=("stp.dat", "asymptotic.dat", "OOS.dat"),
    )
    arrays = table_arrays(
        _extended_stopping(run.outputs["stp.dat"]),
        parse_integrated(run.outputs["asymptotic.dat"]),
        parse_oscillator(run.outputs["OOS.dat"]),
    )
    table = store(
        request,
        arrays,
        compiler=find_toolchain().version,
        source_origin=source.origin,
        upstream=source.spec.upstream,
        modifications="SBETHE electron EUP extended from 1 to 10 GeV.",
    )
    return GenerationResult(table, generated=True)
