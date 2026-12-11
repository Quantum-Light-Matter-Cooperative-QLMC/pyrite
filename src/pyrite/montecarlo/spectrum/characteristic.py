"""Electron-impact characteristic x rays from EEDL, EADL, and xraydb data.

Shell ionization is EEDL by default; ``ionization_model="bote-salvat"`` is the
opt-in Bote--Salvat reference backend for the K, L and M shells.

Validation: eedl-shell-ionization-comparison

Validation: bote-salvat-ionization-backend
"""

import hashlib
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..._backend import REAL, _to_cpu, xp
from ..._util.arrays import readonly_array
from ..._util.hashing import file_stamp
from ...materials.atomic import Z_TABLE
from ...materials.attenuation import (
    _finite_mu_or_raise,
    _mu_total_inv_ang,
    _normalize_composition,
)
from ..bote_salvat_ionization import (
    BOTE_SALVAT_SHA256,
    bote_salvat_energy_grid,
    load_bote_salvat_parameters,
)
from ..eadl_relaxation import EADL_FILENAME as CHARACTERISTIC_EADL_FILENAME
from ..eadl_relaxation import EADL_SHA256 as CHARACTERISTIC_EADL_SHA256
from ..eadl_relaxation import (
    EADLRelaxation,
    _branching_scales,
    load_eadl_relaxation,
    vacancy_cascade,
)
from ..eedl_ionization import EEDL_FILENAME as CHARACTERISTIC_EEDL_FILENAME
from ..eedl_ionization import EEDL_SHA256 as CHARACTERISTIC_EEDL_SHA256
from ..eedl_ionization import (
    EEDL_SUBSHELL_LABELS,
    _load_eedl_subshell_tables,
    _require_finite,
    eedl_path,
)
from ..eedl_ionization import EEDLSubshellTable as EEDLSubshellTable
from ..eedl_ionization import load_eedl_shell_ionization as load_eedl_shell_ionization
from . import _characteristic_chunk_kernel, _characteristic_fused
from ._characteristic_levels import _expand_levels
from ._characteristic_profiles import (
    _energy_bin_edges_and_widths as _energy_bin_edges_and_widths,
)
from ._characteristic_profiles import _lorentzian_bin_weights as _lorentzian_bin_weights
from ._escape_pruning import score_characteristic_groups
from ._ordered_bincount import ordered_bincount
from .cxr import (
    _clip_segments_to_cutoff,
    _observation_direction,
    _validate_groove_escape_direction,
)
from .segment_escape import mean_transmission, segment_escape_paths

FluorescenceYieldSource = Literal["eadl", "elam"]
_FLUORESCENCE_YIELD_SOURCES = ("eadl", "elam")
IonizationModel = Literal["eedl", "bote-salvat"]
_IONIZATION_MODELS = ("eedl", "bote-salvat")

CHARACTERISTIC_ENDF_PARSERPY_VERSION = package_version("endf-parserpy")
CHARACTERISTIC_XRAYDB_VERSION = package_version("xraydb")


def characteristic_model_marker(
    fluorescence_yields: FluorescenceYieldSource = "eadl",
    ionization_model: IonizationModel = "eedl",
) -> str:
    """Identity marker of the characteristic model for one yield and ionization choice.

    The EEDL and EADL checksums, the parser and xraydb versions, the
    fluorescence-yield source, and the ionization model all change the scored
    spectrum, so each is part of the checkpoint identity. The default EEDL
    marker is unchanged by the opt-in Bote--Salvat backend, which appends its
    parameter checksum.

    Validation: bote-salvat-ionization-backend
    """
    if fluorescence_yields not in _FLUORESCENCE_YIELD_SOURCES:
        raise ValueError(f"fluorescence_yields must be one of {_FLUORESCENCE_YIELD_SOURCES}")
    if ionization_model not in _IONIZATION_MODELS:
        raise ValueError(f"ionization_model must be one of {_IONIZATION_MODELS}")
    ionization = (
        "" if ionization_model == "eedl" else f"/bote-salvat-ionization-{BOTE_SALVAT_SHA256[:12]}"
    )
    return (
        f"eedl-2025-{CHARACTERISTIC_EEDL_SHA256[:12]}/"
        f"eadl-2025-{CHARACTERISTIC_EADL_SHA256[:12]}/"
        f"endf-parserpy-{CHARACTERISTIC_ENDF_PARSERPY_VERSION}/"
        f"xraydb-{CHARACTERISTIC_XRAYDB_VERSION}-eadl-cascade-{fluorescence_yields}-yields-"
        "lorentzian-segment-escape-v7/fp64-line-sum-v1/gpu-primary-band-sum-v1"
        f"{ionization}"
    )


CHARACTERISTIC_MODEL = characteristic_model_marker()
_MIN_RELAXATION_CUTOFF_EV = 50.0
CHARACTERISTIC_TRANSPORT_FLOOR_KEV = 1.0
_SHELL_LABELS = EEDL_SUBSHELL_LABELS
_SHELL_ORDER = {label: code for code, label in _SHELL_LABELS.items()}


@dataclass(frozen=True, slots=True)
class CharacteristicCrossSectionTable:
    """Elemental inner-shell ionization joined to the EADL relaxation cascade.

    EEDL subshells may have different incident-energy grids, so
    ``projectile_energy_eV_by_shell`` and
    ``ionization_cross_sections_cm2_by_shell`` contain one read-only array per
    entry in ``ionization_shell_labels`` -- the subshells bound above the
    minimum relaxation cutoff, which are the only ones whose primary vacancies
    can radiate. ``relaxation`` holds the EADL cascade over all occupied
    subshells, in cascade order ``relaxation_shell_labels``, and
    ``ionization_relaxation_index`` maps each ionization row into it.

    ``radiative_yield_per_decay`` has shape ``(n_relaxation_shell, n_line)``:
    the probability that one decay of a vacancy in that subshell emits the
    line. ``vacancy_transfer`` (``(n_ionization_shell, n_relaxation_shell)``)
    is the expected number of vacancies ever held by each subshell per primary
    vacancy, and ``line_yield_per_vacancy`` (``(n_ionization_shell, n_line)``)
    their product: photons per *primary* vacancy. Both are evaluated at
    ``recommended_cutoff_eV``; :func:`_cascade_line_yields` re-evaluates them
    for another cutoff.

    ``line_source[l]`` is ``"xraydb"`` when the line's energy is xraydb's
    (Elam) value for that ``(initial, final)`` level pair, or ``"eadl"`` when
    xraydb has no such line and the EADL transition energy is used.
    ``shell_fluorescence_yield`` is the radiative branching ratio used for each
    ionization subshell, EADL or Elam per ``fluorescence_yields``.

    ``ionization_shell_model[i]`` names the cross-section source of row ``i``:
    ``"eedl"``, or ``"bote-salvat"`` for the K/L/M shells that
    ``ionization_model="bote-salvat"`` replaces. ``shell_binding_energy_eV``
    stays EEDL's; a Bote--Salvat row starts at its own fit edge.
    """

    element: str
    atomic_number: int
    recommended_cutoff_eV: float
    fluorescence_yields: FluorescenceYieldSource
    projectile_energy_eV_by_shell: tuple[np.ndarray, ...]
    ionization_shell_labels: tuple[str, ...]
    shell_binding_energy_eV: np.ndarray
    shell_fluorescence_yield: np.ndarray
    ionization_cross_sections_cm2_by_shell: tuple[np.ndarray, ...]
    relaxation: EADLRelaxation
    relaxation_shell_labels: tuple[str, ...]
    ionization_relaxation_index: np.ndarray
    relaxation_fluorescence_yields: Mapping[int, float] | None
    radiative_yield_per_decay: np.ndarray
    line_labels: tuple[str, ...]
    line_initial_shell: tuple[str, ...]
    line_final_shell: tuple[str, ...]
    line_source: tuple[str, ...]
    line_energy_eV: np.ndarray
    cxr_fwhm_eV: np.ndarray
    vacancy_transfer: np.ndarray
    line_yield_per_vacancy: np.ndarray
    ionization_model: IonizationModel = "eedl"
    ionization_shell_model: tuple[str, ...] = ()


def _level_width_eV(core_widths: Mapping[str, object], level: str) -> float | None:
    """Resolve one xraydb level width, averaging unresolved level groups."""
    widths = []
    for label in _expand_levels(level):
        value = core_widths.get(label)
        try:
            width = float(str(value))
        except (TypeError, ValueError):
            continue
        if np.isfinite(width) and width >= 0.0:
            widths.append(width)
    return float(np.mean(widths)) if widths else None


def _transition_fwhm_eV(
    core_widths: Mapping[str, object],
    *,
    element: str,
    line_label: str,
    initial_level: str,
    final_level: str,
) -> float:
    """Natural Lorentzian FWHM from the pertinent xraydb hole widths.

    Lorentzian initial- and final-hole widths add. Some xraydb transition
    labels combine unresolved final levels (for example ``M4,5``); their
    available level widths are averaged. A missing final-level width contributes
    zero, while a missing initial width is an error because it would leave the
    transition profile without a physical lifetime scale.

    Validation: characteristic-radiation
    """
    initial_width = _level_width_eV(core_widths, initial_level)
    if initial_width is None or initial_width <= 0.0:
        raise ValueError(
            f"xraydb {element} {line_label} has no positive {initial_level} core-hole width"
        )
    final_width = _level_width_eV(core_widths, final_level)
    fwhm = initial_width + (0.0 if final_width is None else final_width)
    if not np.isfinite(fwhm) or fwhm <= 0.0:
        raise ValueError(f"xraydb {element} {line_label} has an invalid natural linewidth")
    return fwhm


def _xraydb_line_index(element: str) -> dict[tuple[str, str], tuple[str, Any]]:
    """Map each resolved ``(initial, final)`` subshell pair to its xraydb line.

    Grouped xraydb levels (``M4,5``) claim every component pair. A pair
    claimed by two xraydb lines would make the energy join ambiguous and is
    rejected.
    """
    import xraydb

    index: dict[tuple[str, str], tuple[str, Any]] = {}
    for label, line in xraydb.xray_lines(element).items():
        for initial in _expand_levels(str(line.initial_level)):
            for final in _expand_levels(str(line.final_level)):
                if (initial, final) in index:
                    raise ValueError(
                        f"xraydb {element} lines {index[initial, final][0]} and {label} "
                        f"both claim the {initial}-{final} transition"
                    )
                index[initial, final] = (str(label), line)
    return index


def _elam_fluorescence_yields(element: str, relaxation: EADLRelaxation) -> dict[int, float]:
    """xraydb (Elam/Krause) ``omega_i`` for every EADL subshell xraydb tabulates."""
    import xraydb

    yields: dict[int, float] = {}
    for designator, label in zip(
        relaxation.shell_designators, relaxation.shell_labels, strict=True
    ):
        edge = xraydb.xray_edge(element, label)
        if edge is None:
            continue
        value = _require_finite(edge.fyield, f"xraydb {element} {label} fluorescence yield")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"xraydb {element} {label} fluorescence yield must lie in [0, 1]")
        yields[designator] = value
    return yields


def _cascade_yields(
    relaxation: EADLRelaxation,
    fluorescence_yields: Mapping[int, float] | None,
    radiative_yield_per_decay: np.ndarray,
    line_energy_eV: np.ndarray,
    ionization_relaxation_index: np.ndarray,
    cutoff_eV: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Vacancy visits and photons per primary vacancy for one relaxation cutoff.

    Returns ``(vacancy_transfer, line_yield_per_vacancy)`` with
    ``vacancy_transfer = V[primary rows]`` from :func:`vacancy_cascade` and

    .. math::

        Y_{p\ell} = \sum_i V_{pi}\,R_{i\ell},

    where :math:`R_{i\ell}` is the probability that one decay of a vacancy in
    :math:`i` emits line :math:`\ell`. Subshells bound at or below
    ``cutoff_eV`` do not decay, so their rows of :math:`R` are zero, and lines
    at or below ``cutoff_eV`` are not scored.

    Validation: characteristic-radiation
    """
    _daughters, visits = vacancy_cascade(
        relaxation, cutoff_eV, fluorescence_yields=fluorescence_yields
    )
    emission = np.array(radiative_yield_per_decay, dtype=float, copy=True)
    emission[relaxation.binding_energy_eV <= cutoff_eV, :] = 0.0
    emission[:, line_energy_eV <= cutoff_eV] = 0.0
    transfer = visits[ionization_relaxation_index]
    return transfer, transfer @ emission


def _cascade_line_yields(
    table: CharacteristicCrossSectionTable,
    cutoff_eV: float,
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_cascade_yields` for a loaded table at another cutoff."""
    return _cascade_yields(
        table.relaxation,
        table.relaxation_fluorescence_yields,
        table.radiative_yield_per_decay,
        table.line_energy_eV,
        table.ionization_relaxation_index,
        cutoff_eV,
    )


def _readonly_int(values: object) -> np.ndarray:
    out = np.asarray(values, dtype=int)
    out.setflags(write=False)
    return out


def _parse_characteristic_file(
    path: Path,
    eadl_path: Path | None,
    element: str,
    fluorescence_yields: FluorescenceYieldSource,
) -> CharacteristicCrossSectionTable:
    """Join EEDL ionization, the EADL cascade, and xraydb energies and widths.

    Every EADL radiative transition above the minimum relaxation cutoff becomes
    a line. Its energy and natural width are xraydb's when xraydb tabulates the
    same ``(initial, final)`` subshell pair; otherwise the energy is EADL's
    ``ETR`` and the width is still the sum of xraydb's initial- and final-level
    widths. xraydb lines with no EADL radiative counterpart (for example the
    dipole-forbidden K-L1) carry no EADL probability and are omitted.

    Validation: characteristic-radiation
    """
    import xraydb

    if fluorescence_yields not in _FLUORESCENCE_YIELD_SOURCES:
        raise ValueError(f"fluorescence_yields must be one of {_FLUORESCENCE_YIELD_SOURCES}")
    try:
        atomic_number = Z_TABLE[element]
    except KeyError as exc:
        raise ValueError(f"unknown element {element!r}") from exc
    resolved_path = path.resolve()
    parsed_shells = _load_eedl_subshell_tables(
        resolved_path,
        file_stamp(resolved_path.stat()),
        atomic_number,
        element,
    )
    relaxation = load_eadl_relaxation(element, data_dir=eadl_path)
    relaxation_row = {
        designator: row for row, designator in enumerate(relaxation.shell_designators)
    }
    scaled_yields = (
        _elam_fluorescence_yields(element, relaxation) if fluorescence_yields == "elam" else None
    )

    ionization_shell_labels: list[str] = []
    ionization_rows: list[int] = []
    binding_energies: list[float] = []
    projectile_grids: list[np.ndarray] = []
    cross_section_tables: list[np.ndarray] = []
    for subshell in parsed_shells:
        binding = subshell.binding_energy_eV
        if binding <= _MIN_RELAXATION_CUTOFF_EV:
            continue
        shell = _SHELL_LABELS.get(subshell.shell_designator)
        if shell is None or subshell.shell_designator not in relaxation_row:
            raise ValueError(
                f"{path}: EEDL subshell designator {subshell.shell_designator} for "
                f"{element} above the {_MIN_RELAXATION_CUTOFF_EV:g} eV model cutoff has "
                "no EADL relaxation data"
            )
        ionization_shell_labels.append(shell)
        ionization_rows.append(relaxation_row[subshell.shell_designator])
        binding_energies.append(binding)
        projectile_grids.append(subshell.projectile_energy_eV)
        cross_section_tables.append(subshell.cross_section_cm2)
    # H and He have no subshell above the cutoff: an empty table, not an
    # error, so hydrogenous compositions still score their other elements.

    core_widths = xraydb.core_width(element)
    xraydb_lines = _xraydb_line_index(element)
    columns: dict[str, int] = {}
    line_records: list[tuple[str, str, str, str, float, float]] = []
    emission_entries: list[tuple[int, int, float]] = []
    for row, shell in enumerate(relaxation.subshells):
        if shell.binding_energy_eV <= _MIN_RELAXATION_CUTOFF_EV:
            continue
        initial = relaxation.shell_labels[row]
        radiative_scale, _auger_scale = _branching_scales(
            shell, None if scaled_yields is None else scaled_yields.get(shell.shell_designator)
        )
        for final_designator, eadl_energy, probability in zip(
            shell.radiative_final,
            shell.radiative_energy_eV,
            shell.radiative_probability,
            strict=True,
        ):
            final = _SHELL_LABELS[int(final_designator)]
            match = xraydb_lines.get((initial, final))
            if match is None:
                label, energy, source = f"{initial}-{final}", float(eadl_energy), "eadl"
                initial_level, final_level = initial, final
            else:
                label, line = match
                energy = _require_finite(
                    line.energy, f"xraydb {element} {label} line energy", positive=True
                )
                source = "xraydb"
                initial_level, final_level = str(line.initial_level), str(line.final_level)
            if energy <= _MIN_RELAXATION_CUTOFF_EV:
                continue
            if label not in columns:
                columns[label] = len(line_records)
                line_records.append(
                    (
                        label,
                        initial_level,
                        final_level,
                        source,
                        energy,
                        _transition_fwhm_eV(
                            core_widths,
                            element=element,
                            line_label=label,
                            initial_level=initial_level,
                            final_level=final_level,
                        ),
                    )
                )
            emission_entries.append((row, columns[label], radiative_scale * probability))

    emission = np.zeros((len(relaxation.subshells), len(line_records)), dtype=float)
    for row, column, probability in emission_entries:
        emission[row, column] += probability
    fluorescence = []
    for row in ionization_rows:
        shell = relaxation.subshells[row]
        radiative_scale, _auger_scale = _branching_scales(
            shell, None if scaled_yields is None else scaled_yields.get(shell.shell_designator)
        )
        fluorescence.append(radiative_scale * shell.fluorescence_yield)
    line_energy = readonly_array([record[4] for record in line_records], dtype=float)
    relaxation_index = _readonly_int(ionization_rows)
    transfer, line_yields = _cascade_yields(
        relaxation,
        scaled_yields,
        emission,
        line_energy,
        relaxation_index,
        _MIN_RELAXATION_CUTOFF_EV,
    )

    return CharacteristicCrossSectionTable(
        element=element,
        atomic_number=atomic_number,
        recommended_cutoff_eV=_MIN_RELAXATION_CUTOFF_EV,
        fluorescence_yields=fluorescence_yields,
        projectile_energy_eV_by_shell=tuple(
            readonly_array(grid, dtype=float) for grid in projectile_grids
        ),
        ionization_shell_labels=tuple(ionization_shell_labels),
        shell_binding_energy_eV=readonly_array(binding_energies, dtype=float),
        shell_fluorescence_yield=readonly_array(fluorescence, dtype=float),
        ionization_cross_sections_cm2_by_shell=tuple(
            readonly_array(values, dtype=float) for values in cross_section_tables
        ),
        relaxation=relaxation,
        relaxation_shell_labels=relaxation.shell_labels,
        ionization_relaxation_index=relaxation_index,
        relaxation_fluorescence_yields=scaled_yields,
        radiative_yield_per_decay=readonly_array(emission, dtype=float),
        line_labels=tuple(record[0] for record in line_records),
        line_initial_shell=tuple(record[1] for record in line_records),
        line_final_shell=tuple(record[2] for record in line_records),
        line_source=tuple(record[3] for record in line_records),
        line_energy_eV=line_energy,
        cxr_fwhm_eV=readonly_array([record[5] for record in line_records], dtype=float),
        vacancy_transfer=readonly_array(transfer, dtype=float),
        line_yield_per_vacancy=readonly_array(line_yields, dtype=float),
        ionization_shell_model=("eedl",) * len(ionization_shell_labels),
    )


def _with_bote_salvat_ionization(
    table: CharacteristicCrossSectionTable,
) -> CharacteristicCrossSectionTable:
    """Replace the K/L/M rows of ``table`` by tabulated Bote--Salvat cross sections.

    Each replaced row is tabulated on :func:`bote_salvat_energy_grid` from the
    fit's own edge to the EEDL row's last projectile energy, so the lin-lin
    interpolation in scoring tracks the analytical fit and the energy coverage
    of the EEDL row is kept. Shells the fit does not cover (N and above) keep
    EEDL. The relaxation cascade, line energies and binding-energy cutoffs are
    unchanged: only the primary-vacancy rate changes.

    Validation: bote-salvat-ionization-backend
    """
    parameters = load_bote_salvat_parameters()
    if table.atomic_number not in parameters:
        raise ValueError(f"Bote-Salvat parameters do not cover {table.element}")
    element = parameters[table.atomic_number]
    grids = list(table.projectile_energy_eV_by_shell)
    values = list(table.ionization_cross_sections_cm2_by_shell)
    models = list(table.ionization_shell_model)
    for row, shell in enumerate(table.ionization_shell_labels):
        if shell not in element.shells:
            continue
        edge = float(element.edge_eV[element.shells.index(shell)])
        grid = bote_salvat_energy_grid(edge, float(grids[row][-1]))
        grids[row] = readonly_array(grid, dtype=float)
        values[row] = readonly_array(element.cross_sections_cm2(shell, grid), dtype=float)
        models[row] = "bote-salvat"
    return replace(
        table,
        projectile_energy_eV_by_shell=tuple(grids),
        ionization_cross_sections_cm2_by_shell=tuple(values),
        ionization_model="bote-salvat",
        ionization_shell_model=tuple(models),
    )


@cache
def _load_packaged_characteristic_cross_sections(
    element: str,
    fluorescence_yields: FluorescenceYieldSource,
    ionization_model: IonizationModel = "eedl",
) -> CharacteristicCrossSectionTable:
    if ionization_model == "bote-salvat":
        return _with_bote_salvat_ionization(
            _load_packaged_characteristic_cross_sections(element, fluorescence_yields, "eedl")
        )
    return _parse_characteristic_file(
        eedl_path(),
        None,
        element,
        fluorescence_yields,
    )


def load_characteristic_cross_sections(
    element: str,
    *,
    data_dir: str | Path | None = None,
    fluorescence_yields: FluorescenceYieldSource = "eadl",
    ionization_model: IonizationModel = "eedl",
) -> CharacteristicCrossSectionTable:
    """Load one element's EEDL ionization and EADL/xraydb relaxation table.

    Parameters
    ----------
    element
        Chemical symbol, such as ``"C"`` or ``"Si"``.
    data_dir
        Optional EEDL ENDF-6 file or directory containing ``EEDL.endf``. The
        checksum-pinned fetched tape (``pyrite tables fetch eedl``) is used by
        default. A directory that also contains ``EADL2025.ALL`` supplies the
        relaxation data too; otherwise the checksum-pinned fetched EADL
        (``pyrite tables fetch eadl``) is used.
    fluorescence_yields
        ``"eadl"`` (default) keeps EADL's radiative branching. ``"elam"``
        rescales each subshell's radiative branch to xraydb's Elam/Krause
        ``omega_i`` and its nonradiative branch to ``1 - omega_i``, keeping
        each branch's EADL shape.
    ionization_model
        ``"eedl"`` (default) uses EEDL MF=23 subshell cross sections for every
        shell. ``"bote-salvat"`` is the opt-in reference backend: K, L1--L3 and
        M1--M5 use the Bote--Salvat fit (``pyrite tables fetch bote-salvat``),
        and higher shells keep EEDL. The runner and checkpoint identity use the
        default; see :func:`characteristic_model_marker`.

    Returns
    -------
    CharacteristicCrossSectionTable
        Shell cross sections, the EADL cascade, and line energies, yields, and
        natural FWHMs.

    Notes
    -----
    Data provenance, supported ENDF sections, cascade assumptions, and
    validity limits are documented in
    ``docs/physics/radiation-physics/characteristic-radiation.md``.

    Validation: characteristic-radiation

    Validation: bote-salvat-ionization-backend
    """
    if not isinstance(element, str) or re.fullmatch(r"[A-Z][a-z]?", element) is None:
        raise ValueError("element must be a chemical symbol such as 'C' or 'Si'")
    if fluorescence_yields not in _FLUORESCENCE_YIELD_SOURCES:
        raise ValueError(f"fluorescence_yields must be one of {_FLUORESCENCE_YIELD_SOURCES}")
    if ionization_model not in _IONIZATION_MODELS:
        raise ValueError(f"ionization_model must be one of {_IONIZATION_MODELS}")
    if data_dir is None:
        return _load_packaged_characteristic_cross_sections(
            element, fluorescence_yields, ionization_model
        )
    candidate = Path(data_dir)
    path = candidate if candidate.is_file() else candidate / CHARACTERISTIC_EEDL_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"no EEDL shell-ionization database for {element}: expected {path}; "
            "add an ENDF-6 EEDL electro-atomic file with MF=23/MT=534-572"
        )
    eadl_path = (
        candidate
        if candidate.is_dir() and (candidate / CHARACTERISTIC_EADL_FILENAME).is_file()
        else None
    )
    table = _parse_characteristic_file(path, eadl_path, element, fluorescence_yields)
    return table if ionization_model == "eedl" else _with_bote_salvat_ionization(table)


#: Below this in-window captured fraction, ``mc_characteristic_spectrum`` warns
#: that a contributing line's window truncation is severe rather than staying
#: silent. Chosen well below typical coverage -- a +-25 FWHM window already
#: only captures ~98.7% of a Lorentzian's mass, so a low bar avoids flagging
#: ordinary heavy-tail truncation and reserves the warning for windows that
#: miss most of a physically relevant line.
CHARACTERISTIC_SEVERE_TRUNCATION_FRACTION = 0.5


def characteristic_line_window_mass(
    E_grid_eV: object,
    element: str,
    *,
    data_dir: str | Path | None = None,
    relaxation_cutoff_eV: float | None = None,
) -> dict[str, tuple[float, float]]:
    """Report each characteristic line's in-window captured and truncated mass.

    ``_lorentzian_bin_weights`` integrates each line's normalized Lorentzian
    exactly over ``E_grid_eV`` and does not redistribute the tail outside the
    window (Validation: characteristic-radiation). That leaves the truncated
    fraction computable but, inside ``mc_characteristic_spectrum``, implicit
    in the returned spectral density. This makes it an explicit, queryable
    per-line quantity instead: for every line above ``relaxation_cutoff_eV``,
    ``captured + truncated == 1`` up to floating-point rounding, by
    construction of the arctan CDF difference on the full real line.

    Returns
    -------
    dict[str, tuple[float, float]]
        Line label to ``(captured_mass, truncated_mass)``, both fractions of
        the line's total integrated yield.

    Validation: characteristic-radiation
    """
    table = load_characteristic_cross_sections(element, data_dir=data_dir)
    cutoff = (
        table.recommended_cutoff_eV
        if relaxation_cutoff_eV is None
        else _require_finite(relaxation_cutoff_eV, "relaxation_cutoff_eV", positive=True)
    )
    edges, _widths = _energy_bin_edges_and_widths(E_grid_eV)
    report: dict[str, tuple[float, float]] = {}
    for label, energy, fwhm in zip(
        table.line_labels, table.line_energy_eV, table.cxr_fwhm_eV, strict=True
    ):
        if energy <= cutoff:
            continue
        captured = float(_lorentzian_bin_weights(edges, energy, fwhm).sum())
        report[str(label)] = (captured, 1.0 - captured)
    return report


def _scored_population(segments, electron_limit):
    """Scored electron count and the clip's background selection (#1958).

    A limit below the transported ``Ne`` is selected inside the cutoff clip;
    equal and unlimited counts keep the unmasked clip.
    """
    Ne = segments["Ne"] if electron_limit is None else electron_limit
    if isinstance(Ne, bool) or int(Ne) <= 0:
        raise ValueError("electron_limit/segments['Ne'] must be a positive integer")
    transported = segments.get("Ne")
    if electron_limit is None or transported is None or int(Ne) >= int(transported):
        return Ne, None
    return Ne, int(Ne)


def _characteristic_transport_cutoff_keV(E_cut_keV: object) -> float:
    """Resolve the enforced lower validity boundary for characteristic scoring.

    The current electron transport model is not claimed accurate below 1 keV.
    Characteristic production therefore defaults to that floor and rejects a
    lower requested cutoff instead of presenting sub-keV path as validated.

    Validation: characteristic-radiation
    """
    if E_cut_keV is None:
        return CHARACTERISTIC_TRANSPORT_FLOOR_KEV
    cutoff = _require_finite(E_cut_keV, "E_cut_keV", positive=True)
    if cutoff < CHARACTERISTIC_TRANSPORT_FLOOR_KEV:
        raise ValueError(
            f"characteristic scoring requires E_cut_keV >= "
            f"{CHARACTERISTIC_TRANSPORT_FLOOR_KEV:g} keV; sub-keV electron transport "
            "is outside the validated model"
        )
    return cutoff


def _device_shell_tables(table: CharacteristicCrossSectionTable):
    """Per-shell ``(energy_eV, sigma_cm2)`` tables on the scoring device."""
    return tuple(
        (xp.asarray(energy, dtype=REAL), xp.asarray(values, dtype=REAL))
        for energy, values in zip(
            table.projectile_energy_eV_by_shell,
            table.ionization_cross_sections_cm2_by_shell,
            strict=True,
        )
    )


def _interpolate_shell_cross_sections(
    table: CharacteristicCrossSectionTable,
    segment_energy_keV: object,
    shell_tables=None,
    packed_shells=None,
):
    """Linearly interpolate the table's partial electroionization cross sections.

    ``shell_tables`` is the table's :func:`_device_shell_tables`, prepared once
    instead of copied to the device on every chunk; ``packed_shells`` its
    concatenated CuPy form, which evaluates every shell in one bit-identical
    launch (#1005).
    """
    query_eV = xp.asarray(segment_energy_keV, dtype=REAL) * 1.0e3
    fused = _characteristic_fused.shell_sigma(query_eV, packed_shells)
    if fused is not None:
        return fused
    columns = []
    for energy, values in shell_tables or _device_shell_tables(table):
        interpolated = xp.interp(query_eV, energy, values)
        inside = (query_eV >= energy[0]) & (query_eV <= energy[-1])
        columns.append(xp.where(inside, interpolated, REAL(0.0)))
    return xp.stack(columns, axis=1)


#: Elements of the (segments, lines) transmission matrix per batched line group.
#: Internal memory bound, not a tuning control: it caps each group's
#: ``(rows, lines)`` working set and the automatic segment chunk (#1455).
_LINE_BATCH_ELEMENTS = 1 << 22
#: Widest automatic device chunk: 26M segments score in 25 chunks, so the
#: per-chunk launch sets no longer matter, while device scratch stays a
#: fraction of the spectrum budget (#1455).
_AUTO_CHUNK_ROWS = 1 << 20
#: Upper bound on one element's ionized subshells: EEDL MF=23 MT=534-572.
_MAX_IONIZATION_SHELLS = 39
#: Live ``(rows, lines)`` arrays per line group: both escape depths, the
#: effective line cross section, the weighted product, and the unfused
#: :func:`mean_transmission` temporaries.
_LINE_GROUP_INTERMEDIATES = 8
#: Live per-row vectors outside the shell columns: query energy, path length
#: and its temporaries, and the unfused interpolation's per-shell scratch.
_ROW_INTERMEDIATES = 8


def _chunk_row_elements(n_shell: int) -> int:
    """Scoring-device elements one segment row of a chunk holds (#1455).

    Two ``(rows, n_shell)`` arrays (shell cross sections and their flux
    weighting or the unfused interpolation stack), the per-row vectors, and,
    for a chunk wider than :data:`_LINE_BATCH_ELEMENTS`, one-line groups.
    Independent of the line-energy grid: no chunk intermediate spans it.
    """
    return 2 * int(n_shell) + _ROW_INTERMEDIATES + _LINE_GROUP_INTERMEDIATES


def _chunk_fixed_elements() -> int:
    """Line-group elements a chunk of at most :data:`_LINE_BATCH_ELEMENTS` rows adds.

    A group holds ``rows * lines <= max(rows, _LINE_BATCH_ELEMENTS)`` elements
    per intermediate, so this bound is independent of the line count.
    """
    return _LINE_GROUP_INTERMEDIATES * _LINE_BATCH_ELEMENTS


def _max_ionization_shells(elements, ionization_model: IonizationModel = "eedl") -> int:
    """Most ionized subshells any of ``elements`` scores; the EEDL bound when empty."""
    counts = [
        len(
            load_characteristic_cross_sections(
                el, ionization_model=ionization_model
            ).ionization_shell_labels
        )
        for el in sorted(set(elements))
    ]
    return max(counts, default=_MAX_IONIZATION_SHELLS)


def _accumulate_line_yields(
    table,
    response,
    mu_by_line,
    seg_E,
    seg_L,
    path_start,
    path_end,
    *,
    chunk,
    number_density_ang3,
    shell_tables=None,
    packed_shells=None,
    shell_weight=None,
    history_band=None,
):
    """Segment-summed yield of every characteristic line (#872).

    Lines are scored in groups against each chunk, so one set of array kernels
    serves many lines instead of one launch set per (chunk, line). Per-element
    arithmetic is that of the former per-line loop; only the matmul and
    segment-sum reduction orders regroup (float rounding). ``response`` is
    ``(n_shell, n_line)`` and ``mu_by_line`` ``(n_layer, n_line)``, one row
    for a single slab, matching the ``(n_segment, n_layer)`` escape paths.
    ``shell_weight`` ``(n_segment, n_shell)`` scales each row's shell
    ionization by its channeling flux weight (#1148); ``None`` leaves rows
    unweighted.

    Validation: cr-zone-incoherent-flux-weight
    """
    arrays = seg_E, seg_L, path_start, path_end
    kernel_inputs = dict(
        chunk=chunk,
        number_density_ang3=number_density_ang3,
        packed_shells=packed_shells,
        response=response,
        mu_by_line=mu_by_line,
        shell_weight=shell_weight,
    )
    if history_band is None:
        fused = _characteristic_chunk_kernel.chunk_line_yields(*arrays, **kernel_inputs)
        if fused is not None:
            return fused
    elif _characteristic_chunk_kernel.accumulate_band_yields(
        table.element, *arrays, **kernel_inputs, history_band=history_band
    ):
        return xp.zeros(int(response.shape[1]), dtype=xp.float64)
    n_lines = int(response.shape[1])
    # FP64 across chunks, so the chunk split changes only FP64 order (#1313).
    line_yields = xp.zeros(n_lines, dtype=xp.float64)
    for start in range(0, int(seg_E.size), chunk):
        sl = slice(start, min(start + chunk, int(seg_E.size)))
        rows = int(sl.stop - sl.start)
        shell_sigma_cm2 = _interpolate_shell_cross_sections(
            table, seg_E[sl], shell_tables, packed_shells
        )
        if shell_weight is not None:
            shell_sigma_cm2 = shell_sigma_cm2 * shell_weight[sl]
        path_cm = number_density_ang3 * 1.0e24 * (seg_L[sl] * 1.0e-8)
        group = max(1, _LINE_BATCH_ELEMENTS // max(rows, 1))
        for first in range(0, n_lines, group):
            lines = slice(first, min(first + group, n_lines))
            mu = mu_by_line[:, lines]
            tau_start, tau_end = path_start[sl] @ mu, path_end[sl] @ mu
            effective_line_sigma_cm2 = shell_sigma_cm2 @ response[:, lines]
            weighted = _characteristic_fused.weighted_transmission(
                tau_start, tau_end, path_cm, effective_line_sigma_cm2
            )
            if weighted is None:
                transmission = mean_transmission(tau_start, tau_end, xp=xp)
                weighted = path_cm[:, None] * effective_line_sigma_cm2 * transmission
            if history_band is None:
                summed = _characteristic_fused.segment_sum(weighted)
                line_yields[lines] += xp.sum(weighted, axis=0) if summed is None else summed
            else:
                ids, mass, totals = history_band
                row_mass = xp.sum(weighted * mass[None, lines], axis=1, dtype=xp.float64)
                totals += ordered_bincount(ids[sl], row_mass, minlength=totals.size)
    return line_yields


@dataclass(frozen=True, slots=True)
class _PreparedLines:
    """Trajectory-independent scoring data of one element's emitted lines.

    Depends only on the energy grid, the element's table and relaxation
    cutoff, and the absorber compositions -- never on segments or the
    observation direction -- so one instance serves every streamed block,
    emitting layer and direction of a case (#1005). Arrays are on the scoring
    device: ``profiles`` ``(n_line, n_bin)`` bin-integrated Lorentzian
    densities, ``response`` ``(n_shell, n_line)`` photons per primary vacancy,
    ``mu_by_line`` ``(n_layer, n_line)`` total attenuation at each line energy
    (one row for a single slab), and ``shell_tables`` the per-shell
    ionization tables (:func:`_device_shell_tables`, plus their packed CuPy
    form or ``None``). ``severe_truncation`` lists ``(label,
    captured)`` for in-window lines below
    :data:`CHARACTERISTIC_SEVERE_TRUNCATION_FRACTION`.
    """

    profiles: Any
    response: Any
    mu_by_line: Any
    shell_tables: tuple
    packed_shells: Any
    severe_truncation: tuple[tuple[str, float], ...]


def _prepare_lines(table, comp, layers, edges, bin_widths, relaxation_cutoff):
    """Select, profile and attenuate one element's scored lines, or ``None``.

    Line selection and per-line arithmetic are those of the former per-call
    loop. The attenuation is one :func:`_mu_total_inv_ang` evaluation over all
    kept line energies per absorber (the EPDL lookup is elementwise), instead
    of one per line.

    Validation: characteristic-radiation
    """
    _transfer, line_yield_per_vacancy = _cascade_line_yields(table, relaxation_cutoff)
    kept, profiles, severe = [], [], []
    for cxr_index, (line_energy, line_fwhm) in enumerate(
        zip(table.line_energy_eV, table.cxr_fwhm_eV, strict=True)
    ):
        if line_energy <= relaxation_cutoff:
            continue
        if not np.any(line_yield_per_vacancy[:, cxr_index] > 0.0):
            continue
        weights_cpu = _lorentzian_bin_weights(edges, line_energy, line_fwhm)
        if not np.any(weights_cpu > 0.0):
            continue
        captured = float(weights_cpu.sum())
        peak_in_window = edges[0] <= line_energy <= edges[-1]
        if peak_in_window and captured < CHARACTERISTIC_SEVERE_TRUNCATION_FRACTION:
            # The line centre is inside the requested window but the window
            # itself is too narrow around it -- distinct from a line whose
            # centre sits entirely outside E_grid_eV and only contributes a
            # deliberately small physical tail (see
            # `characteristic_line_window_mass` for that case's breakdown).
            severe.append((str(table.line_labels[cxr_index]), captured))
        kept.append(cxr_index)
        profiles.append(weights_cpu / bin_widths)
    if not kept:
        return None
    # Cast to the scoring dtype first, as the per-line grids were, so the EPDL
    # lookup sees the same energies.
    cxr_grid = xp.asarray(table.line_energy_eV[kept], dtype=REAL)
    absorbers = [comp] if layers is None else [c for _z_top, _z_bot, c in layers]
    mu_by_line = xp.stack(
        [
            _finite_mu_or_raise(
                _mu_total_inv_ang(absorber, cxr_grid), cxr_grid, "characteristic line energy"
            )
            for absorber in absorbers
        ]
    )
    shell_tables = _device_shell_tables(table)
    return _PreparedLines(
        profiles=xp.asarray(np.stack(profiles), dtype=REAL),
        response=xp.asarray(line_yield_per_vacancy[:, kept], dtype=REAL),
        mu_by_line=mu_by_line,
        shell_tables=shell_tables,
        packed_shells=_characteristic_fused.pack_shell_tables(shell_tables),
        severe_truncation=tuple(severe),
    )


def _prepared_lines_cached(cache, key_parts, table, comp, layers, edges, widths, cutoff):
    """:func:`_prepare_lines` through an optional caller-owned, case-local cache.

    The key carries every input of the preparation: element, data source,
    yield and ionization models, relaxation cutoff, absorber compositions, the
    exact bin edges (by digest) and the active array namespace and dtype.
    """
    if cache is None:
        return _prepare_lines(table, comp, layers, edges, widths, cutoff)
    key = (
        "characteristic-lines",
        *key_parts,
        float(cutoff),
        tuple(comp),
        None if layers is None else tuple(tuple(c) for _z_top, _z_bot, c in layers),
        edges.shape,
        hashlib.blake2b(edges.tobytes(), digest_size=16).hexdigest(),
        getattr(xp, "__name__", str(xp)),
        np.dtype(REAL).name,
    )
    if key not in cache:
        cache[key] = _prepare_lines(table, comp, layers, edges, widths, cutoff)
    return cache[key]


def _shell_flux_weight(segments, table, rows):
    """Channeling flux weight of each scored row and ionized shell, or ``None`` (#1148).

    Planar channeling zone rows carry the relative inner-shell ionization
    yield of the channeled flux per ``(Z, shell)``; native rows carry 1.

    Validation: cr-zone-incoherent-flux-weight
    """
    from .channeling_flux import flux_columns

    keys = tuple(f"{int(table.atomic_number)}:{label}" for label in table.ionization_shell_labels)
    columns = flux_columns(segments, keys)
    return None if columns is None else xp.asarray(columns, dtype=REAL)[rows]


def _scoring_tables_and_cutoff(
    comp, data_dir, fluorescence_yields, ionization_model, relaxation_cutoff_eV
):
    """Resolve the shared relaxation domain of all emitting elements."""
    all_tables = {
        el: load_characteristic_cross_sections(
            el,
            data_dir=data_dir,
            fluorescence_yields=fluorescence_yields,
            ionization_model=ionization_model,
        )
        for el, _density in comp
    }
    minimum_cutoff = max(table.recommended_cutoff_eV for table in all_tables.values())
    if relaxation_cutoff_eV is None:
        relaxation_cutoff = minimum_cutoff
    else:
        relaxation_cutoff = _require_finite(
            relaxation_cutoff_eV,
            "relaxation_cutoff_eV",
            positive=True,
        )
        if relaxation_cutoff < minimum_cutoff:
            raise ValueError(
                f"relaxation_cutoff_eV={relaxation_cutoff:g} is below the data's "
                f"reliable minimum {minimum_cutoff:g} eV"
            )
    return all_tables, relaxation_cutoff


def mc_characteristic_spectrum(
    segments,
    E_grid_eV,
    element=None,
    n_atoms_per_ang3=None,
    theta_obs_rad=np.deg2rad(119.0),
    n_hat=None,
    chunk=20000,
    composition=None,
    layers=None,
    groove=None,
    electron_limit=None,
    E_cut_keV=None,
    data_dir=None,
    relaxation_cutoff_eV=None,
    fluorescence_yields: FluorescenceYieldSource = "eadl",
    ionization_model: IonizationModel = "eedl",
    _table_cache: dict | None = None,
    *,
    _electron_band_eV: tuple[float, float] | None = None,
):
    """Return the characteristic X-ray density from transport segments.

    Primary vacancies are relaxed through the EADL cascade and each emitted
    transition is represented by an exactly bin-integrated natural
    Lorentzian and the result is returned in photons per eV per sr per incident
    electron. The source equation, linewidth construction, relaxation scope,
    geometry assumptions, and limiting cases are documented in
    ``docs/physics/radiation-physics/characteristic-radiation.md``.

    Parameters
    ----------
    segments
        Transport output mapping from :func:`simulate_trajectories`.
    E_grid_eV
        Strictly increasing characteristic-spectrum bin centres in eV.
    element, n_atoms_per_ang3
        Elemental target symbol and number density, superseded by ``composition``.
    theta_obs_rad, n_hat
        Polar observation angle or explicit sample-frame direction.
    chunk
        Maximum number of transport segments reduced at once.
    composition
        Compound ``(element, number_density)`` pairs in atoms per cubic angstrom.
    layers
        Optional film-first absorber stack.
    groove
        Optional supported blazed-groove escape geometry.
    electron_limit
        Optional leading macro-electron count used for normalization.
    E_cut_keV
        Optional post-transport electron-energy cutoff in keV. Characteristic
        scoring defaults to and enforces a 1 keV transport-validity floor.
    data_dir
        Optional EEDL file or containing directory.
    relaxation_cutoff_eV
        Binding-energy bound of the relaxation cascade in eV: vacancies in
        subshells bound at or below it are neither created as primaries nor
        propagated, and photons at or below it are not scored. Defaults to and
        may not go below the data's 50 eV minimum.
    fluorescence_yields
        ``"eadl"`` (default) or ``"elam"``; see
        :func:`load_characteristic_cross_sections`. The runner and checkpoint
        identity use the default; see :func:`characteristic_model_marker`.
    ionization_model
        ``"eedl"`` (default) or the opt-in ``"bote-salvat"``; see
        :func:`load_characteristic_cross_sections`.
    _table_cache
        Private, caller-owned case-local dict. When given, each element's
        trajectory-independent line data (profiles, responses, line-energy
        attenuation) is prepared once and reused across calls with the same
        grid, tables, cutoff and absorbers (#1005); results are unchanged.

    _electron_band_eV
        Private adaptive monitor band edges. Return the integrated yield of
        each primary history in photons per sr, including zero histories.

    Returns
    -------
    numpy.ndarray
        Characteristic density on ``E_grid_eV`` or per-history band yields.

    Validation: adaptive-sample-size-stopping

    Validation: characteristic-radiation

    Validation: segment-escape-average

    Validation: bote-salvat-ionization-backend
    """
    if isinstance(chunk, bool) or int(chunk) <= 0:
        raise ValueError("chunk must be a positive integer")
    chunk = int(chunk)
    characteristic_cutoff_keV = _characteristic_transport_cutoff_keV(E_cut_keV)
    comp = _normalize_composition(element, n_atoms_per_ang3, composition)
    all_tables, relaxation_cutoff = _scoring_tables_and_cutoff(
        comp, data_dir, fluorescence_yields, ionization_model, relaxation_cutoff_eV
    )
    Ne, population_limit = _scored_population(segments, electron_limit)
    segments = _clip_segments_to_cutoff(
        segments, characteristic_cutoff_keV, comp, layers, population_limit=population_limit
    )

    measure_histories = _electron_band_eV is not None
    if _electron_band_eV is None:
        edges, bin_widths = _energy_bin_edges_and_widths(E_grid_eV)
        size = bin_widths.size
    else:
        edges = np.asarray(_electron_band_eV)
        # A single bin with unit divisor stores the exact captured line mass.
        bin_widths = np.ones(1)
        size = int(Ne)
    spec = xp.zeros(size, dtype=xp.float64)  # split-independent FP64 sum (#1313)
    n_hat = _observation_direction(theta_obs_rad, n_hat)
    if groove is not None:
        if layers is not None:
            raise ValueError("groove escape is v1 single-slab only (no layers)")
        _validate_groove_escape_direction(n_hat, groove)

    seg_elec_id = xp.asarray(segments["elec_id"])
    segment_index = xp.flatnonzero(seg_elec_id < int(Ne))
    seg_L = xp.asarray(segments["L_ang"], dtype=REAL)[segment_index]
    E_field = "E_repr_keV" if segments.get("E_repr_keV") is not None else "E_keV"
    seg_E = xp.asarray(segments[E_field], dtype=REAL)[segment_index]
    if int(seg_E.size) == 0:
        return _to_cpu(spec)

    # Escape paths from both segment ends: the yield carries the segment mean
    # of exp(-tau), not its midpoint value (issue #176).
    owner, fraction, path_start, path_end = segment_escape_paths(
        segments, segment_index, n_hat, layers=layers, groove=groove, xp=xp
    )
    seg_L = seg_L[owner] * fraction
    seg_E = seg_E[owner]
    severe_truncation: list[tuple[str, str, float]] = []
    flux_rows = segment_index[owner]

    for el, number_density_ang3 in comp:
        table = all_tables[el]
        prepared = _prepared_lines_cached(
            _table_cache,
            (
                el,
                None if data_dir is None else str(data_dir),
                fluorescence_yields,
                ionization_model,
                measure_histories,
            ),
            table,
            comp,
            layers,
            edges,
            bin_widths,
            relaxation_cutoff,
        )
        if prepared is None:
            continue
        history_options = {}
        if measure_histories:
            history_options["history_band"] = (
                seg_elec_id[flux_rows],
                prepared.profiles[:, 0],
                spec,
            )
        else:
            severe_truncation.extend(
                (el, label, captured) for label, captured in prepared.severe_truncation
            )
        line_yields = score_characteristic_groups(
            _accumulate_line_yields,
            table,
            prepared.response,
            prepared.mu_by_line,
            seg_E,
            seg_L,
            path_start,
            path_end,
            chunk=chunk,
            number_density_ang3=number_density_ang3,
            shell_tables=prepared.shell_tables,
            packed_shells=prepared.packed_shells,
            shell_weight=_shell_flux_weight(segments, table, flux_rows),
            **history_options,
        )
        if not measure_histories:
            for profile, line_yield in zip(prepared.profiles, line_yields, strict=True):
                spec += line_yield * profile

    if severe_truncation:
        detail = ", ".join(
            f"{el} {label} captures {captured:.1%}" for el, label, captured in severe_truncation
        )
        warnings.warn(
            f"E_grid_eV truncates {len(severe_truncation)} characteristic line(s) below "
            f"{CHARACTERISTIC_SEVERE_TRUNCATION_FRACTION:.0%} of their physical Lorentzian mass "
            f"(not redistributed into retained bins): {detail}. Widen the window or query "
            "characteristic_line_window_mass for the full per-line breakdown.",
            RuntimeWarning,
            stacklevel=2,
        )

    return _to_cpu(spec / (4.0 * xp.pi) / (1 if measure_histories else int(Ne)))


__all__ = [
    "CHARACTERISTIC_EADL_FILENAME",
    "CHARACTERISTIC_EADL_SHA256",
    "CHARACTERISTIC_EEDL_FILENAME",
    "CHARACTERISTIC_EEDL_SHA256",
    "CHARACTERISTIC_ENDF_PARSERPY_VERSION",
    "CHARACTERISTIC_MODEL",
    "CHARACTERISTIC_SEVERE_TRUNCATION_FRACTION",
    "CHARACTERISTIC_TRANSPORT_FLOOR_KEV",
    "CHARACTERISTIC_XRAYDB_VERSION",
    "CharacteristicCrossSectionTable",
    "FluorescenceYieldSource",
    "IonizationModel",
    "characteristic_model_marker",
    "characteristic_line_window_mass",
    "load_characteristic_cross_sections",
    "mc_characteristic_spectrum",
]


def __getattr__(name: str):
    """Preserve access to the database module without importing it at startup."""
    if name == "xraydb":
        import xraydb

        return xraydb
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Historical public/pickle owner; also valid for direct-first imports.
mc_characteristic_spectrum.__module__ = "pyrite.montecarlo.spectrum"
