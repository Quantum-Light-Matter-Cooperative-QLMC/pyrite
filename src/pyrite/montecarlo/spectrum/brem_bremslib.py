"""BremsLib bremsstrahlung: energy-differential and direction-resolved cross sections.

BremsLib v2.0 (Poškus, At. Data Nucl. Data Tables 166, 101734 (2025)) tabulates
the scaled single differential cross section (SDCS) ``chi = (k/Z**2) dsigma/dk``
and, at every ``(T1, k/T1)`` grid node, the scaled double differential cross
section ``(k/Z**2) d2sigma/(dk dOmega)`` over the photon emission angle
``theta`` measured from the incident electron direction. This module turns one
element's stored table into both cross sections at arbitrary ``(T, k, theta)``.

It holds no I/O. The physics core may not import :mod:`pyrite.xsgen`, so a
driver resolves the stored table and hands its arrays to
:func:`prepare_bremslib_table`; :mod:`pyrite.xsgen.bremslib.tables` does that
for the built-in catalogue and for locally generated tables.

The interpolation is PyRITE's own, not a port of upstream ``Interpolate_DCS``
(GPL-3). At each node the DDCS is renormalized so that the solid-angle integral
of its linear-in-``theta`` interpolant equals that node's SDCS exactly: the
angular shape is taken against its own parent SDCS, as the library defines it.
At load, each ``T1`` interval is refined with geometric sub-nodes (see
:func:`pyrite._bremslib_table._refine_incident_grid`); at evaluation the
scaled DDCS is interpolated linearly in ``k/T`` and in ``ln T`` on that
refined grid. Every such
combination is convex, so the angular integral of the
interpolated DDCS is exactly the identically interpolated SDCS -- integrating
the direction-resolved result over ``4 pi`` recovers the energy spectrum by
construction, not by a separate renormalization.

Source equations, assumptions, and limiting cases are documented in
``docs/physics/radiation-physics/bremsstrahlung.md``.
"""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._backend import REAL, _to_cpu, array_namespace, xp
from ..._bremslib_table import (
    BREMSSTRAHLUNG_BREMSLIB_MODEL,
    STAGED_RATIO_COUNT,
    BremsLibBremsstrahlungTable,
    prepare_bremslib_table,
    solid_angle_integral,
    top_reduced_energy,
)
from ..._gpu_phases import phase
from ..._physics_fallback import (
    PhysicsFallbackWarning,
    preflight_segment_fallbacks,
    record_segment_fallback,
)

#: One millibarn in square centimetres.
_MB_CM2 = 1.0e-27
#: Cell unit for FP32 reducers: the table's own millibarn scale (#979).
_FP32_CELL_UNIT_CM2 = _MB_CM2
_PHOTON_DIVISOR_MIN_EV = 1.0e-30


@dataclass(frozen=True, slots=True)
class _StagedBremsLib:
    """A table's arrays on the active backend."""

    table: BremsLibBremsstrahlungTable
    log_incident_energy: Any
    inner_reduced_energy: Any
    nominal_reduced_energy: Any
    top_reduced_energy: Any
    scaled_sdcs_mb: Any
    theta_rad: Any
    scaled_ddcs_mb_sr: Any
    array_module: Any = None


def stage_bremslib_table(
    table: BremsLibBremsstrahlungTable, *, array_module: Any = None, sparse=False
) -> _StagedBremsLib:
    """Stage interpolation arrays once per call on the selected array namespace.

    The default retains the active backend/REAL precision. An explicit namespace
    (e.g. NumPy for the weighted photon source) uses binary64 independently of
    that backend; evaluation follows the staged namespace without hidden copies.
    Sparse host lookups can index the transposed DDCS view directly.
    """
    module = xp if array_module is None else array_module
    real = REAL if array_module is None else module.float64
    if module is not np:
        from ..._device_access import require_device_access

        require_device_access("stage BremsLib tables on the device")
    from ..._device_constants import case_constant

    # An open case scope (#2012) stages each table once per case, not per block.
    view = sparse and module is np
    return case_constant(
        "bremslib-table",
        (table, module),
        (array_module is None, np.dtype(real).name, view),
        lambda: _stage_bremslib_table(table, module, real, array_module, view),
    )


def _stage_ddcs(values, module, real, view):
    """Stage (incident, angle, ratio) once for both dense and sparse scoring."""
    if view:
        return np.asarray(np.swapaxes(values, 1, 2), dtype=real)
    if getattr(module, "__name__", "") == "cupy" and not module.cuda.runtime.is_hip:
        from ..runner.electron_blocks import device_headroom_bytes

        # Upload in storage order. The device transpose needs two tables
        # briefly, so leave at least half the available space for other work.
        if (device_headroom_bytes() or 0) >= 4 * values.size * np.dtype(real).itemsize:
            try:
                return module.ascontiguousarray(module.asarray(values, dtype=real).swapaxes(1, 2))
            except module.cuda.memory.OutOfMemoryError:
                pass  # A fragmented pool may fit just the final table.
    return module.ascontiguousarray(module.asarray(np.swapaxes(values, 1, 2), dtype=real))


def _stage_bremslib_table(table, module, real, array_module, view) -> _StagedBremsLib:
    def staged(values):
        return module.ascontiguousarray(module.asarray(values, dtype=real))

    return _StagedBremsLib(
        table=table,
        log_incident_energy=staged(np.log(table.incident_energy_keV)),
        # Interior breakpoints searched for the lower node; node 0 is k/T = 0.
        inner_reduced_energy=staged(table.nominal_reduced_energy[1:-1]),
        nominal_reduced_energy=staged(table.nominal_reduced_energy),
        top_reduced_energy=staged(table.top_reduced_energy),
        scaled_sdcs_mb=staged(table.scaled_sdcs_mb),
        theta_rad=staged(table.theta_rad),
        # ``(T1, theta, k/T1)`` on the device: the per-segment gather below
        # then uses adjacent advanced indices, which dpnp requires.
        scaled_ddcs_mb_sr=_stage_ddcs(table.scaled_ddcs_mb_sr, module, real, view),
        array_module=array_module,
    )


@dataclass(frozen=True, slots=True)
class _BremsLibSegmentState:
    """Per-segment incident-energy bracket and node values, O(Nsegment * 18)."""

    incident_energy_keV: Any
    available: Any
    lower_row: Any
    energy_fraction: Any
    lower_values: Any
    upper_values: Any


def _table_namespace(staged):
    return (
        (xp, REAL)
        if staged.array_module is None
        else (staged.array_module, staged.array_module.float64)
    )


def _cell_unit_cm2(staged: _StagedBremsLib) -> float:
    """Cell unit for a staged table: millibarn in FP32, else cm² (bit-identical).

    FP32 backward cells near a tens-of-MeV tip fall below the normal range in
    cm² (#979, #1019); the CDF/row-weight callers fold the unit back in.
    """
    _, real = _table_namespace(staged)
    return _FP32_CELL_UNIT_CM2 if np.dtype(real) == np.dtype(np.float32) else 1.0


def _incident_bracket(staged: _StagedBremsLib, T_keV):
    xp, REAL = _table_namespace(staged)
    T = xp.asarray(T_keV, dtype=REAL)
    log_grid = staged.log_incident_energy
    table = staged.table
    available = (T >= REAL(table.minimum_incident_energy_keV)) & (
        T <= REAL(table.maximum_incident_energy_keV)
    )
    log_T = xp.clip(xp.log(xp.maximum(T, REAL(1.0e-30))), log_grid[0], log_grid[-1])
    row = xp.clip(xp.searchsorted(log_grid, log_T, side="right") - 1, 0, log_grid.size - 2)
    fraction = (log_T - log_grid[row]) / (log_grid[row + 1] - log_grid[row])
    return T, available, row, xp.clip(fraction, REAL(0.0), REAL(1.0))


def _angular_brackets(staged, T_keV, cos_theta):
    xp, REAL = _table_namespace(staged)
    T, available, row, fraction = _incident_bracket(staged, T_keV)
    theta_grid = staged.theta_rad
    # Recover the angle before table-precision casts (FP32 forward peak).
    cosine = xp.asarray(cos_theta, dtype=xp.float64)
    theta = xp.asarray(xp.arccos(xp.clip(cosine, -1.0, 1.0)), dtype=REAL)
    cell = xp.clip(xp.searchsorted(theta_grid, theta, side="right") - 1, 0, theta_grid.size - 2)
    weight = (theta - theta_grid[cell]) / (theta_grid[cell + 1] - theta_grid[cell])
    weight = xp.clip(weight, REAL(0.0), REAL(1.0))[:, None]
    return T, available, row, fraction, cell, weight


def bremslib_segment_state(staged: _StagedBremsLib, T_keV, cos_theta=None, *, bracket_slot=None):
    """Bracket each segment in ``ln T`` and gather its 2 x 18 node values.

    With ``cos_theta`` the node values are the scaled DDCS at each segment's
    emission angle, interpolated linearly in ``theta``; without it they are
    the scaled SDCS. Only interpolation coordinates may be reused across shells.

    Validation: bremslib-angular-model
    """
    xp, _ = _table_namespace(staged)
    if cos_theta is None:
        T, available, row, fraction = _incident_bracket(staged, T_keV)
        lower = staged.scaled_sdcs_mb[row]
        upper = staged.scaled_sdcs_mb[row + 1]
    else:
        from ._brem_angular_gather import gather_angular_values
        from ._selection_setup_reuse import bracket_reuse

        def calculate():
            return _angular_brackets(staged, T_keV, cos_theta)

        T, available, row, fraction, cell, weight = bracket_reuse(
            staged, T_keV, cos_theta, bracket_slot, calculate, xp
        )
        lower, upper = gather_angular_values(xp, staged.scaled_ddcs_mb_sr, row, cell, weight)
    return _BremsLibSegmentState(
        incident_energy_keV=T,
        available=available,
        lower_row=row,
        energy_fraction=fraction,
        lower_values=lower,
        upper_values=upper,
    )


def _integrated_bremslib_segment_state(staged, T_keV, solid_angle_weights):
    """Contract the linear angular basis at each incident bracket before energy evaluation."""
    xp, _ = _table_namespace(staged)
    T, available, row, fraction = _incident_bracket(staged, T_keV)
    if solid_angle_weights.ndim == 3:
        n_rows, n_basis, n_knots = solid_angle_weights.shape
        if (n_rows, n_knots) != (T.size, staged.theta_rad.size):
            raise ValueError("one solid-angle weight is required per row, basis and angular knot")
        lower = xp.einsum("rba,rak->rbk", solid_angle_weights, staged.scaled_ddcs_mb_sr[row])
        upper = xp.einsum("rba,rak->rbk", solid_angle_weights, staged.scaled_ddcs_mb_sr[row + 1])
        return _BremsLibSegmentState(
            xp.repeat(T, n_basis),
            xp.repeat(available, n_basis),
            xp.repeat(row, n_basis),
            xp.repeat(fraction, n_basis),
            lower.reshape(n_rows * n_basis, lower.shape[-1]),
            upper.reshape(n_rows * n_basis, upper.shape[-1]),
        )
    if solid_angle_weights.shape != (T.size, staged.theta_rad.size):
        raise ValueError("one solid-angle weight is required per row and angular knot")
    lower = xp.einsum("ra,rak->rk", solid_angle_weights, staged.scaled_ddcs_mb_sr[row])
    upper = xp.einsum("ra,rak->rk", solid_angle_weights, staged.scaled_ddcs_mb_sr[row + 1])
    return _BremsLibSegmentState(T, available, row, fraction, lower, upper)


def _reduced_fraction(staged, top, reduced, lower, x0, x1):
    """Interpolation weight for one incident bracket.

    Above the top node (``k/T`` between it and 1) the top value is held: the
    library stops a 50 eV (or 1e-4 T) outgoing electron short of the tip.
    """
    xp, REAL = _table_namespace(staged)
    x1 = xp.where(lower == STAGED_RATIO_COUNT - 2, top, x1)
    return xp.clip((reduced - x0) / (x1 - x0), REAL(0.0), REAL(1.0))


def _along_reduced_energy(staged, values, top, reduced, rows, lower, x0, x1):
    fraction = _reduced_fraction(staged, top[..., None], reduced, lower, x0, x1)
    v0 = values[rows, lower]
    v1 = values[rows, lower + 1]
    return v0 + fraction * (v1 - v0)


def _evaluate(
    staged: _StagedBremsLib, state: _BremsLibSegmentState, photon_eV, unit_cm2=1.0, *, n_basis=None
):
    """Physical cross section at photon energies broadcast against the rows.

    ``photon_eV`` is ``(1, NE)`` for a shared grid or ``(Nsegment, 1)`` for
    one photon energy per row; the result has the broadcast shape, expressed
    in multiples of ``unit_cm2`` (the default ``1.0`` keeps cm² bit-for-bit).
    For integrated angular states, ``n_basis`` groups consecutive basis rows
    of each segment and returns ``(segments, basis, photons)``.
    """
    xp, REAL = _table_namespace(staged)
    T, incident, fraction = state.incident_energy_keV, state.lower_row, state.energy_fraction
    rows = xp.arange(T.size)[:, None]
    if n_basis is not None:
        # Only the contracted node values vary across the angular basis.
        T = T[::n_basis, None]
        incident = incident[::n_basis, None]
        fraction = fraction[::n_basis, None]
        photon_eV = photon_eV[:, None, :]
        rows = rows.reshape(-1, n_basis, 1)
    T_eV = T * REAL(1.0e3)
    reduced = photon_eV / xp.maximum(T_eV, REAL(1.0e-30))[..., None]
    index = xp.searchsorted(staged.inner_reduced_energy, reduced, side="right")
    nominal = staged.nominal_reduced_energy
    lookup = reduced, rows, index, nominal[index], nominal[index + 1]
    top = staged.top_reduced_energy
    lower = _along_reduced_energy(staged, state.lower_values, top[incident], *lookup)
    upper = _along_reduced_energy(staged, state.upper_values, top[incident + 1], *lookup)
    scaled = lower + fraction[..., None] * (upper - lower)
    return _physical_cells(staged, scaled, photon_eV, reduced, unit_cm2)


def _physical_cells(staged, scaled, photon_eV, reduced, unit_cm2):
    xp, REAL = _table_namespace(staged)
    Z = REAL(staged.table.atomic_number)
    physical = (photon_eV > REAL(0.0)) & (reduced <= REAL(1.0))
    divisor = xp.maximum(photon_eV, REAL(_PHOTON_DIVISOR_MIN_EV))
    return xp.where(
        physical,
        scaled * REAL(_MB_CM2 / unit_cm2) * Z * Z / divisor,
        REAL(0.0),
    )


def evaluate_bremslib(
    staged: _StagedBremsLib,
    state: _BremsLibSegmentState,
    photon_energy_eV,
    *,
    unit_cm2: float = 1.0,
):
    """Return ``d sigma/dk`` [cm²/eV] or ``d2 sigma/(dk dOmega)`` [cm²/eV/sr].

    Which one depends on whether ``state`` was built with emission angles.
    Shape ``(Nsegment, NE)``; zero outside ``0 < k <= T``. ``unit_cm2``
    expresses the result in that many cm² instead: FP32 callers pass
    one millibarn so backward-angle cells near the kinematic tip
    (about 1e-42 cm²/eV/sr at 30 MeV) stay above the FP32 normal range (#979).

    Validation: bremslib-angular-model
    """
    xp, REAL = _table_namespace(staged)
    return _evaluate(staged, state, xp.asarray(photon_energy_eV, dtype=REAL)[None, :], unit_cm2)


def evaluate_bremslib_rows(
    staged: _StagedBremsLib,
    state: _BremsLibSegmentState,
    photon_energy_eV,
    *,
    unit_cm2: float = 1.0,
):
    """:func:`evaluate_bremslib` with one photon energy per row; shape ``(Nsegment,)``.

    The diagonal of the ``(Nsegment, Nsegment)`` grid evaluation, without
    forming it: row ``i`` is evaluated at ``photon_energy_eV[i]``. ``unit_cm2``
    is as in :func:`evaluate_bremslib`.

    Validation: bremslib-angular-model
    """
    xp, REAL = _table_namespace(staged)
    photon = xp.asarray(photon_energy_eV, dtype=REAL)[:, None]
    return _evaluate(staged, state, photon, unit_cm2)[:, 0]


#: Electron rest energy in eV, as in ``transport.dielectric_radiative``.
_ELECTRON_REST_EV = 510998.95


def _energy_span(energies):
    """Read both endpoints in one transfer, independent of the element count."""
    if not energies.size:
        return None
    module = array_namespace(energies)
    bounds = energies.min(), energies.max()
    if module is not np:
        bounds = _to_cpu(module.stack(bounds))
    return [float(bounds[0]), float(bounds[1])]


def report_segment_fallback(message, requested, used, element, energies, mask, *, stacklevel=3):
    """A known-empty mask (None) still contributes the audit denominator."""
    affected = 0 if mask is None else int(_to_cpu(array_namespace(mask).count_nonzero(mask)))
    span = _energy_span(energies[mask]) if affected else None
    record_segment_fallback(
        requested,
        used,
        element,
        int(energies.size),
        affected,
        span,
        "continuum segment rows",
        message,
    )
    if affected:
        warnings.warn(message, PhysicsFallbackWarning, stacklevel=stacklevel)


def observe_continuum_rows(element, energies):
    # These are the *retained* rows. A pre-pruning range is not a valid substitute.
    preflight_segment_fallbacks(element, int(energies.size), lambda: _energy_span(energies))


def _warn_bremslib_element_missing(element: str, stacklevel: int, energies=None) -> None:
    message = (
        f"no BremsLib table supplied for {element}; its bremsstrahlung falls back to "
        "isotropic EEDL emission"
    )
    if energies is None:
        warnings.warn(message, PhysicsFallbackWarning, stacklevel=stacklevel + 1)
    else:
        report_segment_fallback(
            message,
            "bremslib",
            "eedl",
            element,
            energies,
            array_namespace(energies).ones(energies.shape, dtype=bool),
            stacklevel=stacklevel + 1,
        )


def _warn_bremslib_out_of_range(
    table: BremsLibBremsstrahlungTable,
    stacklevel: int,
    *,
    element=None,
    energies=None,
    covered=False,
) -> None:
    message = (
        f"Z={table.atomic_number} incident energy is outside the BremsLib range "
        f"[{table.minimum_incident_energy_keV:g}, {table.maximum_incident_energy_keV:g}] keV; "
        "falling back to isotropic EEDL emission for those segments"
    )
    if energies is None:
        warnings.warn(message, PhysicsFallbackWarning, stacklevel=stacklevel + 1)
    else:
        mask = None
        if not covered:
            mask = (energies < table.minimum_incident_energy_keV) | (
                energies > table.maximum_incident_energy_keV
            )
        report_segment_fallback(
            message, "bremslib", "eedl", element, energies, mask, stacklevel=stacklevel + 1
        )


def stage_bremslib_elements(
    comp, tables, seg_E_keV, *, strict=False, array_module=None, sparse=False
):
    """Stage each composition element's table and whether it covers ``seg_E_keV``.

    An element without a table, or a table not covering every segment energy,
    warns and leaves those segments to the isotropic EEDL fallback. ``strict``
    (dielectric-coupled scoring) refuses that fallback instead: the transport
    that produced the segments used the suppressed BremsLib DCS throughout.
    """
    staged, covers = {}, {}
    with phase("brems.table_prep"):
        span = _energy_span(seg_E_keV)
        for element, _ in comp:
            table = tables.get(element)
            if table is None:
                if strict:
                    raise ValueError("dielectric-coupled scoring requires all BremsLib tables")
                _warn_bremslib_element_missing(element, stacklevel=3, energies=seg_E_keV)
                continue
            covered = span is None or bool(
                span[0] >= table.minimum_incident_energy_keV
                and span[1] <= table.maximum_incident_energy_keV
            )
            if not covered and strict:
                raise ValueError("dielectric-coupled BremsLib scorer cannot fall back to EEDL")
            _warn_bremslib_out_of_range(
                table, stacklevel=3, element=element, energies=seg_E_keV, covered=covered
            )
            staged[element] = stage_bremslib_table(table, array_module=array_module, sparse=sparse)
            covers[element] = covered
    return staged, covers


def dielectric_scoring_plasma(plasma_eV, cross_section_model) -> float:
    """Validate the scorer's ``hbar*omega_p`` (eV); zero is the vacuum limit."""
    plasma = float(plasma_eV)
    if not np.isfinite(plasma) or plasma < 0.0:
        raise ValueError("dielectric_plasma_eV must be finite and nonnegative")
    if plasma and cross_section_model != "bremslib":
        raise ValueError("dielectric suppression requires BremsLib scoring")
    return plasma


def dielectric_scoring_factor(T_keV, photon_eV, plasma_eV, *, array_module=None):
    """Ter--Mikaelian ``k**2/(k**2 + (gamma*Ep)**2)`` on a (segment, photon) grid.

    ``photon_eV`` is a shared ``(NE,)`` grid or one ``(Nsegment, NE)`` row per segment.

    The factor is isotropic at fixed ``(T, k)``, so it scales the DDCS without
    changing its conditional angular shape. Backend twin of
    ``spectrum.dielectric_suppression.ter_mikaelian_factor``.

    Validation: dielectric-suppression
    """
    module = xp if array_module is None else array_module
    scale = (1.0 + T_keV[:, None] * 1e3 / _ELECTRON_REST_EV) * plasma_eV
    photon = photon_eV if photon_eV.ndim == 2 else photon_eV[None, :]
    return module.square(photon / module.hypot(photon, scale))


def resolve_auto_model(segments, comp, bremslib_tables):
    """Pick ``"bremslib"`` or ``"eedl"`` for ``cross_section_model="auto"``.

    BremsLib needs segment directions and a table for every composition
    element; supplied tables are used as given, else the installed release is
    resolved through the driver-side loader (imported here because the physics
    core otherwise takes its tables as arguments).
    """
    if segments.get("v_hat") is None:
        return "eedl", bremslib_tables
    elements = [element for element, _ in comp]
    if bremslib_tables is not None:
        if all(element in bremslib_tables for element in elements):
            return "bremslib", bremslib_tables
        warnings.warn(
            "bremsstrahlung_model 'auto': the supplied BremsLib tables do not cover "
            f"{', '.join(elements)}; using EEDL with an isotropic photon angle",
            PhysicsFallbackWarning,
            stacklevel=3,
        )
        return "eedl", None
    from ...xsgen.bremslib.tables import load_bremsstrahlung_tables, resolve_bremsstrahlung_model

    if resolve_bremsstrahlung_model("auto", elements) != "bremslib":
        return "eedl", None
    return "bremslib", load_bremsstrahlung_tables(elements)


__all__ = [
    "resolve_auto_model",
    "dielectric_scoring_factor",
    "dielectric_scoring_plasma",
    "stage_bremslib_elements",
    "BREMSSTRAHLUNG_BREMSLIB_MODEL",
    "BremsLibBremsstrahlungTable",
    "bremslib_segment_state",
    "evaluate_bremslib",
    "evaluate_bremslib_rows",
    "prepare_bremslib_table",
    "solid_angle_integral",
    "stage_bremslib_table",
    "top_reduced_energy",
]
