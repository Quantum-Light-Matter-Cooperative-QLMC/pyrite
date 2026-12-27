"""Host-side radiative energy partitions and BremsLib photon sampling.

Validation: bremslib-radiative-partition
"""

import mmap
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..._backend import BACKEND
from ..._physics_fallback import PhysicsFallbackWarning
from ..._seltzer_berger_table import SeltzerBergerTable
from ...materials._transport_data import TRANSPORT_ELEMENTS
from ..spectrum.brem_bremslib import (
    _PHOTON_DIVISOR_MIN_EV,
    STAGED_RATIO_COUNT,
    BremsLibBremsstrahlungTable,
    _cell_unit_cm2,
    _StagedBremsLib,
    _table_namespace,
    bremslib_segment_state,
    evaluate_bremslib,
    stage_bremslib_table,
)
from ._host_array_claims import (
    claimed_host_array,
    claimed_zeros,
    host_array_claims,
    require_supported_host_allocation,
)
from .dielectric_radiative import dielectric_cell_moments, dielectric_scale_eV
from .high_energy_angles import angular_transfer
from .lpm import refine_lpm_spectrum

# CPU processes sample angles on the host (bitwise backend-independent, #1647);
# CuPy processes sample polar angles on the device in binary64 (#2082).
HARD_RADIATIVE_COMPLETION_MODEL = "fp64-device-polar-v2"

_MB_CM2 = 1.0e-27
_ELECTRON_REST_EV = 510998.95
# Per-row photon vectors at least this large are mapped lazily (#825).
_LAZY_ZERO_BYTES = 64 << 20


def hard_radiative_completion_markers(radiative_model: str | None) -> dict[str, str]:
    """Record the completion generation only for coupled radiative transport."""
    if radiative_model != "bremslib-soft-hard":
        return {}
    return {"hard_radiative_completion_model": HARD_RADIATIVE_COMPLETION_MODEL}


def _cell_moments(
    left: float, right: float, chi_left: float, chi_right: float
) -> tuple[float, float]:
    """Integrate ``chi(k)/k`` and ``chi(k)`` for a linear chi cell."""
    if right <= left:
        return 0.0, 0.0
    slope = (chi_right - chi_left) / (right - left)
    intercept = chi_left - slope * left
    rate = intercept * np.log(right / left) + slope * (right - left)
    first = 0.5 * (chi_left + chi_right) * (right - left)
    return float(rate), float(first)


@dataclass(frozen=True, slots=True)
class _SeltzerBergerAtom:
    """Seltzer–Berger energy source with a separate BremsLib angular anchor."""

    anchor: BremsLibBremsstrahlungTable

    @property
    def atomic_number(self) -> int:
        return self.anchor.atomic_number


@dataclass(frozen=True, slots=True)
class RadiativePartition:
    """One fixed-energy, fixed-cutoff energy partition for one atom.

    Cross sections are per atom. ``soft_stopping_cs_eV_cm2`` is a first
    moment, while ``hard_rate_cs_cm2`` is a zeroth moment. The caller multiplies
    by atomic number density for loss per length or collision frequency.
    """

    table: BremsLibBremsstrahlungTable | _SeltzerBergerAtom
    incident_energy_eV: float
    cutoff_eV: float
    photon_grid_eV: np.ndarray
    scaled_sdcs_mb: np.ndarray
    hard_cell_cs_cm2: np.ndarray
    soft_stopping_cs_eV_cm2: float
    hard_rate_cs_cm2: float
    hard_stopping_cs_eV_cm2: float
    total_stopping_cs_eV_cm2: float
    plasma_energy_eV: float = 0.0

    def sample_photon_energy(self, uniform: float) -> float:
        """Sample a hard photon from the CDF of the piecewise-linear scaled spectrum.

        Validation: bremslib-radiative-partition, seltzer-berger-partition
        """
        if self.hard_rate_cs_cm2 <= 0.0:
            raise ValueError("partition has no hard photons")
        if not 0.0 <= uniform < 1.0:
            raise ValueError("uniform must be in [0, 1)")
        masses = self.hard_cell_cs_cm2
        target = uniform * self.hard_rate_cs_cm2
        cumulative = np.cumsum(masses)
        cell = min(int(np.searchsorted(cumulative, target, side="right")), masses.size - 1)
        target -= float(cumulative[cell - 1]) if cell else 0.0
        left, right = self.photon_grid_eV[cell : cell + 2]
        chi_left, chi_right = self.scaled_sdcs_mb[cell : cell + 2]
        scale = _MB_CM2 * self.table.atomic_number**2
        suppression_scale = dielectric_scale_eV(self.incident_energy_eV, self.plasma_energy_eV)
        low, high = float(left), float(right)
        for _ in range(52):
            mid = 0.5 * (low + high)
            chi_mid = chi_left + (chi_right - chi_left) * (mid - left) / (right - left)
            if suppression_scale == 0.0:
                partial, _ = _cell_moments(float(left), mid, float(chi_left), float(chi_mid))
            else:
                partial, _ = dielectric_cell_moments(
                    float(left), mid, float(chi_left), float(chi_mid), suppression_scale
                )
            if scale * partial < target:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)


@dataclass(frozen=True, slots=True)
class HardRadiativePhoton:
    energy_eV: float
    direction: np.ndarray
    electron_energy_eV: float
    electron_direction: np.ndarray
    target_momentum_eV_c: np.ndarray


def build_radiative_partition(
    table: BremsLibBremsstrahlungTable,
    incident_energy_eV: float,
    cutoff_eV: float,
    *,
    plasma_energy_eV: float = 0.0,
    seltzer_berger: SeltzerBergerTable | None = None,
    radiation_length_ang: float | None = None,
) -> RadiativePartition:
    """Split the electron SDCS at positive ``kc`` with optional dielectric suppression.

    Supply ``seltzer_berger`` to use its total electron-atom spectrum above
    100 MeV for the same Z. Supply the layer's radiation length in
    angstroms for bulk LPM suppression on that branch. Seltzer–Berger
    supplies only energies. Angular transfer is a separate opt-in.

    The parent scaled SDCS is linearly interpolated in reduced photon energy.
    Its dielectric-corrected moments are integrated analytically, *not* by
    linearly resampling the suppression factor on BremsLib's coarse photon
    nodes. The vacuum limit preserves the existing unsuppressed calculation.

    Validation: bremslib-radiative-partition, dielectric-suppression, seltzer-berger-partition
    """
    energy = float(incident_energy_eV)
    cutoff = float(cutoff_eV)
    plasma = float(plasma_energy_eV)
    if not np.isfinite(energy) or not np.isfinite(cutoff) or energy <= 0.0 or cutoff <= 0.0:
        raise ValueError("incident energy and radiative cutoff must be positive and finite")
    if not np.isfinite(plasma) or plasma < 0.0:
        raise ValueError("plasma_energy_eV must be finite and nonnegative")
    if cutoff > energy:
        raise ValueError("radiative cutoff cannot exceed incident energy")
    if energy > 1e8 and seltzer_berger is not None:
        return _seltzer_berger_partition(
            seltzer_berger, table, energy, cutoff, plasma, radiation_length_ang
        )
    if radiation_length_ang is not None:
        raise ValueError("LPM requires the Seltzer-Berger partition above 100 MeV")
    T_keV = energy / 1.0e3
    if (
        T_keV < table.minimum_incident_energy_keV
        and not np.isclose(T_keV, table.minimum_incident_energy_keV, rtol=1e-12, atol=0.0)
    ) or (
        T_keV > table.maximum_incident_energy_keV
        and not np.isclose(T_keV, table.maximum_incident_energy_keV, rtol=1e-12, atol=0.0)
    ):
        raise ValueError("incident energy is outside the BremsLib table")

    staged = stage_bremslib_table(table)
    state = bremslib_segment_state(staged, [energy / 1.0e3])
    row = int(BACKEND.to_cpu(state.lower_row)[0])
    tops = np.asarray(table.top_reduced_energy, dtype=float)
    nodes = np.asarray(table.nominal_reduced_energy[:-1], dtype=float)
    reduced = np.unique(np.r_[0.0, nodes, tops[row], tops[row + 1], cutoff / energy, 1.0])
    reduced = reduced[(reduced >= 0.0) & (reduced <= 1.0)]
    photon_grid = energy * reduced
    # (kc / T) * T can round below kc; keep the partition boundary exact.
    photon_grid[reduced == cutoff / energy] = cutoff
    positive = photon_grid > 0.0
    sdcs = np.zeros_like(photon_grid)
    sdcs[positive] = BACKEND.to_cpu(evaluate_bremslib(staged, state, photon_grid[positive]))[0]
    chi = sdcs * photon_grid / (_MB_CM2 * table.atomic_number**2)
    fraction = float(BACKEND.to_cpu(state.energy_fraction)[0])
    lower = float(BACKEND.to_cpu(state.lower_values)[0, 0])
    upper = float(BACKEND.to_cpu(state.upper_values)[0, 0])
    chi[0] = lower + fraction * (upper - lower)
    if np.any(~np.isfinite(chi)) or np.any(chi < 0.0):
        raise ValueError("BremsLib SDCS is not finite and nonnegative")

    return _partition_cells(table, energy, cutoff, plasma, photon_grid, chi)


def _seltzer_berger_partition(table, anchor, energy, cutoff, plasma, radiation_length_ang):
    """Seltzer & Berger (1986), scaled cross section in BREME.DAT.

    For a neutral atom chi = beta² k (d sigma/dk) / Z² in mb, including
    electron-electron emission. Divide by beta² exactly once to obtain
    the host integrand. As T grows, beta² tends to unity. Linear in k/T
    between nodes, log-log in T. The unsuppressed first moment gives the
    ESTAR radiative stopping cross section.

    Validation: seltzer-berger-partition, lpm-suppression
    """
    z = anchor.atomic_number
    values = table.chi(z, energy / 1e6)
    nodes = energy * table.kappa
    if radiation_length_ang is not None:
        nodes, values = refine_lpm_spectrum(nodes, values, z, radiation_length_ang, plasma)
    grid = np.union1d(nodes, [cutoff])
    beta2 = 1.0 - (1.0 + energy / _ELECTRON_REST_EV) ** -2
    chi = np.interp(grid, nodes, values) / beta2
    return _partition_cells(_SeltzerBergerAtom(anchor), energy, cutoff, plasma, grid, chi)


def _partition_cells(table, energy, cutoff, plasma, photon_grid, chi):
    """Split linear cells at an inserted cutoff using the same law for rate and loss.

    Validation: bremslib-radiative-partition, dielectric-suppression, seltzer-berger-partition
    """
    suppression_scale = dielectric_scale_eV(energy, plasma)
    scale = _MB_CM2 * table.atomic_number**2
    soft = hard_first = 0.0
    hard_cells = np.zeros(photon_grid.size - 1, dtype=float)
    for i, (left, right) in enumerate(zip(photon_grid[:-1], photon_grid[1:], strict=True)):
        if suppression_scale == 0.0:
            if left == 0.0:
                first = 0.5 * (chi[i] + chi[i + 1]) * right
                soft += scale * first
                continue
            rate, first = _cell_moments(float(left), float(right), float(chi[i]), float(chi[i + 1]))
        else:
            rate, first = dielectric_cell_moments(
                float(left), float(right), float(chi[i]), float(chi[i + 1]), suppression_scale
            )
        if right <= cutoff:
            soft += scale * first
        else:
            hard_cells[i] = scale * rate
            hard_first += scale * first
    hard_rate = float(hard_cells.sum())
    return RadiativePartition(
        table,
        energy,
        cutoff,
        photon_grid,
        chi,
        hard_cells,
        soft,
        hard_rate,
        hard_first,
        soft + hard_first,
        plasma,
    )


def sample_hard_radiative_photon(
    partition: RadiativePartition,
    electron_direction: np.ndarray,
    energy_uniform: float,
    angle_uniform: float,
    azimuth_uniform: float,
    *,
    schiff_angles: bool = False,
) -> HardRadiativePhoton:
    """Sample photon direction from the parent DDCS and account for momentum.

    The electron retains its direction, as in the existing segment contract;
    residual momentum is assigned to an infinitely heavy target and its recoil
    energy is neglected. BremsLib does not provide a joint photon/electron
    angular distribution. Photon propagation and downstream absorption are
    outside this host-side event contract.

    Above 100 MeV, explicitly request the experimental Schiff transfer
    with ``schiff_angles=True``. BremsLib partitions keep their native law.

    Validation: bremslib-radiative-partition, high-energy-brem-angular
    """
    energy = partition.sample_photon_energy(energy_uniform)
    return hard_radiative_photon_at_energy(
        partition.table,
        partition.incident_energy_eV,
        energy,
        electron_direction,
        angle_uniform,
        azimuth_uniform,
        schiff_angles=schiff_angles,
    )


def hard_radiative_photon_at_energy(
    table: BremsLibBremsstrahlungTable | _SeltzerBergerAtom,
    incident_energy_eV: float,
    photon_energy_eV: float,
    electron_direction: np.ndarray,
    angle_uniform: float,
    azimuth_uniform: float,
    *,
    schiff_angles: bool = False,
    _staged_table: _StagedBremsLib | None = None,
) -> HardRadiativePhoton:
    """Complete a sampled transport photon with its conditional BremsLib angle.

    The conditional angular law is independent of the sampled azimuth.
    For a Seltzer–Berger event, draw in the anchor frame before mapping
    to the laboratory polar angle.

    Validation: bremslib-radiative-partition, high-energy-brem-angular
    """
    if not 0.0 <= angle_uniform < 1.0 or not 0.0 <= azimuth_uniform < 1.0:
        raise ValueError("angle uniforms must be in [0, 1)")
    energy = float(photon_energy_eV)
    incident = float(incident_energy_eV)
    if not np.isfinite(incident) or not np.isfinite(energy) or not 0.0 < energy <= incident:
        raise ValueError("photon energy must be positive and at most the incident energy")
    incoming = np.asarray(electron_direction, dtype=float)
    if (
        incoming.shape != (3,)
        or not np.all(np.isfinite(incoming))
        or not np.isclose(np.linalg.norm(incoming), 1.0, atol=1e-10)
    ):
        raise ValueError("electron_direction must be a finite unit vector")
    if isinstance(table, _SeltzerBergerAtom):
        if not schiff_angles:
            raise ValueError("Seltzer-Berger needs an explicit angular model")
        law = angular_transfer(table.anchor, incident / 1e6, energy / incident)
        polar = law.polar_rad(_sample_polar(law.anchor_rad, law.anchor_density_sr, angle_uniform))
    else:
        theta = np.asarray(table.theta_rad, dtype=float)
        staged = stage_bremslib_table(table) if _staged_table is None else _staged_table
        state = bremslib_segment_state(staged, np.full(theta.size, incident / 1e3), np.cos(theta))
        # The CDF is scale-free: FP32 cells in millibarn keep backward tip angles
        # out of the subnormal range (#1019); binary64 keeps cm², bit-for-bit.
        unit = _cell_unit_cm2(staged)
        ddcs = BACKEND.to_cpu(evaluate_bremslib(staged, state, [energy], unit_cm2=unit))[:, 0]
        polar = _sample_polar(theta, ddcs, angle_uniform)
    reference = np.array([1.0, 0.0, 0.0]) if abs(incoming[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    transverse = np.cross(incoming, reference)
    transverse /= np.linalg.norm(transverse)
    other = np.cross(incoming, transverse)
    phi = 2.0 * np.pi * azimuth_uniform
    photon_direction = np.cos(polar) * incoming + np.sin(polar) * (
        np.cos(phi) * transverse + np.sin(phi) * other
    )
    remaining = incident - energy
    p_in = np.sqrt(incident * (incident + 2.0 * _ELECTRON_REST_EV))
    p_out = np.sqrt(remaining * (remaining + 2.0 * _ELECTRON_REST_EV))
    electron_out = incoming.copy()
    target_momentum = p_in * incoming - energy * photon_direction - p_out * electron_out
    return HardRadiativePhoton(energy, photon_direction, remaining, electron_out, target_momentum)


def _sample_polar(theta, ddcs, angle_uniform):
    """Invert the linear-in-angle density on the unboosted BremsLib grid.

    Validation: bremslib-radiative-partition, high-energy-brem-angular
    """
    # Exact integral of each linear-in-theta cell; the same rule normalizes DDCS.
    widths = np.diff(theta)
    a, b = theta[:-1], theta[1:]
    cell_mass = (
        2.0
        * np.pi
        * (
            ddcs[:-1] * (np.cos(a) - np.cos(b))
            + np.diff(ddcs) / widths * (np.sin(b) - np.sin(a) - widths * np.cos(b))
        )
    )
    cumulative = np.cumsum(cell_mass)
    if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0.0:
        raise ValueError("BremsLib DDCS has no positive angular integral")
    target = angle_uniform * float(cumulative[-1])
    cell = min(int(np.searchsorted(cumulative, target, side="right")), cell_mass.size - 1)
    target -= float(cumulative[cell - 1]) if cell else 0.0
    low, high = float(theta[cell]), float(theta[cell + 1])
    for _ in range(52):
        mid = 0.5 * (low + high)
        partial = (
            2.0
            * np.pi
            * (
                ddcs[cell] * (np.cos(a[cell]) - np.cos(mid))
                + (ddcs[cell + 1] - ddcs[cell])
                / widths[cell]
                * (np.sin(mid) - np.sin(a[cell]) - (mid - a[cell]) * np.cos(mid))
            )
        )
        if partial < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


# Limit simultaneous photon-by-angle cells. Each cell holds a few binary64
# node values and temporaries (the 18-ratio row gathers are gone, #2082), so
# 128 photons fit on an 841-node W grid. This is a working-set cap, not a
# device-wide cache or a configurable change to the sampling law; chunking
# leaves every result bit unchanged.
_COMPLETION_MAX_PHOTONS = 128
_COMPLETION_MAX_ANGLE_ROWS = 131_072


def _complete_hard_radiative_chunk(
    staged, incident, energy, incoming, uniforms, *, schiff_angles=False, polar=None
):
    """Complete one element's photons using the scalar DDCS/CDF arithmetic.

    All arithmetic uses host binary64. For each photon the theta nodes,
    cell integration, side='right' search and 52 midpoint steps
    are those of :func:`hard_radiative_photon_at_energy`. Precomputed
    device ``polar`` angles (#2082) replace that sampling; their transverse
    norms are then vectorized, since their bits already differ from the host.
    """
    theta = np.asarray(staged.table.theta_rad, dtype=float)
    n = energy.size
    if (
        np.any(~np.isfinite(incident))
        or np.any(~np.isfinite(energy))
        or np.any((energy <= 0.0) | (energy > incident))
    ):
        raise ValueError("photon energy must be positive and at most the incident energy")
    if (
        incoming.shape != (n, 3)
        or np.any(~np.isfinite(incoming))
        or np.any(~np.isclose(np.linalg.norm(incoming, axis=1), 1.0, atol=1e-10))
    ):
        raise ValueError("electron_direction must be a finite unit vector")
    if np.any((uniforms < 0.0) | (uniforms >= 1.0)):
        raise ValueError("angle uniforms must be in [0, 1)")

    device_polar = polar is not None
    if device_polar:
        polar = np.asarray(polar, dtype=float)
    elif schiff_angles:
        polar = np.empty(n)
        for i in range(n):
            law = angular_transfer(staged.table, incident[i] / 1e6, energy[i] / incident[i])
            anchor = _sample_polar(law.anchor_rad, law.anchor_density_sr, uniforms[i, 0])
            polar[i] = law.polar_rad(anchor)
    else:
        polar = _bremslib_polar_chunk(staged, incident, energy, uniforms, theta)
    reference = np.where(
        (np.abs(incoming[:, 0]) < 0.9)[:, None],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    )
    transverse = np.cross(incoming, reference)
    # np.linalg.norm(transverse, axis=1) changes the reduction kernel vs the
    # scalar three-vector np.linalg.norm on some NumPy/BLAS builds (1 ULP).
    # Keep only these tiny norms scalar; all cross products, angles and momenta
    # are still vectorized, preserving the pre-batch vector bit pattern.
    if device_polar:
        transverse /= np.linalg.norm(transverse, axis=1)[:, None]
    else:
        transverse /= np.array([np.linalg.norm(vector) for vector in transverse])[:, None]
    other = np.cross(incoming, transverse)
    phi = 2.0 * np.pi * uniforms[:, 1]
    photon_direction = np.cos(polar)[:, None] * incoming + np.sin(polar)[:, None] * (
        np.cos(phi)[:, None] * transverse + np.sin(phi)[:, None] * other
    )
    remaining = incident - energy
    p_in = np.sqrt(incident * (incident + 2.0 * _ELECTRON_REST_EV))
    p_out = np.sqrt(remaining * (remaining + 2.0 * _ELECTRON_REST_EV))
    target_momentum = (
        p_in[:, None] * incoming - energy[:, None] * photon_direction - p_out[:, None] * incoming
    )
    return photon_direction, target_momentum


@dataclass(frozen=True, slots=True)
class _NodeBrackets:
    """Per-photon incident/reduced-energy and per-node angle brackets."""

    row: Any
    fraction: Any
    index: Any
    lower_fraction: Any
    upper_fraction: Any
    physical: Any
    divisor: Any
    cell: Any
    weight: Any
    factor: Any
    Z: Any


def _bremslib_node_brackets(staged, incident_keV, photon_eV, theta) -> _NodeBrackets:
    """The bracket arithmetic of ``evaluate_bremslib_rows`` on photon-major
    ``(incident, cos theta)`` rows, formed once per photon and once per node."""
    xp, REAL = _table_namespace(staged)
    zero, one = REAL(0.0), REAL(1.0)
    T = xp.asarray(incident_keV, dtype=REAL)
    log_grid = staged.log_incident_energy
    log_T = xp.clip(xp.log(xp.maximum(T, REAL(1.0e-30))), log_grid[0], log_grid[-1])
    row = xp.clip(xp.searchsorted(log_grid, log_T, side="right") - 1, 0, log_grid.size - 2)
    fraction = xp.clip((log_T - log_grid[row]) / (log_grid[row + 1] - log_grid[row]), zero, one)
    grid = staged.theta_rad
    cosine = xp.asarray(np.cos(theta), dtype=xp.float64)
    node = xp.asarray(xp.arccos(xp.clip(cosine, -1.0, 1.0)), dtype=REAL)
    cell = xp.clip(xp.searchsorted(grid, node, side="right") - 1, 0, grid.size - 2)
    weight = xp.clip((node - grid[cell]) / (grid[cell + 1] - grid[cell]), zero, one)

    photon = xp.asarray(photon_eV, dtype=REAL)
    reduced = photon / xp.maximum(T * REAL(1.0e3), REAL(1.0e-30))
    index = xp.searchsorted(staged.inner_reduced_energy, reduced, side="right")
    x0 = staged.nominal_reduced_energy[index]
    x1 = staged.nominal_reduced_energy[index + 1]
    top = staged.top_reduced_energy
    last = index == STAGED_RATIO_COUNT - 2

    def reduced_fraction(rows):
        high = xp.where(last, top[rows], x1)
        return xp.clip((reduced - x0) / (high - x0), zero, one)

    return _NodeBrackets(
        row=row,
        fraction=fraction,
        index=index,
        lower_fraction=reduced_fraction(row),
        upper_fraction=reduced_fraction(row + 1),
        physical=(photon > zero) & (reduced <= one),
        divisor=xp.maximum(photon, REAL(_PHOTON_DIVISOR_MIN_EV)),
        cell=cell,
        weight=weight,
        factor=REAL(_MB_CM2 / _cell_unit_cm2(staged)),
        Z=REAL(staged.table.atomic_number),
    )


def _bremslib_node_ddcs(staged, incident_keV, photon_eV, theta):
    """Row DDCS at every theta node, ``(photons, nodes)``, in the staged namespace.

    The operations of ``evaluate_bremslib_rows`` over the photon-major
    ``(incident, cos theta)`` rows, elementwise and in the same order and
    precision, so the result is bitwise. Incident brackets depend only on the
    photon and angle brackets only on the node, so each is formed once; only
    the two reduced-energy nodes the interpolation reads are gathered (#2082),
    instead of all 18 per row and incident bracket.

    Validation: bremslib-angular-model
    """
    xp, REAL = _table_namespace(staged)
    b = _bremslib_node_brackets(staged, incident_keV, photon_eV, theta)
    # The table's own ``(T1, k/T1, theta)`` layout: each photon reads two
    # contiguous theta rows per incident node; the values are the staged ones.
    table = xp.asarray(staged.table.scaled_ddcs_mb_sr, dtype=REAL)

    def along_reduced_energy(rows, f):
        # Theta interpolation at the two read ratio nodes, then k/T.
        v = []
        for k in (b.index, b.index + 1):
            nodes = table[rows, k]
            left = nodes[:, b.cell]
            v.append(left + b.weight * (nodes[:, b.cell + 1] - left))
        return v[0] + f[:, None] * (v[1] - v[0])

    lower = along_reduced_energy(b.row, b.lower_fraction)
    upper = along_reduced_energy(b.row + 1, b.upper_fraction)
    scaled = lower + b.fraction[:, None] * (upper - lower)
    return xp.where(
        b.physical[:, None], scaled * b.factor * b.Z * b.Z / b.divisor[:, None], REAL(0.0)
    )


def _bremslib_angular_grid(staged, incident, energy, theta):
    """Tabulated DDCS and exact solid-angle masses for its linear polar cells."""
    ddcs = _bremslib_node_ddcs(staged, incident / 1e3, energy, theta)
    widths = np.diff(theta)
    a, b = theta[:-1], theta[1:]
    cell_mass = (
        2.0
        * np.pi
        * (
            ddcs[:, :-1] * (np.cos(a) - np.cos(b))
            + np.diff(ddcs, axis=1) / widths * (np.sin(b) - np.sin(a) - widths * np.cos(b))
        )
    )
    return ddcs, cell_mass


def _bremslib_polar_chunk(staged, incident, energy, uniforms, theta):
    n = energy.size
    ddcs, cell_mass = _bremslib_angular_grid(staged, incident, energy, theta)
    widths = np.diff(theta)
    cumulative = np.cumsum(cell_mass, axis=1)
    if np.any(~np.isfinite(cumulative[:, -1]) | (cumulative[:, -1] <= 0.0)):
        raise ValueError("BremsLib DDCS has no positive angular integral")
    target = uniforms[:, 0] * cumulative[:, -1]
    # searchsorted(..., side='right') on each monotone CDF row, including
    # zero-mass cells and exact boundaries. Do not sort photon rows by element
    # before drawing their two uniforms.
    cell = np.minimum(np.count_nonzero(cumulative <= target[:, None], axis=1), widths.size - 1)
    row = np.arange(n)
    target -= np.where(cell > 0, cumulative[row, np.maximum(cell - 1, 0)], 0.0)
    low, high = theta[cell].copy(), theta[cell + 1].copy()
    left, right = ddcs[row, cell], ddcs[row, cell + 1]
    left_theta, width = theta[cell], widths[cell]
    for _ in range(52):
        mid = 0.5 * (low + high)
        partial = (
            2.0
            * np.pi
            * (
                left * (np.cos(left_theta) - np.cos(mid))
                + (right - left)
                / width
                * (np.sin(mid) - np.sin(left_theta) - (mid - left_theta) * np.cos(mid))
            )
        )
        take_low = partial < target
        low = np.where(take_low, mid, low)
        high = np.where(take_low, high, mid)
    return 0.5 * (low + high)


def _lazy_zeros(rows: int) -> np.ndarray:
    """A writable ``(rows, 3)`` float64 zero array whose untouched pages stay unbacked.

    Photon vectors are nonzero on few rows. ``np.zeros`` is hugepage-advised
    by NumPy, so sparse row writes back nearly every 2 MiB page, and
    ``np.zeros_like`` writes every page. A private anonymous mapping without
    hugepages backs only the 4 KiB pages actually written (#825); reads of the
    rest map the shared zero page. Small arrays, and platforms without
    ``MAP_PRIVATE``, use ``np.zeros``.
    """
    nbytes = int(rows) * 3 * np.dtype(float).itemsize
    private = getattr(mmap, "MAP_PRIVATE", None)
    if nbytes == 0 or nbytes < _LAZY_ZERO_BYTES or private is None:
        return np.zeros((rows, 3), dtype=float)
    buffer = mmap.mmap(-1, nbytes, flags=private)
    if hasattr(mmap, "MADV_NOHUGEPAGE"):
        buffer.madvise(mmap.MADV_NOHUGEPAGE)
    return np.frombuffer(buffer, dtype=float).reshape(rows, 3)


def _device_module(array):
    """CuPy for a CUDA array, else ``None`` (CuPy is imported only then)."""
    if getattr(array, "__cuda_array_interface__", None) is None:
        return None
    import cupy

    return cupy


def default_completion_angles() -> str:
    """``"device"`` when the process backend is CuPy (CUDA or HIP), else ``"host"``."""
    return "device" if BACKEND.name in ("cuda", "rocm") else "host"


def complete_hard_radiative_events(
    segments,
    tables,
    seed: int,
    *,
    track_keys=None,
    photon_keys=None,
    schiff_angles=False,
    angles: str | None = None,
) -> None:
    """Attach photon directions and recoil momenta without changing RNG order.

    Draw (polar, azimuth) in canonical positive-photon row order, then group
    by element. With ``track_keys`` (cascades, #923) the two uniforms of each
    photon instead come from its lineage key: the emitting track's key
    ``track_keys[electron_id]`` and the photon's ordinal among that track's
    positive-photon rows in (flight, substep) order, so a photon's direction
    is independent of row, block and generation order. Lineage-keyed draws
    ignore the seed. Explicit photon keys address the selected positive rows in
    input order, independently of which other events were retained, and
    cannot be combined with track keys. Each call stages its own element tables, and non-photon
    rows retain the two zero-vector result fields.

    ``angles`` selects where BremsLib polar angles are sampled; the default
    :func:`default_completion_angles` uses the device on CUDA/ROCm processes
    (#2082). ``"host"`` interpolates and samples in NumPy binary64, bitwise
    independent of the process backend. ``"device"`` repeats the same binary64
    interpolation, CDF and cell search on the device with contraction off; only
    the bisection's ``cos``/``sin`` use device libm, so angles agree with the
    host to rounding. Schiff transfer angles, azimuths and recoil stay on the
    host. Device-resident inputs (#905) gather and download only positive-photon
    indices and their input fields. For identical inputs, tables, RNG keys and
    angle backend, both completed fields match the host-row result bit for bit
    and remain host arrays.

    With schiff_angles enabled, only pre-emission energies above 100 MeV
    use the high-energy transfer. Uniforms retain their original row order.

    Validation: bremslib-radiative-partition, high-energy-brem-angular
    """
    from ..._device_access import require_device_access
    from ._scorer_host_claims import (
        admit_hard_photon_chunk,
        admit_hard_photon_host_rows,
        admit_hard_photon_population,
        admit_hard_photon_table,
    )

    require_device_access("complete hard radiative photons")
    angles = default_completion_angles() if angles is None else angles
    if angles not in ("host", "device"):
        raise ValueError("angles must be 'host' or 'device'")
    require_supported_host_allocation(True, "hard photon completion backend and scratch")
    admit_hard_photon_host_rows(segments["hard_radiative_k_eV"], track_keys)
    cupy = _device_module(segments["hard_radiative_k_eV"])
    xp = np if cupy is None else cupy
    energies = xp.asarray(segments["hard_radiative_k_eV"])
    rows_xp = xp.flatnonzero(energies > 0.0)
    photon_rows = rows_xp if cupy is None else cupy.asnumpy(rows_xp)
    admit_hard_photon_population(photon_rows.size)

    def gathered(name):
        # Gather the photon rows before any float cast: a cast of a narrower
        # per-segment field would otherwise copy every row.
        values = xp.asarray(segments[name])[rows_xp]
        return values if cupy is None else cupy.asnumpy(values)

    directions = _lazy_zeros(energies.size)
    momenta = _lazy_zeros(energies.size)
    if photon_keys is not None:
        if track_keys is not None or np.shape(photon_keys) != photon_rows.shape:
            raise ValueError("explicit photon keys require one key per positive photon row")
        from .lineage import keyed_uniforms

        uniforms = keyed_uniforms(photon_keys, 2)
    elif track_keys is None:
        rng = np.random.default_rng(int(seed) ^ 0xD6023FEA38B57C29)
        # Shape (N, 2) consumes exactly the same consecutive MT/PCG uniform
        # words as the former two scalar random() calls per photon (even N=0).
        uniforms = rng.random((photon_rows.size, 2))
    else:
        uniforms = _lineage_photon_uniforms(
            track_keys, gathered("electron_id"), gathered("flight_id"), gathered("substep_id")
        )
    by_z = {table.atomic_number: table for table in tables.values()}
    element = gathered("hard_radiative_Z")
    incident = gathered("E_end_keV").astype(float, copy=False) * 1e3
    photon_energy = gathered("hard_radiative_k_eV").astype(float, copy=False)
    incoming = gathered("v_hat").astype(float, copy=False)
    for z in dict.fromkeys(element.tolist()):
        admit_hard_photon_table(by_z[int(z)])
        # Polar sampling reads the original (incident, ratio, angle) layout.
        staged = stage_bremslib_table(by_z[int(z)], array_module=np, sparse=True)
        selected = np.flatnonzero(element == z)
        max_photons = max(
            1,
            min(_COMPLETION_MAX_PHOTONS, _COMPLETION_MAX_ANGLE_ROWS // staged.table.theta_rad.size),
        )
        groups = [(selected, False)]
        if schiff_angles:
            above = incident[selected] > 1e8
            groups = [(selected[~above], False), (selected[above], True)]
        for group, transferred in groups:
            if angles == "device" and not transferred and group.size:
                from ._hard_radiative_device import device_bremslib_polar

                # Host brackets and direction algebra are a few vectors per photon.
                admit_hard_photon_chunk(group.size, 2)
                polar = device_bremslib_polar(
                    staged,
                    incident[group],
                    photon_energy[group],
                    uniforms[group, 0],
                    np.asarray(staged.table.theta_rad, dtype=float),
                )
                completed, target = _complete_hard_radiative_chunk(
                    staged,
                    incident[group],
                    photon_energy[group],
                    incoming[group],
                    uniforms[group],
                    polar=polar,
                )
                directions[photon_rows[group]] = completed
                momenta[photon_rows[group]] = target
                continue
            for start in range(0, group.size, max_photons):
                offsets = group[start : start + max_photons]
                admit_hard_photon_chunk(offsets.size, staged.table.theta_rad.size)
                completed, target = _complete_hard_radiative_chunk(
                    staged,
                    incident[offsets],
                    photon_energy[offsets],
                    incoming[offsets],
                    uniforms[offsets],
                    schiff_angles=transferred,
                )
                rows = photon_rows[offsets]
                directions[rows] = completed
                momenta[rows] = target
    segments["hard_radiative_direction"] = directions
    segments["hard_radiative_target_momentum_eV_c"] = momenta


def _lineage_photon_uniforms(track_keys, track, flight, substep):
    """Direction uniforms ``(n, 2)`` of photon rows keyed by lineage and ordinal (#923)."""
    from .lineage import (
        PROCESS_HARD_PHOTON_DIRECTION,
        daughter_keys,
        keyed_uniforms,
        parent_ordinals,
    )

    track = np.asarray(track, dtype=np.int64)
    order, ordinal = parent_ordinals(track, np.asarray(substep), np.asarray(flight))
    keys = np.empty(track.size, dtype=np.uint64)
    keys[order] = daughter_keys(
        np.asarray(track_keys, dtype=np.uint64)[track[order]],
        PROCESS_HARD_PHOTON_DIRECTION,
        ordinal,
    )
    return keyed_uniforms(keys, 2)


# PENELOPE-2024 Eq. 3.154 polynomial coefficients of t, t^2, ..., t^7.
_FP_COEFFICIENTS = (
    -1.2359e-1,
    6.1274e-2,
    -3.1516e-2,
    7.7446e-3,
    -1.0595e-3,
    7.0568e-5,
    -1.8080e-6,
)


def positron_brems_factor(atomic_number, energy_eV):
    """Positron/electron radiative cross-section ratio ``F_p(Z, E)``.

    Source: PENELOPE-2024 Eqs. 3.153–3.155 (fit to Kim et al. 1986, ~0.5%),
    ``F_p = 1 - exp(sum_j a_j t^j)``, ``t = ln(1 + 10^6 E/(Z^2 m_e c^2))``;
    SBETHE ``RSTP`` applies the same factor in positron mode. The factor is
    independent of the reduced photon energy, so it scales the integrated
    and differential cross sections alike.
    Limits: ``F_p -> 1`` for ``E -> inf``; ``F_p -> 0`` as ``E -> 0``.

    Units: E in eV. Validation: positron-brems-scaling
    """
    z = np.asarray(atomic_number, dtype=float)
    t = np.log1p(1.0e6 * np.asarray(energy_eV, dtype=float) / (_ELECTRON_REST_EV * z * z))
    exponent = np.zeros_like(t)
    for coefficient in reversed(_FP_COEFFICIENTS):
        exponent = (exponent + coefficient) * t
    return 1.0 - np.exp(exponent)


def positron_bremslib_tables(
    tables: Mapping[str, BremsLibBremsstrahlungTable],
) -> dict[str, BremsLibBremsstrahlungTable]:
    """Electron BremsLib tables rescaled to positrons by ``F_p(Z, T_1)``.

    Multiplies each element's scaled SDCS and DDCS at every incident node
    ``T_1`` by :func:`positron_brems_factor` (PENELOPE-2024 Eq. 3.153): the
    photon-energy and angular shapes are the electron ones. ``key`` gains a
    ``+positron-fp`` suffix so a run identity cannot confuse the two.

    Validation: positron-brems-scaling
    """
    out = {}
    for element, table in tables.items():
        factor = positron_brems_factor(table.atomic_number, table.incident_energy_keV * 1e3)
        out[element] = replace(
            table,
            key=f"{table.key}+positron-fp",
            scaled_sdcs_mb=table.scaled_sdcs_mb * factor[:, None],
            scaled_ddcs_mb_sr=table.scaled_ddcs_mb_sr * factor[:, None, None],
        )
    return out


def pack_radiative_layer_tables(
    compositions: Sequence[Sequence[tuple[str, float]]],
    tables: Mapping[str, BremsLibBremsstrahlungTable],
    min_energy_eV: float,
    max_energy_eV: float,
    *,
    dielectric: bool = False,
) -> tuple:
    """Pad the BremsLib SDCS and number densities for the exact scalar kernels.

    Every requested element must have a table covering the complete electron
    range. There is no EEDL fallback inside a coupled transport mode.

    Validation: dielectric-suppression
    """
    if not compositions or any(not comp for comp in compositions):
        raise ValueError("radiative transport needs a nonempty composition in every layer")
    n_layers = len(compositions)
    max_elements = max(len(comp) for comp in compositions)
    selected = []
    for comp in compositions:
        layer = []
        for element, density in comp:
            table = tables.get(element)
            if table is None:
                raise ValueError(
                    f"coupled radiative transport needs a BremsLib table for {element}"
                )
            if table.atomic_number != TRANSPORT_ELEMENTS[element]["Z"]:
                raise ValueError(f"BremsLib atomic number does not match {element}")
            if min_energy_eV / 1e3 < table.minimum_incident_energy_keV * (
                1.0 - 1e-12
            ) or max_energy_eV / 1e3 > table.maximum_incident_energy_keV * (1.0 + 1e-12):
                raise ValueError(
                    f"electron energy range is outside the BremsLib table for {element}"
                )
            layer.append((table, float(density) * 1e24))
        selected.append(layer)
    # The medium's plasma frequency is set by ALL constituent electrons,
    # not each element's isolated density. It is therefore shared by every
    # element in a layer, including the absorbing substrate of a stack.
    if dielectric:
        from ...materials import MediumSpec
        from ...materials.attenuation import plasma_energy_eV

        plasma_by_layer = claimed_host_array(
            n_layers,
            float,
            "radiative plasma table",
            lambda: np.array(
                [
                    plasma_energy_eV(MediumSpec(f"radiative-layer-{i}", tuple(composition)))
                    for i, composition in enumerate(compositions)
                ],
                dtype=float,
            ),
        )
    else:
        plasma_by_layer = claimed_zeros(n_layers, "radiative plasma table")
    max_incident = max(table.incident_energy_keV.size for layer in selected for table, _ in layer)
    n_reduced = selected[0][0][0].nominal_reduced_energy.size
    layers = (n_layers, max_elements)
    incident_shape = (*layers, max_incident)
    nominal_shape = (*layers, n_reduced)
    sdcs_shape = (*incident_shape, n_reduced)
    element_slots = n_layers * max_elements
    count_bytes = (n_layers + 2 * element_slots) * np.dtype(np.int32).itemsize
    data_values = element_slots * (1 + 2 * max_incident + n_reduced + max_incident * n_reduced)
    table_bytes = count_bytes + data_values * np.dtype(float).itemsize
    with host_array_claims(table_bytes, "radiative layer tables") as track:
        n_elements = track(np.array([len(layer) for layer in selected], dtype=np.int32))
        n_incident = track(np.zeros(layers, dtype=np.int32))
        atomic_number = track(np.zeros(layers, dtype=np.int32))
        density_cm3 = track(np.zeros(layers))
        incident_keV = track(np.zeros(incident_shape))
        nominal = track(np.zeros(nominal_shape))
        top = track(np.zeros(incident_shape))
        scaled_sdcs = track(np.zeros(sdcs_shape))
    for layer_index, layer in enumerate(selected):
        for element_index, (table, density) in enumerate(layer):
            nT = table.incident_energy_keV.size
            if table.nominal_reduced_energy.size != n_reduced:
                raise ValueError("BremsLib tables have inconsistent reduced-energy grids")
            n_incident[layer_index, element_index] = nT
            atomic_number[layer_index, element_index] = table.atomic_number
            density_cm3[layer_index, element_index] = density
            incident_keV[layer_index, element_index, :nT] = table.incident_energy_keV
            nominal[layer_index, element_index] = table.nominal_reduced_energy
            top[layer_index, element_index, :nT] = table.top_reduced_energy
            scaled_sdcs[layer_index, element_index, :nT] = table.scaled_sdcs_mb
    return (
        n_elements,
        n_incident,
        atomic_number,
        density_cm3,
        incident_keV,
        nominal,
        top,
        scaled_sdcs,
        plasma_by_layer,
    )


def validate_radiative_args(
    radiative_model,
    radiative_cutoff_eV,
    bremslib_tables,
    *,
    energy_model,
    keep_segments_on_device,
    cascade=False,
) -> bool:
    """Check ``simulate_trajectories``' radiative arguments; True in coupled mode."""
    if radiative_model not in ("auto", "uncoupled", "bremslib-soft-hard"):
        raise ValueError("radiative_model must be 'auto', 'uncoupled' or 'bremslib-soft-hard'")
    if radiative_model == "uncoupled":
        if radiative_cutoff_eV is not None or bremslib_tables is not None:
            raise ValueError(
                "radiative_cutoff_eV and bremslib_tables require "
                "radiative_model='bremslib-soft-hard'"
            )
        return False
    if radiative_model == "auto" and bremslib_tables is None:
        warnings.warn(
            "BremsLib tables are unavailable; using uncoupled radiative scoring. "
            "Install tables with `pyrite tables fetch bremslib` or explicitly select "
            "radiative_model='uncoupled'.",
            PhysicsFallbackWarning,
            stacklevel=2,
        )
        return False
    if bremslib_tables is None:
        raise ValueError("bremslib-soft-hard requires bremslib_tables")
    if radiative_cutoff_eV is not None and (
        not np.isfinite(radiative_cutoff_eV) or radiative_cutoff_eV <= 0.0
    ):
        raise ValueError("radiative_cutoff_eV must be positive and finite")
    if energy_model != "midpoint":
        raise ValueError("bremslib-soft-hard requires midpoint transport")
    if keep_segments_on_device and cascade:
        # Cascade joins, pair conversion and positron launches read photon
        # rows as host arrays; only the single-pass result stays resident.
        raise ValueError("bremslib-soft-hard secondary cascades join photon rows on the host")
    return True


def validate_candidate_radiative_args(p, radiative_mode, shell_mode):
    """Admit the exact continuous-loss electron candidate."""
    if p._electron_radiative_layers is not None and (
        not radiative_mode
        or p.transport_precision != "fp64"
        or p.straggling
        or p.mixed_elastic is not None
        or shell_mode
    ):
        raise ValueError(
            "candidate radiative banks require FP64 "
            "and detailed elastic transport with continuous collision stopping"
        )


def _pack_electron_banks(layers, compositions, minimum_eV, maximum_eV):
    """Put upper rows after all physical layers, preserving both sets of knots."""
    if len(layers) != len(compositions):
        raise ValueError("candidate radiative banks require one entry per physical layer")
    for layer, composition in zip(layers, compositions, strict=True):
        expected_z = [TRANSPORT_ELEMENTS[symbol]["Z"] for symbol, _ in composition]
        expected_density = [float(density) * 1e24 for _, density in composition]
        if not (
            layer.minimum_eV <= minimum_eV <= maximum_eV <= layer.maximum_eV
            and np.array_equal(layer.lower[2][0], expected_z)
            and np.array_equal(layer.lower[3][0], expected_density)
        ):
            raise ValueError(
                "candidate radiative banks do not cover the layer composition and energies"
            )
    banks = [layer.lower for layer in layers] + [layer.upper for layer in layers]
    fields = list(zip(*banks, strict=True))
    elements, incident, reduced = (
        max(bank[field].shape[axis] for bank in banks) for field, axis in ((2, 1), (4, 2), (5, 2))
    )
    # Duplicate a native interior knot and its ordinate to equalize strides.
    # Integrators skip coincident breakpoints. The tip stays in the last slot.
    if any(bank[5].shape[-1] < 3 for bank in banks):
        raise ValueError("candidate radiative banks need at least three reduced-energy knots")
    for field in (5, 7):
        fields[field] = tuple(
            np.take(
                array,
                np.r_[
                    0, np.ones(reduced - array.shape[-1], dtype=int), np.arange(1, array.shape[-1])
                ],
                axis=-1,
            )
            for array in fields[field]
        )
    shapes = (
        (),
        (elements,),
        (elements,),
        (elements,),
        (elements, incident),
        (elements, reduced),
        (elements, incident),
        (elements, incident, reduced),
        (),
    )
    return tuple(
        np.concatenate(
            [
                np.pad(
                    array,
                    (
                        (0, 0),
                        *(
                            (0, width - size)
                            for width, size in zip(shape, array.shape[1:], strict=True)
                        ),
                    ),
                )
                for array in arrays
            ]
        )
        for shape, arrays in zip(shapes, fields, strict=True)
    )


def radiative_core_args(
    compositions,
    tables,
    cutoff_eV,
    electron_cutoffs_keV,
    energies_keV,
    seed,
    n_electrons,
    start=0,
    *,
    moment_mode="exact",
    moment_policy=None,
    electron_layers=None,
) -> tuple:
    """Transport ``radiative_args``: stream keys, cutoff, physical and moment tables.

    Validation: dielectric-suppression
    """
    from ._jit_radiative import radiative_stream_keys
    from .radiative_moment_transport import validate_moment_policy

    validate_moment_policy(moment_policy, moment_mode, True)
    min_cutoff_eV = float(np.min(electron_cutoffs_keV)) * 1e3
    if cutoff_eV > min_cutoff_eV:
        raise ValueError("radiative_cutoff_eV must not exceed the electron cutoff")
    maximum_eV = float(np.max(energies_keV)) * 1e3
    # Ter--Mikaelian suppression is on for every coupled run so the model has
    # no step in beam energy; at low gamma it reaches only k ~ hbar*omega_p.
    packed = (
        pack_radiative_layer_tables(
            compositions, tables, min_cutoff_eV, maximum_eV, dielectric=True
        )
        if electron_layers is None
        else _pack_electron_banks(electron_layers, compositions, min_cutoff_eV, maximum_eV)
    )
    if moment_mode == "table":
        from .radiative_moment_transport import pack_transport_moments

        bank_bounds = None
        if electron_layers is not None:
            if cutoff_eV >= 1e8:
                raise ValueError("candidate moment tables require a photon cutoff below 100 MeV")
            bank_bounds = [(max(cutoff_eV, layer.minimum_eV), 1e8) for layer in electron_layers]
            bank_bounds += [(1e8, layer.maximum_eV) for layer in electron_layers]
        plasma = pack_transport_moments(
            compositions,
            tables,
            min_cutoff_eV,
            maximum_eV,
            cutoff_eV,
            packed,
            policy=moment_policy,
            bank_bounds=bank_bounds,
        )
        packed = (*packed[:-1], plasma)
    elif moment_mode != "exact":
        raise ValueError("moment_mode must be table or exact")
    keys = radiative_stream_keys(seed, n_electrons, start=start)
    return (keys, float(cutoff_eV)) + packed


def add_radiative_result_fields(
    result,
    photon_k_eV,
    photon_Z,
    tables,
    cutoff_eV,
    seed,
    plasma_energy_eV_by_layer=None,
    *,
    complete=True,
    track_keys=None,
    schiff_angles=False,
) -> None:
    """Attach photon rows, their completed kinematics, and the mode's identity.

    ``complete=False`` (#864, live streamed scoring) omits the completed
    direction/recoil fields; completion's own generator leaves every other
    field unchanged.
    """
    result["hard_radiative_k_eV"] = photon_k_eV
    result["hard_radiative_Z"] = photon_Z
    if complete:
        complete_hard_radiative_events(
            result, tables, seed, track_keys=track_keys, schiff_angles=schiff_angles
        )
    result["radiative"] = radiative_result_identity(
        tables, cutoff_eV, plasma_energy_eV_by_layer, schiff_angles=schiff_angles
    )


def radiative_result_identity(tables, cutoff_eV, plasma_energy_eV_by_layer, *, schiff_angles=False):
    """Radiative transport provenance shared by row and statistics outputs."""
    plasma = np.asarray(
        [] if plasma_energy_eV_by_layer is None else plasma_energy_eV_by_layer, dtype=float
    )
    return {
        "model": "bremslib-seltzer-berger-candidate" if schiff_angles else "bremslib-soft-hard",
        **(
            {
                "dielectric_model": "ter-mikaelian-v1",
                "plasma_energy_eV_by_layer": tuple(float(x) for x in plasma),
            }
            if plasma.size and np.any(plasma > 0.0)
            else {}
        ),
        "cutoff_eV": float(cutoff_eV),
        "bremslib_tables": tuple(
            sorted(
                (element, table.atomic_number, table.key, table.digest)
                for element, table in tables.items()
            )
        ),
    }
