"""Private joint-field preflight and per-passage energy checks.

Validation: cherenkov-tr-component-accounting
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from ..._cherenkov_config import OPTICAL_GRID_EV
from ..._energy_grid_encoding import decode_energy_grid
from ...materials.crystal import ALPHA_FS, HC_EV_ANG, M_E_EV
from ...materials.optical_media import CherenkovMedium
from ._cherenkov_field import _crossing, _joint_slab_field
from .cherenkov_tracks import DEFAULT_MAX_ENERGY_FRACTION, DEFAULT_MAX_RECOIL_FRACTION
from .optical_transition_validity import hemisphere_directions


def _require_joint_ownership(
    *,
    transition_radiation: str,
    radiative_model: str,
    band_eV: tuple[float, float],
    other_bands_eV: dict[str, tuple[float, float]],
) -> None:
    """Check resolved source supports before transport, including replay.

    Chi et al. (2025), doi:10.1038/s41377-024-01712-x Eq. (2). The same
    current integral contains interface and velocity-change amplitudes.
    A subthreshold straight crossing can still have nonzero TR. Refuse
    standalone TR even on another grid. Require uncoupled transport until
    the energy support of its radiative stopping term is separated.

    Validation: cherenkov-tr-component-accounting
    """
    if transition_radiation != "none":
        raise ValueError("optical_joint already includes planar-stack transition radiation")
    if radiative_model != "uncoupled":
        raise ValueError("optical_joint requires uncoupled radiative transport")
    lo, hi = band_eV
    if not 0 < lo < hi < math.inf:
        raise ValueError("invalid optical_joint band")
    for name, (lower, upper) in other_bands_eV.items():
        if not 0 < lower < upper < math.inf or (lower <= hi and upper >= lo):
            raise ValueError(f"{name} must have known support disjoint from optical_joint")


def _grid_support(encoded, name):
    grid = decode_energy_grid(encoded)
    if name in ("E_grid", "E_grid_line"):
        # The characteristic source uses bin means, so its first bin can
        # extend into the optical band even when every centre lies above it.
        from ._characteristic_profiles import _energy_bin_edges_and_widths

        grid, _ = _energy_bin_edges_and_widths(grid)
    if grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError(f"optical_joint requires resolved increasing {name}")
    return float(grid[0]), float(grid[-1])


def require_optical_ownership(case, components=None, *, require_grids=False, spectral_axes=None):
    """Enforce one source on declared and materialized grids, including repairs.

    A joined checkpoint may have a transition companion even when the
    authoritative line case never selected it. Inspect the arrays as well
    as the configuration before accepting or reusing the score.

    Validation: cherenkov-tr-component-accounting
    """
    components = {} if components is None else components
    transition = (
        case.get("transition_radiation") is not None
        or components.get("spec_transition") is not None
    )
    bands = {name: _grid_support(axis, name) for name, axis in (spectral_axes or {}).items()}
    for key in ("E_grid_line", "E_grid_brem", "E_grid"):
        if case.get(key) is not None or (require_grids and key != "E_grid"):
            bands[key] = _grid_support(case.get(key), key)
        if components.get(key) is not None:
            bands[f"scored {key}"] = _grid_support(components[key], key)
    _require_joint_ownership(
        transition_radiation="enabled" if transition else "none",
        radiative_model=case.get("radiative_model", "uncoupled"),
        band_eV=(float(OPTICAL_GRID_EV[0]), float(OPTICAL_GRID_EV[-1])),
        other_bands_eV=bands,
    )


def _joint_energy_bound_eV(
    *,
    downstream_eV: float,
    upstream_eV: float,
    remainder_bound_eV: float | None,
    soft_loss_eV: float,
    min_kinetic_eV: float,
    max_photon_eV: float,
) -> float:
    """Screen a complete passage before averaging over histories.

    Poynting balance (Jackson, Classical Electrodynamics, 3rd ed., §6.7).
    Use disjoint full-face outward energies over the entire band plus an
    independent upper bound on remaining energy (lateral escape, stored
    and dissipated energy and numerical error). No internal-source or
    detector terms. A transparent infinite film can still guide light.
    The two vacuum hemispheres alone cannot supply this balance.

    The bulk study thresholds are necessary screening cuts only. Zero
    radiation with zero continuous loss passes the energy cut.

    Validation: cherenkov-tr-component-accounting
    """
    if remainder_bound_eV is None:
        raise ValueError("joint feedback requires a bound on unobserved energy")
    energies = downstream_eV, upstream_eV, remainder_bound_eV, soft_loss_eV
    if not all(math.isfinite(v) and v >= 0 for v in energies):
        raise ValueError("expected finite nonnegative passage energies in eV")
    if not 0 < max_photon_eV <= min_kinetic_eV < math.inf or (
        max_photon_eV > DEFAULT_MAX_RECOIL_FRACTION * min_kinetic_eV
    ):
        raise ValueError("joint recoil is unsupported")
    bound = downstream_eV + upstream_eV + remainder_bound_eV
    if bound > DEFAULT_MAX_ENERGY_FRACTION * soft_loss_eV:
        raise ValueError("joint radiation feedback is unsupported")
    return bound


class _FaceEnergy(NamedTuple):
    downstream_eV: float
    upstream_eV: float


def _joint_face_spectrum(
    segments: Mapping[str, Any],
    medium: CherenkovMedium,
    energy_eV: np.ndarray,
    *,
    thickness_mm: float,
    subdivisions: int,
    n_cos: int,
    n_phi: int,
) -> np.ndarray:
    """Return photons/eV per passage, columns downstream then upstream.

    Chi et al. (2025), Eq. (2), with the reciprocal vacuum normalization.
    Integrate the summed s,p density against d(cos theta) dphi before
    acceptance. Uniform vacuum motion cancels on both faces. Infinite
    film only, excluding guided modes, rim radiation and dissipation.

    Validation: cherenkov-joint-face-energy
    """
    energy = np.asarray(energy_eV, dtype=float)
    if (
        energy.ndim != 1
        or energy.size < 2
        or not np.all(np.diff(energy) > 0)
        or (energy[0], energy[-1]) != medium.band_eV
    ):
        raise ValueError("expected increasing energy grid spanning the full bound band")
    if any(
        isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in (n_cos, n_phi)
    ):
        raise ValueError("expected positive integer hemisphere orders")
    # Both hemispheres share the transverse grid. The field supplies the axial sign.
    directions, weights = hemisphere_directions(n_cos, n_phi, forward=True)
    density = np.empty((energy.size, 2))
    for i, photon in enumerate(energy):
        for j, upstream in enumerate((False, True)):
            field = _joint_slab_field(
                segments,
                medium,
                directions[:, 0],
                directions[:, 1],
                energy_eV=photon,
                thickness_mm=thickness_mm,
                subdivisions=subdivisions,
                observe_upstream=upstream,
            )
            density[i, j] = weights @ np.sum(np.abs(field) ** 2, axis=-1)
    if not np.isfinite(density).all():
        raise ValueError("nonfinite joint face spectrum")
    return density


def _joint_face_energy(
    segments: Mapping[str, Any],
    medium: CherenkovMedium,
    energy_eV: np.ndarray,
    *,
    thickness_mm: float,
    subdivisions: int,
    n_cos: int,
    n_phi: int,
) -> _FaceEnergy:
    """Integrate both propagating hemispheres before detector acceptance.

    Chi et al. (2025), doi:10.1038/s41377-024-01712-x, Eq. (2), with
    the vacuum photon normalization of cherenkov-joint-slab-field.
    For a single complete passage integrate E times the summed s,p
    photon density against dE d(cos theta) dphi. Uniform vacuum motion
    gives zero on both faces. Refine all grids before interpreting the
    result. Guided modes and dissipation require a separate bound.

    Validation: cherenkov-joint-face-energy
    """
    energy = np.asarray(energy_eV, dtype=float)
    density = _joint_face_spectrum(
        segments,
        medium,
        energy,
        thickness_mm=thickness_mm,
        subdivisions=subdivisions,
        n_cos=n_cos,
        n_phi=n_phi,
    )
    result = np.trapezoid(energy[:, None] * density, energy, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite joint face energy")
    return _FaceEnergy(float(result[0]), float(result[1]))


def _lossless_film_bound_eV(
    segments: Mapping[str, Any], medium: CherenkovMedium, *, thickness_mm: float
) -> float:
    """Screen one forward primary with an analytic in-band energy ceiling.

    Chi et al. (2025), Eq. (2), DTU MFP thesis §4.2 Eq. (4.3) and
    Poynting balance (Jackson §6.7). Infinite lossless nonmagnetic film
    with n >= 1. Bound both vacuum hemispheres and TE/TM guided branches
    without sampling phase. Use unit-flux exterior scattering, triangle
    inequalities, mode counts and lower bounds on guided norms. The
    ceiling vanishes with bandwidth. No sidewalls or dissipative loss.

    Validation: cherenkov-film-feedback
    """
    if not 0 < thickness_mm < math.inf:
        raise ValueError("expected positive finite film thickness")
    eps = medium._band_epsilon()
    if (
        medium.absorption_basis != "assumed-lossless"
        or np.any(eps.imag != 0)
        or np.any(eps.real < 1)
    ):
        raise ValueError("feedback envelope requires explicit lossless index >= 1")
    rows, order, upstream = _crossing(segments, thickness_mm)
    if upstream:
        raise ValueError("feedback envelope requires a forward crossing")
    lo, hi = medium.band_eV
    # Linear epsilon interpolation puts every in-band maximum at a knot
    # or band endpoint. k is in inverse angstroms here.
    maximum = float(eps.real.max())
    n = math.sqrt(maximum)
    v = math.sqrt(maximum - 1)
    k = 2 * math.pi / HC_EV_ANG
    length = float(rows.length_ang.sum())
    transverse = np.linalg.norm(rows.direction[:, :2], axis=1)
    lateral = float(transverse @ rows.length_ang)
    endpoints = [order[0], order[-1]]
    kinetic = np.array([rows.kinetic_start_keV[order[0]], rows.kinetic_end_keV[order[-1]]])
    tau = kinetic * (1e3 / M_E_EV)
    momentum = np.sqrt(tau * (2 + tau))
    t = transverse[endpoints]
    gap = (1 + tau) / momentum - n * t
    if not np.all(gap > 0):
        raise ValueError("exterior speed outside guided envelope")

    def integral(distance, exterior):
        # Exact integral of (k E distance + exterior)^2 across the band.
        a = k * lo * distance + exterior
        b = k * hi * distance + exterior
        return (hi - lo) * (a * a + a * b + b * b) / 3

    # Each vacuum primitive has norm <= beta gamma. A face sees
    # incident and reflected fields on one leg and transmission on the other.
    faces = integral(length, 3 * float(momentum.max())) / math.pi
    guided = 0.0
    if v > 0:
        # N/D <= 1/D_min + v/pi for either polarization. Absorb the
        # square root of the TM norm's epsilon factor into its overlap.
        count = 1 / (k * lo * thickness_mm * 1e7) + v / math.pi
        te = integral(lateral, float(np.sum(t / gap)))
        tm = integral(length, n * float(np.sum(np.hypot(n, v * t) / gap)))
        guided = 2 * count * (te + tm)
    # The entire bound replaces the numerical face estimates. Do not
    # add the faces a second time or assign the ceiling to escaped light.
    return _joint_energy_bound_eV(
        downstream_eV=0.0,
        upstream_eV=0.0,
        remainder_bound_eV=ALPHA_FS * (faces + guided),
        soft_loss_eV=float(np.sum(rows.kinetic_start_keV - rows.kinetic_end_keV) * 1000),
        min_kinetic_eV=float(rows.kinetic_end_keV.min() * 1000),
        max_photon_eV=hi,
    )
