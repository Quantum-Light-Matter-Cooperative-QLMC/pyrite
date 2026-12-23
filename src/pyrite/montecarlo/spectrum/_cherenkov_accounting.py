"""Private joint-field preflight and per-passage energy checks.

Validation: cherenkov-tr-component-accounting
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np

from ...materials.optical_media import CherenkovMedium
from ._cherenkov_field import _joint_slab_field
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
    result = np.trapezoid(energy[:, None] * density, energy, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite joint face energy")
    return _FaceEnergy(float(result[0]), float(result[1]))
