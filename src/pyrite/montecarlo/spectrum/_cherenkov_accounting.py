"""Private joint-field preflight and per-passage energy checks.

Validation: cherenkov-tr-component-accounting
"""

from __future__ import annotations

import math

from .cherenkov_tracks import DEFAULT_MAX_ENERGY_FRACTION, DEFAULT_MAX_RECOIL_FRACTION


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
    The downstream-only prototype cannot supply this balance.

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
