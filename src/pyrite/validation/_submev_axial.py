"""The sub-MeV axial screen's common well-momentum cutoff convention."""

import numpy as np

from pyrite.materials.channeling.axial import AxialProfile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV


def basis_orders(
    profile: AxialProfile, gamma: float, depth_eV: float, cutoff: float
) -> tuple[int, int]:
    """Round each reciprocal-space cutoff up and cap it at the profile's stored order."""
    q = cutoff * np.sqrt(2.0 * gamma * M_E_EV * depth_eV) / HBARC_EV_ANG
    x, y = (
        min(int(np.ceil(q * length / (2.0 * np.pi))), cap)
        for length, cap in zip(profile.period_ang, profile.max_order, strict=True)
    )
    return x, y
