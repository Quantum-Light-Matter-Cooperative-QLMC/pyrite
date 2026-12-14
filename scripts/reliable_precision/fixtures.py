"""Case factories for paired scoring on the same complete histories."""

import numpy as np

from pyrite.campaign.geometry import Footprint, Slab
from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases


def silicon_slab(
    draws, *, tilt_deg, spot_fwhm_mm, footprint_mm, thickness_ang, energy_keV, brem_grid_eV
):
    """Build the configurable finite silicon slab used by the #1938 adapter."""
    sweep = Sweep(
        target=Slab(
            "silicon",
            thickness_ang=thickness_ang,
            tilt_deg=tilt_deg,
            footprint=Footprint(*footprint_mm),
        ),
        beam=BeamSpec.isotropic(spot_fwhm_mm, energy_keV=energy_keV),
        n_electrons=draws,
        n_electrons_brem=draws,
        n_families=None,
    )
    (case,) = build_cases(sweep)
    case = dict(case)
    case.pop("line_grid_policy", None)
    return {**case, "E_grid_brem": np.linspace(*brem_grid_eV)}
