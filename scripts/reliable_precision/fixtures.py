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


def tungsten_slab(draws, *, energy_keV, thickness_ang, math_mode="reproducible"):
    """Pin the #1939 point-beam tungsten case independently of the ambient math mode."""
    import pyrite as pr
    from pyrite.api import build_case

    scene = pr.Scene(
        pr.Beam(energy_keV, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab(
            "tungsten",
            thickness_ang,
            tilt_deg=10.0,
            tilt_azim_deg=100.0,
            footprint=pr.geometry.Footprint(5, 5),
        ),
        pr.Detector(),
    )
    return dict(
        build_case(
            scene,
            pr.Numerics(
                sampling=pr.config.FixedSampling(draws, draws),
                seed=11,
                execution=pr.config.KernelTuning(math=math_mode),
            ),
            physics=pr.Physics(cxr_source="none"),
        )
    )
