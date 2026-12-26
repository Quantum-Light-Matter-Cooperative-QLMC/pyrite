"""Amorphous optical slab lowering for #692."""

from dataclasses import replace

from ..materials import CATALOG


def material_params(sweep, cherenkov):
    """Resolve the material consistently for lowering and campaign identity."""
    from .sweep import crystal_params

    if cherenkov is None:
        return crystal_params(sweep.target.material, sweep.n_families or 4)
    return optical_material(sweep.target)


def attach_optical(cases, cherenkov):
    """Validate optical cases after CXR and transport models are fully resolved."""
    if cherenkov is None:
        return cases
    return [replace(case, cherenkov=cherenkov) for case in cases]


def optical_material(target):
    """Charged transport through the circumscribing box of the disk.

    Only centered through-going tracks that stay inside the independently
    screened disk enter the field calculation. No fictitious crystal lattice
    is assigned to the amorphous medium.
    """
    from .geometry import Slab

    if (
        not isinstance(target, Slab)
        or target.material != "sio2"
        or target.cut is not None
        or target.entrance_face is not None
        or target.mosaic
    ):
        raise ValueError("cherenkov requires a flat homogeneous amorphous sio2 slab")
    return dict(
        crystal=target.material,
        composition=list(CATALOG.media[target.material].composition),
        hkl_list=[],
        beam_uvw=None,
        surface_hkl=None,
        B_ang2=0.0,
    )


def optical_record(scene, physics):
    """Match a physical planar detector to the single calibrated optical cell."""
    if physics.cherenkov is None:
        return None
    from .._planar_geometry import PlanarPose
    from ..instrument import PlanarDetector

    record = physics.cherenkov.to_record()
    detector = scene.detector
    if (
        scene.filters
        or scene.assembly is not None
        or scene.acquisition is not None
        or scene.channeling is not None
    ):
        raise ValueError("cherenkov excludes filters, assemblies, X-ray acquisition and channeling")
    if isinstance(detector, PlanarDetector):
        z = (1 + record["distance_um"]) * 1e-3
        if (
            detector.pixels is not None
            or detector.size_mm != (0.002, 0.004)
            or detector.pose != PlanarPose((0.00125, 0.0, z))
            or detector.response is not None
        ):
            raise ValueError(
                "cherenkov requires one unpixelated 2 × 4 µm plane centered at "
                f"(1.25, 0, {z * 1000:g}) µm, facing +z, with only its optical calibration"
            )
    return record
