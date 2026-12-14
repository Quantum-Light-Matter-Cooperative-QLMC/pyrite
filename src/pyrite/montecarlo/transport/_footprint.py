"""Lateral footprint shape of the charged transport stack (#2089).

``_simulate_trajectories(_crystal_shape=...)`` selects the side boundary of
the finite footprint. ``"prism"`` is the historical rectangular footprint;
``"cylinder"`` is a z-aligned circular cylinder, centered on x=y=0, whose
diameter is ``crystal_width_mm == crystal_height_mm``. Only the CPU cores
implement the cylinder. Validation: cylinder-scene-boundary
"""

import numpy as np

from .core_geometry import FOOTPRINT_CYLINDER, FOOTPRINT_NONE, FOOTPRINT_PRISM

CRYSTAL_SHAPES = ("prism", "cylinder")


def footprint_code(p, transport_core, width_mm, height_mm) -> int:
    """Core ``finite_footprint`` code after refusing unsupported cylinder paths.

    Validation: cylinder-scene-boundary
    """
    shape = p._crystal_shape
    if shape not in CRYSTAL_SHAPES:
        raise ValueError(f"_crystal_shape must be one of {CRYSTAL_SHAPES}")
    if width_mm is None:
        if shape == "cylinder":
            raise ValueError("a cylindrical footprint needs its diameter as width and height")
        return FOOTPRINT_NONE
    if shape == "prism":
        return FOOTPRINT_PRISM
    if width_mm != height_mm:
        raise ValueError("a cylindrical footprint needs equal width and height (its diameter)")
    if transport_core not in ("lockstep", "per-electron"):
        raise ValueError("a cylindrical footprint runs only on the CPU lockstep/per-electron cores")
    if p.groove is not None or p.pair_production_model is not None:
        raise ValueError("a cylindrical footprint supports neither grooves nor in-stack pairs")
    return FOOTPRINT_CYLINDER


def footprint_alive(position_ang, controls) -> np.ndarray:
    """Entry rows inside the closed lateral footprint (boundary included).

    Validation: cylinder-scene-boundary
    """
    width, height = controls.width_ang, controls.height_ang
    if width is None:
        return np.ones(position_ang.shape[0], dtype=bool)
    x, y = position_ang[:, 0], position_ang[:, 1]
    if controls.footprint == FOOTPRINT_CYLINDER:
        return np.hypot(x, y) <= width / 2.0
    return (np.abs(x) <= width / 2.0) & (np.abs(y) <= height / 2.0)
