"""Compatibility facade for the package-root photon-continuum-floor leaf.

The floor itself lives in :mod:`pyrite._photon_continuum_floor` so that
``campaign`` can resolve a declared band against a medium's floor without
importing this driver package, which would put the two in a static import
cycle (see ``docs/repo_map.md`` and the note in ``energy_grid/__init__.py``).
:func:`geometric_continuum_grid` lives in :mod:`pyrite._continuum_grid` with the
rest of continuum node placement and is re-exported here.
"""

import numpy as np

from .._continuum_grid import geometric_continuum_grid
from .._photon_continuum_floor import (
    DATA_SUPPORT_LIMITS_EV,
    continuum_medium_key,
    data_support_floor_eV,
    photon_continuum_floor_eV,
)
from .._photon_continuum_floor import (
    floored_lattice_start_eV as _reference_floored_lattice_start_eV,
)
from .._util.kernel_backend import kernel_backend

__all__ = [
    "DATA_SUPPORT_LIMITS_EV",
    "continuum_medium_key",
    "data_support_floor_eV",
    "floored_lattice_start_eV",
    "geometric_continuum_grid",
    "photon_continuum_floor_eV",
]


def floored_lattice_start_eV(material, step_eV: float) -> float:
    """Lowest multiple of ``step_eV`` at or above the derived continuum floor."""
    if kernel_backend() == "rust":
        step = float(step_eV)
        if not np.isfinite(step) or step <= 0.0:
            raise ValueError("step_eV must be a finite positive number")
        resolved = photon_continuum_floor_eV(continuum_medium_key(material))
        from pyrite import _native

        return _native.grids_energy_floored_lattice_start_eV(resolved, step)
    return _reference_floored_lattice_start_eV(material, step_eV)
