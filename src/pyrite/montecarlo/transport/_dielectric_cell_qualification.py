"""Private CPU qualification of the analytic dielectric cell moments."""

import numpy as np
from numba import njit

from ..._native_cpu import load_native_cpu
from ..._util.env import env_value
from .dielectric_radiative import dielectric_cell_moments


@njit(cache=True)
def _numba_cell_moments_batch(cells):
    out = np.empty((cells.shape[0], 2), dtype=np.float64)
    for i in range(cells.shape[0]):
        left, right, chi_left, chi_right, scale_ev = cells[i]
        out[i, 0], out[i, 1] = dielectric_cell_moments(left, right, chi_left, chi_right, scale_ev)
    return out


def cell_moments_batch(cells):
    """Evaluate [left, right, chi_left, chi_right, scale_ev] for each row."""
    cells = np.require(cells, np.float64, ("C", "A"))
    if cells.ndim != 2 or cells.shape[1] != 5:
        raise ValueError("cells must have shape (n, 5)")
    if env_value("PYRITE_FERRITE_DIELECTRIC_CELLS") != "1":
        return _numba_cell_moments_batch(cells)
    native = load_native_cpu(force=True)
    kernel = getattr(native, "dielectric_cell_moments_batch", None)
    if not callable(kernel):
        raise RuntimeError(
            "Dielectric cell qualification requires a pyrite-ferrite wheel with the kernel."
        )
    return kernel(cells)
