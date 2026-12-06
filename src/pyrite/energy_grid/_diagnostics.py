"""Private dispatch for host energy-grid diagnostics."""

from types import ModuleType

import numpy as np

from .._native_cpu import load_native_cpu
from .._util.env import env_value


def _native_for_diagnostics(*arrays: np.ndarray) -> ModuleType | None:
    if env_value("PYRITE_FERRITE_GRID_DIAGNOSTICS") != "1":
        return None
    from .._backend import BACKEND

    if BACKEND.name != "cpu" or any(
        a.ndim != 1 or a.dtype != np.float64 or not (a.flags.c_contiguous and a.flags.aligned)
        for a in arrays
    ):
        return None
    native = load_native_cpu(force=True)
    if native is None or not hasattr(native, "grid_intrinsic_deviation"):
        raise RuntimeError("Grid diagnostics require a pyrite-ferrite wheel with grid kernels.")
    return native


def _yield_and_centroid(
    E_grid: np.ndarray, density: np.ndarray, *, positive_only: bool = False
) -> tuple[float, float]:
    if E_grid.shape == density.shape:
        native = _native_for_diagnostics(E_grid, density)
        if native is not None:
            total, centroid = native.grid_yield_and_centroid(E_grid, density, positive_only)
            return float(total), float(centroid)
    total = float(np.trapezoid(density, E_grid))
    if positive_only:
        centroid = float(np.trapezoid(E_grid * density, E_grid) / total) if total > 0.0 else np.nan
    else:
        centroid = float(np.trapezoid(density * E_grid, E_grid)) / total if total else np.nan
    return total, centroid
