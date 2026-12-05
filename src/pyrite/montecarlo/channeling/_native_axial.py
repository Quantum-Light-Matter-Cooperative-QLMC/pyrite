"""Rust dispatch for the axial MCWF split-step batch advance."""

import numpy as np

from ..._util.kernel_backend import kernel_backend


def native_axial_stepper(potential_phase, shape, area, cells):
    """Return a native :class:`pyrite._native.AxialStepper` for this grid, if selected."""
    if kernel_backend() != "rust":
        return None

    from pyrite import _native

    return _native.AxialStepper(
        np.ascontiguousarray(potential_phase, dtype=np.complex128),
        int(shape[0]),
        int(shape[1]),
        float(area),
        float(cells),
    )


def native_axial_advance(stepper, lagged, full, live, thresholds, max_steps):
    """Advance one batch natively; returns ``(lagged, steps, norms)``."""
    from numba import get_num_threads

    return stepper.advance(
        np.ascontiguousarray(lagged, dtype=np.complex128),
        np.ascontiguousarray(full, dtype=np.complex128),
        np.ascontiguousarray(live, dtype=bool),
        np.ascontiguousarray(thresholds, dtype=np.float64),
        int(max_steps),
        threads=get_num_threads(),
    )
