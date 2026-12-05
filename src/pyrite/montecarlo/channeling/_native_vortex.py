"""Rust dispatch for the band-limited disk interpolation of the OAM projection."""

import numpy as np

from ..._util.kernel_backend import kernel_backend


def native_disk_interpolator(ex, ey):
    """Return the native interpolator for these Fourier bases, if selected."""
    if kernel_backend() != "rust":
        return None

    from pyrite import _native

    return _native.QuantumDiskInterpolator(
        np.ascontiguousarray(ex, dtype=np.complex128),
        np.ascontiguousarray(ey, dtype=np.complex128),
    )


def native_disk_values(interpolator, spectrum):
    """Interpolate ``spectrum`` with the native interpolator on Numba's threads."""
    from numba import get_num_threads

    return interpolator.values(
        np.ascontiguousarray(spectrum, dtype=np.complex128), threads=get_num_threads()
    )


def native_vortex_projector(ex, ey, x, y, rho_weight, ells):
    """Return the native fused batch projector for these disk bases, if selected."""
    if kernel_backend() != "rust":
        return None

    from pyrite import _native

    return _native.QuantumVortexProjector(
        np.ascontiguousarray(ex, dtype=np.complex128),
        np.ascontiguousarray(ey, dtype=np.complex128),
        np.ascontiguousarray(x, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(rho_weight, dtype=np.float64),
        np.ascontiguousarray(ells, dtype=np.int64),
    )


def native_vortex_project(projector, phis, tilts):
    """Project a batch of states with the native fused projector on Numba's threads."""
    from numba import get_num_threads

    return projector.project(
        np.ascontiguousarray(phis, dtype=np.complex128),
        np.ascontiguousarray(tilts, dtype=np.float64),
        threads=get_num_threads(),
    )
