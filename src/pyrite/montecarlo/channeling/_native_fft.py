"""Rust dispatch for host FFTs in the channeling solvers."""

import numpy as np
from scipy import fft as sp_fft

from ..._util.kernel_backend import kernel_backend

_PARALLEL_MIN_POINTS = 8192


def _prefer_scipy(size: int, axis_length: int, *, last_two_axes: bool) -> bool:
    # Pocketfft wins for medium serial axial grids and large axial batches.
    if last_two_axes:
        return 2048 < size < _PARALLEL_MIN_POINTS or size > 65536
    if size < _PARALLEL_MIN_POINTS:
        return False
    # Wide density grids with short cell axes benefit from the parallel
    # input copy. The crossover grows with the transformed axis length.
    return not (
        (axis_length == 16 and size >= 1024 * 1024) or (axis_length == 32 and size >= 1152 * 1024)
    )


def native_fft(values, *, inverse, last_two_axes):
    """Transform an eligible host array, or return None for the caller's fallback.

    The route depends only on the array's shape, dtype and layout, never on
    the thread count, so a run's bits do not change with ``NUMBA_NUM_THREADS``.
    """
    if kernel_backend() != "rust" or not isinstance(values, np.ndarray):
        return None
    axes = values.shape[-2:] if last_two_axes else values.shape[:1]
    if (
        len(axes) != (2 if last_two_axes else 1)
        or 0 in axes
        or values.dtype != np.dtype(np.complex128)
        or not values.flags.c_contiguous
        or not values.flags.aligned
        or _prefer_scipy(values.size, axes[0], last_two_axes=last_two_axes)
    ):
        return None

    from numba import get_num_threads

    from pyrite import _native

    transform = _native.quantum_fft2 if last_two_axes else _native.quantum_fft_axis0
    return transform(values, inverse=inverse, threads=get_num_threads())


def fft_axis0(values, *, inverse=False):
    """Transform a density jump along the cell axis on the host."""
    result = native_fft(values, inverse=inverse, last_two_axes=False)
    if result is not None:
        return result
    # Callers may set the SciPy thread count with scipy.fft.set_workers.
    transform = sp_fft.ifft if inverse else sp_fft.fft
    return transform(values, axis=0, overwrite_x=True)
