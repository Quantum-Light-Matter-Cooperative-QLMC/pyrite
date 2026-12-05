"""Backend selection for the channeling matrix exponential."""

import numpy as np
from scipy import linalg

from ..._util.kernel_backend import kernel_backend


def expm(matrix):
    """Use the complex Rust kernel for square double-precision NumPy matrices.

    Empty, non-finite and subclassed inputs keep SciPy, which the Rust port
    refuses or would treat differently. A real input returns the contiguous
    real part, as SciPy does; its imaginary part is exactly zero.
    """
    if (
        kernel_backend() == "rust"
        and type(matrix) is np.ndarray
        and matrix.ndim == 2
        and matrix.shape[0] == matrix.shape[1]
        and matrix.size > 0
        and matrix.dtype in (np.dtype(np.float64), np.dtype(np.complex128))
        and np.isfinite(matrix).all()
    ):
        from ... import _native

        result = _native.quantum_expm(np.ascontiguousarray(matrix, dtype=np.complex128))
        return result.real.copy() if matrix.dtype == np.float64 else result
    return linalg.expm(matrix)
