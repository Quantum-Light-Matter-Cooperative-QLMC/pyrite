"""Native spline dispatch for BremsLib reduced-energy refinement."""

import numpy as np

from ._util.kernel_backend import native_rounding_verified

_CUBIC_BAND_SITES = ("lapack_spline_tridiagonal", "numpy_scalar_square")
_FIT_SITES = (
    "scipy_spline_collocation",
    "blas_spline_band",
    "lapack_spline_givens",
    "scipy_spline_qr",
    "scipy_spline_back",
    "scipy_bspline_evaluate",
)


def cubic_values(nodes, values, queries):
    """Evaluate a calibrated not-a-knot spline, or return None."""
    if len(nodes) > 3:
        sites = _CUBIC_BAND_SITES
    elif len(nodes) == 3:
        first, middle, last = map(float, nodes)
        symmetric = middle - first == last - middle == 1.0
        sites = ("blas_spline_cholesky",) if symmetric else ("blas_spline_dense",)
    else:
        sites = ()
    if not native_rounding_verified("scipy_ppoly", *sites):
        return None
    from . import _native

    try:
        return _native.materials_cubic_spline(nodes, values, queries)
    except ValueError:
        return None


def can_refine_rows(t1, nodes, values):
    """Select the native batch for the staged float64 layout and verified sites."""
    return (
        native_rounding_verified(*_FIT_SITES)
        and type(nodes) is np.ndarray
        and type(values) is np.ndarray
        and t1.ndim == 1
        and nodes.shape == values.shape == (t1.size, 13)
        and nodes.dtype == values.dtype == np.float64
        and np.all(np.isfinite(nodes) & np.isfinite(values))
        and np.all(nodes[:, 1] > 0)
    )


def sub_nodes(nodes, values, inserted, linear, born):
    """Compute every row's inserted SDCS values in a single native call, or return None."""
    from . import _native

    born = [
        None if row is None else tuple(np.ascontiguousarray(array) for array in row) for row in born
    ]
    try:
        return _native.materials_bremslib_sub_nodes(
            np.ascontiguousarray(nodes), np.ascontiguousarray(values), inserted, linear, born
        )
    except ValueError:
        return None
