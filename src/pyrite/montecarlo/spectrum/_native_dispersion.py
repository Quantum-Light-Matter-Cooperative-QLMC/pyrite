"""Call-time dispatch for coherent dispersion's SciPy spline twins."""

import numpy as np
from scipy.interpolate import PPoly

from ..._util.kernel_backend import native_rounding_verified

SITES = ("scipy_spline_collocation", "blas_spline_band", "scipy_fitpack", "scipy_ppoly")


def enabled():
    """Whether the Rust backend can reproduce every spline stage."""
    return native_rounding_verified(*SITES)


def build(nodes, values, offset):
    """Construct the cubic and both derivative polynomials from Rust arrays."""
    from ... import _native

    knots, coefficients = _native.materials_spline_interpolate(nodes, values)
    cubic, first, second = _native.materials_spline_ppoly(knots, coefficients, offset)
    return (
        PPoly.construct_fast(cubic, knots),
        PPoly.construct_fast(first, knots),
        PPoly.construct_fast(second, knots),
    )


def evaluate(poly, queries):
    """Evaluate the spline while preserving the shape of scalar and array queries."""
    from ... import _native

    return _native.materials_ppoly_evaluate(poly.x, poly.c, np.require(queries, requirements="C"))
