"""Dispatch SciPy sampling and spectrum primitives to their verified Rust twins."""

from importlib import import_module

import numpy as np

from .kernel_backend import kernel_backend, native_rounding_verified


def brentq(objective, a, b, **tolerances):
    """Solve a bracketed root with SciPy's defaults or explicit tolerances."""
    if native_rounding_verified("scipy_brent"):
        native = import_module("pyrite._native")
        return native.special_brentq(objective, a, b, **tolerances)

    from scipy.optimize import brentq as scipy_brentq

    return scipy_brentq(objective, a, b, **tolerances)


def _evaluate(name, x):
    if native_rounding_verified("scipy") and "raise" not in np.geterr().values():
        values = np.asarray(x)
        if values.dtype == np.float64:
            native = import_module("pyrite._native")
            result = getattr(native, f"special_{name}")(np.require(values, requirements=("C", "A")))
            return result[()] if values.ndim == 0 else result

    from scipy import special

    return getattr(special, name)(x)


def ndtr(x):
    """Return the standard-normal CDF."""
    return _evaluate("ndtr", x)


def ndtri(x):
    """Return the standard-normal quantile."""
    return _evaluate("ndtri", x)


def k0(x):
    """Return the modified Bessel function of the second kind of order zero."""
    return _evaluate("k0", x)


def k1(x):
    """Return the modified Bessel function of the second kind of order one."""
    return _evaluate("k1", x)


def jv(v, x):
    """Bessel ``J_v(x)`` for integer orders (:func:`scipy.special.jv`).

    Under ``rust`` this is the ``pyrite-special`` twin, held to the quantum
    channeling family's bounded parity (bounds beside the tests in
    ``tests/test_native_special_functions.py``); otherwise SciPy. Shared by
    the channeling kernels and ``quantum._longitudinal``.
    """
    if kernel_backend() == "rust":
        native = import_module("pyrite._native")
        return native.special_jv(
            np.require(v, dtype=np.float64, requirements="C"),
            np.require(x, dtype=np.float64, requirements="C"),
        )
    from scipy import special

    return special.jv(v, x)
