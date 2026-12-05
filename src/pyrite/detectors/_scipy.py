"""Backend dispatch for the detector package's SciPy primitives."""

from collections.abc import Callable

import numpy as np

from .._util.kernel_backend import kernel_backend, native_rounding_verified


def _special(name, x):
    if kernel_backend() == "rust" and "raise" not in np.geterr().values():
        values = np.asarray(x)
        if values.dtype == np.float64 and native_rounding_verified("scipy"):
            from pyrite import _native

            result = getattr(_native, f"special_{name}")(
                np.require(values, requirements=("C", "A"))
            )
            return result[()] if values.ndim == 0 else result

    from scipy import special

    return getattr(special, name)(x)


def erf(x):
    return _special("erf", x)


def ndtr(x):
    return _special("ndtr", x)


def spence(x):
    return _special("spence", x)


def gaussian_filter1d_constant(values, sigma):
    if (
        kernel_backend() == "rust"
        and values.dtype == np.float64
        and values.size
        and np.isfinite(sigma)
        and sigma * sigma > 0.0
        and "raise" not in np.geterr().values()
        and native_rounding_verified("ndimage_correlate", "numpy_exp")
    ):
        from pyrite import _native

        return _native.detectors_gaussian_filter1d(
            np.require(values, requirements=("C", "A")), sigma
        )

    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(values, sigma, mode="constant", cval=0.0)


def minimize_bounded(
    objective: Callable[[np.float64], float], bounds: tuple[float, float], xatol: float
) -> tuple[np.float64, bool]:
    if kernel_backend() == "rust" and "raise" not in np.geterr().values():
        from pyrite import _native

        x, _, _, _, status = _native.special_minimize_bounded(objective, *bounds, xatol)
        return np.float64(x), status == 0

    from scipy.optimize import minimize_scalar

    result = minimize_scalar(objective, bounds=bounds, method="bounded", options={"xatol": xatol})
    return result.x, result.success


def brentq(objective: Callable[[float], float], a: float, b: float) -> float:
    if kernel_backend() == "rust" and native_rounding_verified("scipy_brent"):
        from pyrite import _native

        return _native.special_brentq(objective, a, b)

    from scipy.optimize import brentq as scipy_brentq

    return scipy_brentq(objective, a, b)
