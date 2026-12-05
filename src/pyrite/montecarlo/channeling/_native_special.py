"""Rust dispatch of the SciPy special functions the channeling kernels use.

Under ``PYRITE_KERNEL_BACKEND=rust`` the Bessel, orthogonal-polynomial, Airy
and Voigt helpers route to their ``pyrite._native`` twins (the
``pyrite-special`` bindings); the quantum-channeling family holds those twins
to bounded parity, with each compared quantity's bound documented beside its
test in ``tests/test_native_special_functions.py``. Under ``numba`` SciPy
evaluates them unchanged, so the reference code paths stay as they were.
"""

import numpy as np
from scipy import special as _scipy

# `jv` lives in the shared leaf, which `quantum` may import too.
from ..._util.native_special import jv as jv


def _contiguous(x):
    """``x`` as a C-contiguous float64 array, keeping 0-d inputs 0-d.

    ``np.ascontiguousarray`` would promote a scalar to shape ``(1,)``, which
    then refuses ``float()`` in the callers that read one value.
    """
    return np.require(x, dtype=np.float64, requirements="C")


def _native_backend():
    """The ``pyrite._native`` module under ``rust``, else ``None``."""
    from ..._util.kernel_backend import kernel_backend

    if kernel_backend() != "rust":
        return None
    from pyrite import _native

    return _native


def j0(x):
    """Bessel ``J_0(x)`` (:func:`scipy.special.j0`)."""
    native = _native_backend()
    if native is not None:
        return native.special_j0(_contiguous(x))
    return _scipy.j0(x)


def ive(v, x):
    """Scaled modified Bessel ``I_v(x) e^{-|x|}`` for integer orders
    (:func:`scipy.special.ive`)."""
    native = _native_backend()
    if native is not None:
        return native.special_ive(_contiguous(v), _contiguous(x))
    return _scipy.ive(v, x)


def eval_hermite(n, x):
    """Physicists' Hermite polynomial ``H_n(x)``
    (:func:`scipy.special.eval_hermite`)."""
    native = _native_backend()
    if native is not None:
        return native.special_eval_hermite(_contiguous(n), _contiguous(x))
    return _scipy.eval_hermite(n, x)


def eval_genlaguerre(n, alpha, x):
    """Generalized Laguerre polynomial ``L_n^alpha(x)``
    (:func:`scipy.special.eval_genlaguerre`)."""
    native = _native_backend()
    if native is not None:
        return native.special_eval_genlaguerre(
            _contiguous(n),
            _contiguous(alpha),
            _contiguous(x),
        )
    return _scipy.eval_genlaguerre(n, alpha, x)


def airy_ai(x):
    """Airy function ``Ai(x)`` (the first output of :func:`scipy.special.airy`,
    the only one the entry-state code reads)."""
    native = _native_backend()
    if native is not None:
        return native.special_airy_ai(_contiguous(x))
    return _scipy.airy(x)[0]


def voigt_profile(x, sigma, gamma):
    """Voigt profile (:func:`scipy.special.voigt_profile`)."""
    native = _native_backend()
    if native is not None:
        return native.special_voigt_profile(
            _contiguous(x),
            _contiguous(sigma),
            _contiguous(gamma),
        )
    return _scipy.voigt_profile(x, sigma, gamma)
