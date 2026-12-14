"""Intrinsic CXR polarization in a common transverse laboratory frame."""

import numpy as np


def lab_basis(n_hat):
    """Return the transverse axes for a unit observation direction.

    Project laboratory +x, falling back to +y near the x axis. The second
    axis completes a right-handed frame with the outgoing photon direction.
    """
    n_hat = np.asarray(n_hat, dtype=float)
    reference = np.array([1.0, 0.0, 0.0])
    if abs(n_hat[0]) > 1.0 - 1e-12:
        reference = np.array([0.0, 1.0, 0.0])
    x = reference - (reference @ n_hat) * n_hat
    x /= np.linalg.norm(x)
    return x, np.cross(n_hat, x)


def lab_fields(basis, e_sigma, e_pi, a_sigma, a_pi):
    """Project complex fields using the actual local polarization vectors.

    A basis vector may be shared by a reflection or supplied per transport row
    for a sampled crystallite. The local basis has its own handedness.
    """
    x, y = basis
    return (
        (e_sigma @ x) * a_sigma + (e_pi @ x) * a_pi,
        (e_sigma @ y) * a_sigma + (e_pi @ y) * a_pi,
    )


def stokes_fields(x, y):
    """Return (I, Q, U, V) for a Jones field or elementwise array of fields.

    Trace and off-diagonal entries of J = E E† give the Stokes parameters
    (Mishchenko et al., §1.3, with the sign convention below). The axes are
    right-handed with the outgoing ray. V = 2 Im(y x*) is positive for
    (1, +i) with exp(-i omega t). A common phase cancels, so real Jones
    coefficients times any common complex scalar give V = 0.

    Validation: cxr-stokes-output
    """
    xx = x.real**2 + x.imag**2
    yy = y.real**2 + y.imag**2
    yx = y * x.conjugate()
    return xx + yy, xx - yy, 2.0 * yx.real, 2.0 * yx.imag


def _add_stokes(st, powers, weight):
    for target, power in zip(st.stokes, powers, strict=True):
        target += power * weight


def _stokes_powers(st, x, y):
    return stokes_fields(x, y)[-len(st.stokes) :]
