"""Independent integrals and limits for bulk emission. Validation: lpm-suppression"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from pyrite.montecarlo.transport.lpm import (
    _LPM_EV_PER_ANG,
    _lpm_factor,
    _migdal_functions,
    refine_lpm_spectrum,
)


def _integrals(s):
    """Klein Eqs. 73–74 directly, u = st. Exponential tail beyond 50 is negligible."""

    def integrate(kernel):
        return quad(
            lambda u: np.exp(-u) * np.sin(u) * kernel(u / s) / s,
            0,
            50,
            points=[s] if s < 50 else None,
            epsabs=1e-14,
            epsrel=5e-14,
        )[0]

    g = 24 * s * s * (np.pi / 2 - integrate(lambda t: 2 * np.exp(-t / 2) / (-np.expm1(-t))))
    phi = 12 * s * s * (integrate(lambda t: 1 / np.tanh(t / 2)) - np.pi / 2)
    return g, phi


@pytest.mark.parametrize("s", [0.01, 0.1, 0.5, 1.0, 10.0, 32.0, 33.0])
def test_spin_functions_against_migdal_integrals(s):
    # Raw integral differences amplify quadrature error by order 48 s².
    np.testing.assert_allclose(_migdal_functions(s), _integrals(s), rtol=2e-9)


def test_lpm_scale_and_asymptotes():
    # Klein Eq. 31, two significant figures, X0 = 1 cm.
    assert _LPM_EV_PER_ANG * 1e8 == pytest.approx(7.7e12, rel=0.005)
    energy, lpm = 1e10, 2.7e12
    onset = energy**2 / lpm
    k = onset * np.array([1e-16, 1e-14, 1e-12, 200.0])
    ratio = _lpm_factor(k, energy, 74, lpm, 0.0)
    # Eq. 82 assumes xi=2 and drops relative O(s) terms.
    np.testing.assert_allclose(ratio[:3], 3 * np.sqrt(k[:3] / onset), rtol=1e-6)
    assert ratio[-1] == pytest.approx(1, abs=1e-4)
    # With nonzero plasma energy the LPM correction disappears in the IR.
    assert _lpm_factor(k, energy, 74, lpm, 80.3)[0] == 1


def test_overlap_against_implicit_s_and_direct_integrals():
    # W-like medium. Plasma and multiple scattering both matter near 3 MeV.
    energy, k, ep, lpm = 1e10, 3e6, 80.3, 2.7e12
    s1 = 74 ** (2 / 3) / 184**2
    rhs = k * lpm / (8 * energy * (energy - k))
    s = brentq(lambda x: x * x * (1 + np.log(x) / np.log(s1)) - rhs, s1, 1)
    g, phi = _integrals(s * (1 + (energy * ep / 510998.95 / k) ** 2))
    flip = k * k
    nonflip = 2 * (energy**2 + (energy - k) ** 2)
    expected = rhs / s**2 * (flip * g + nonflip * phi) / (flip + nonflip)
    assert _lpm_factor(k, energy, 74, lpm, ep) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("length", [0.0, -1.0, np.nan, np.inf])
def test_invalid_radiation_length_refused(length):
    with pytest.raises(ValueError, match="radiation_length_ang"):
        refine_lpm_spectrum(np.array([0.0, 1e9]), np.ones(2), 74, length, 0.0)
