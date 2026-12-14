"""Analytic limits for intrinsic CXR polarization."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cxr._stokes import lab_basis, lab_fields, stokes_fields


@pytest.mark.parametrize("n_hat", ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, 0.0, -0.8]))
def test_lab_basis_is_transverse_and_right_handed(n_hat):
    x, y = lab_basis(n_hat)
    np.testing.assert_allclose(np.cross(x, y), n_hat, atol=1e-15)
    np.testing.assert_allclose(np.stack((x, y)) @ n_hat, 0.0, atol=1e-15)


def test_circular_sign_and_common_phase():
    np.testing.assert_array_equal(stokes_fields(1.0 + 0.0j, 1.0j), [2.0, 0.0, 0.0, 2.0])
    np.testing.assert_array_equal(stokes_fields(1.0 + 0.0j, -1.0j), [2.0, 0.0, 0.0, -2.0])
    np.testing.assert_array_equal(stokes_fields(1.0 + 2.0j, 2.0 + 4.0j), [25, -15, 20, 0])


def test_azimuthal_average_cancels_linear_stokes_on_axis():
    angles = np.arange(8) * np.pi / 4
    sigma = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(8)))
    n_hat = np.array([0.0, 0.0, 1.0])
    pi = np.cross(sigma, n_hat)
    x, y = lab_fields(lab_basis(n_hat), sigma, pi, 1.0j, 2.0j)
    np.testing.assert_allclose(np.sum(stokes_fields(x, y), axis=1), [40, 0, 0, 0], atol=2e-14)


def test_shchagin_kinematic_pxr_equal_offsets():
    # Eq. (20): E_perp/E_parallel = -1/cos(2 phi) at equal offsets.
    # At a 30-degree Bragg angle this is -2. The analyzer axes here are
    # +x in the diffraction plane and +y perpendicular to it.
    n_hat = np.array([0.0, 0.0, 1.0])
    x, y = lab_fields(
        lab_basis(n_hat), np.array([0, 1, 0]), np.array([1, 0, 0]), -2.0j, 1.0j
    )
    i, q, u, v = stokes_fields(x, y)
    assert q / i == pytest.approx(-0.6)
    assert u / i == pytest.approx(-0.8)
    assert np.hypot(q, u) / i == pytest.approx(1.0)
    assert v == 0
