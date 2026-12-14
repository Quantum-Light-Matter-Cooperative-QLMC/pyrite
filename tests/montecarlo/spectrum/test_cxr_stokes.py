"""Analytic limits for intrinsic CXR polarization."""

import numpy as np
import pytest

from pyrite._backend import REAL
from pyrite.montecarlo.spectrum import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr._stokes import lab_basis, lab_fields, stokes_fields
from tests.montecarlo.coherent.test_coherent_emission import _segments, _straight_flight_segments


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
    x, y = lab_fields(lab_basis(n_hat), np.array([0, 1, 0]), np.array([1, 0, 0]), -2.0j, 1.0j)
    i, q, u, v = stokes_fields(x, y)
    assert q / i == pytest.approx(-0.6)
    assert u / i == pytest.approx(-0.8)
    assert np.hypot(q, u) / i == pytest.approx(1.0)
    assert v == 0


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"coherent": True},
        {"coherent": True, "physical_electrons": 1},
        {"line_quadrature": "bin-mean"},
    ],
)
def test_stokes_planar_line_preserves_scalar_intensity_bitwise(options):
    grid = np.arange(700.0, 1500.0, 5.0)
    kwargs = dict(crystal="hopg", hkl_list=[(0, 0, 2)], B_ang2=0.8, n_hat=[0.8, 0.0, 0.6])
    segments = _segments()
    intensity = mc_cxr_spectrum(segments, grid, **kwargs, **options)
    stokes = mc_cxr_spectrum(segments, grid, **kwargs, **options, stokes=True)
    peak = intensity.max()
    assert peak > 0.0
    np.testing.assert_array_equal(stokes[:, 0], intensity)
    tolerance = max(1e-10, 500 * np.finfo(REAL).eps)
    np.testing.assert_allclose(stokes[:, 1], intensity, rtol=tolerance, atol=peak * tolerance)
    np.testing.assert_allclose(stokes[:, 2:], 0.0, atol=peak * tolerance)


def test_grouped_stokes_forms_fields_before_power():
    grid = np.arange(700.0, 1500.0, 5.0)
    kwargs = dict(
        crystal="hopg",
        hkl_list=[(0, 0, 2)],
        B_ang2=0.8,
        n_hat=[1, 0, 0.1],
        node_support_cutoff=None,
    )
    grouped = _straight_flight_segments(split=True)
    grouped["flight_id"] = np.zeros(2, dtype=np.int64)
    incoherent = mc_cxr_spectrum(grouped, grid, **kwargs, stokes=True)
    coherent = mc_cxr_spectrum(grouped, grid, **kwargs, stokes=True, coherent=True)
    peak = coherent[:, 0].max()
    assert peak > 0
    tolerance = max(1e-10, 500 * np.finfo(REAL).eps)
    np.testing.assert_allclose(incoherent, coherent, rtol=tolerance, atol=peak * tolerance)
