"""Analytic fixtures for the #1901 opt-in pilot."""

import numpy as np
import pytest

from checks.bremslib_path_control_1901 import (
    EDGES_EV,
    band_means,
    coefficients,
    estimate,
    path_proxies,
    pilot_grid,
)


def test_family_proxy_keeps_zero_rows_and_sums_every_track_segment():
    segments = {
        "electron_id": [2, 0, 2],
        "L_ang": [3, 5, 7],
        "v_hat": [[1, 0, 0], [0, 0, 1], [1, 0, 0]],
    }
    path = path_proxies(segments, np.array([1, 0, 0]), 4)
    np.testing.assert_array_equal(path[:, :2], [[0, 0], [0, 0], [10, 10], [0, 0]])
    assert 0 < path[0, 2] < 5
    assert path[2, 2] == 10


def test_coefficients_fit_intercept_and_ignore_constant_proxy():
    z = np.array([[1, 1], [2, 1], [3, 1]], dtype=float)
    y = np.array([[12, 1], [14, 1], [16, 1]], dtype=float)
    np.testing.assert_array_equal(coefficients(y, z), [[2, 0], [0, 0]])


def test_estimator_uses_both_independent_populations_in_root_units():
    # Paired residuals are 1, 3, 5. Cheap corrected scores are 0, 6, 0, 6.
    fine = np.array([[3.0], [7.0], [11.0]])
    paired = np.array([[1.0], [2.0], [3.0]])
    independent = np.array([[0.0], [3.0], [0.0], [3.0]])
    mean, var_residual, var_proxy = estimate(fine, paired, independent, np.array([2.0]))
    assert mean.item() == 6.0
    assert var_residual.item() == pytest.approx(4 / 3)
    assert var_proxy.item() == 3.0
    mean, var_residual, var_proxy = estimate(fine, paired, independent, np.array([0.0]))
    assert mean.item() == 7.0
    assert var_residual.item() == pytest.approx(16 / 3)
    assert var_proxy.item() == 0.0


def test_band_means_preserve_mass_between_ordinary_grid_nodes():
    ordinary = np.array([9_000, 101_000, 2_000_000], dtype=float)
    fixed = pilot_grid()
    widths = np.diff(EDGES_EV)
    expected = np.r_[widths.sum(), widths]
    np.testing.assert_allclose(band_means(np.ones_like(ordinary), ordinary), expected, rtol=1e-14)
    np.testing.assert_allclose(band_means(np.ones_like(fixed)), expected, rtol=1e-14)
