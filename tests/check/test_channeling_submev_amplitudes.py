"""Finite forward angular-amplitude controls."""

import numpy as np
import pytest

from checks.channeling_submev_amplitudes import angular_bins, angular_gain
from checks.channeling_submev_joint import joint_generator
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import tds_kernel


def test_angular_gain():
    x = np.array([-3.0, 0.0, 3.0])
    panel = np.array([0.0, 1.0]), np.array([1.0, 1.0 + 2j]), np.array([0.0, 4j])
    args = x, 0.0, 5.0
    np.testing.assert_array_equal(angular_gain(*args, 0, panel), 0)
    gain = angular_gain(*args, 0.1, panel)
    control = angular_gain(*args, 0.1, panel, scalar=True)
    # cos theta=4/5, full transfer squared=10, opposite spin axes.
    expected = (1.04 + 0.16) * (1 - np.exp(-1)) / 20
    np.testing.assert_allclose(gain.diagonal(), [expected, 0, expected], atol=1e-16)
    np.testing.assert_allclose(control.diagonal(), gain.diagonal(), atol=1e-16)
    np.testing.assert_allclose(gain[0, 2] / control[0, 2], (1.04 - 0.16) / 1.2)
    assert np.linalg.eigvalsh(gain).min() >= -1e-16
    with pytest.raises(ValueError, match="forward"):
        angular_gain(x, 4.0, 5.0, 0.1, panel)


def test_complex_gain_phase():
    args = np.array([-1.0, 2.0]), 1.0, 5.0, 0.1
    grid = np.array([0.0, 1.0])
    f = np.array([1.0, 1.0 + 3j])
    g = np.array([0.0, 2j])
    gain = angular_gain(*args, (grid, f, g))
    assert gain[0, 1].imag != 0
    np.testing.assert_allclose(gain, gain.conj().T)
    np.testing.assert_allclose(gain, angular_gain(*args, (grid, 1j * f, 1j * g)))


def test_screen_preserves_complex_gain_and_trace():
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    kernel = tds_kernel(profile, 500000, n_cells=1, max_order=1)
    # A single +g transfer has a traveling phase in the spatial gain.
    block = np.diag([0.0, 0.0, 1.0])[None]
    screen = joint_generator(kernel, [block], 4, 1, complex_gain=True)[0, 0]
    phase = np.arange(4) * np.pi / 2
    np.testing.assert_allclose(screen, np.exp(1j * (phase[:, None] - phase)) - 1, atol=1e-15)


def test_symmetric_window():
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    kernel = tds_kernel(profile, 500000, n_cells=3, max_order=2)
    panel = np.array([0.0, 1.0]), np.array([1.0, 1.0 + 2j]), np.array([0.0, 4j])
    bins = np.array(list(angular_bins(profile, kernel, panel, 4, 2, 8, scalar=False)))
    assert np.all(bins[:, 1:, -1, :] == 0)
    assert np.all(bins[:, 1:, :, -1] == 0)
    weights = np.diagonal(bins, axis1=-2, axis2=-1).real
    signed = weights.transpose(0, 2, 1).reshape(3, -1)[:, :-2]
    assert np.all(signed > 0)
    np.testing.assert_allclose(signed, signed[:, ::-1], rtol=1e-12)
