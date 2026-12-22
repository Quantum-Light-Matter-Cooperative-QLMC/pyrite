"""Symmetric Bragg real-photon rocking integrals."""

import numpy as np
import pytest

from pyrite.materials.strain import QuasiStaticDistribution
from pyrite.montecarlo.spectrum.diffracted_brem import integrated_dbr_yield
from pyrite.montecarlo.spectrum.dtr_two_beam import integrated_dtr_yield
from pyrite.montecarlo.spectrum.extinction import BraggSlab, _area

SLAB = BraggSlab(4, 1, 1e-5, np.inf)


def test_identity():
    value = np.nextafter(1.0, 2.0)
    assert integrated_dtr_yield(value, SLAB, tilt=QuasiStaticDistribution()) == value
    assert integrated_dbr_yield(value, SLAB, [1, 2]) == value


def test_perfect():
    # Lossless symmetric Bragg slab. Compare with the
    # closed-form Darwin slab reflectivity on an independent fine mesh.
    y = np.linspace(0, 500, 100001)
    q = np.sqrt(1 - y**2 + 0j)
    b = 2 * np.sinc(2j * q / np.pi)
    ref = 2 * np.trapezoid(abs(b) ** 2 / (1 + abs(b) ** 2), y)
    assert _area(SLAB, 0, None, 1) == pytest.approx(ref, rel=0.01)


def test_kinematic_limit():
    # Large sweep, stationary-phase optical depth pi*T/sweep ~ 0.03.
    tilt = 100 * SLAB.darwin_width_rad
    assert _area(SLAB, tilt, None, 1) == pytest.approx(2 * np.pi, rel=0.04)
    assert _area(SLAB, tilt, np.ones(1), 1) == pytest.approx(np.pi, rel=0.05)


@pytest.mark.parametrize("weights", [None, [], [-1, 2], [np.nan], [0.0]])
def test_invalid_depth_weights(weights):
    with pytest.raises(ValueError, match="depth"):
        integrated_dbr_yield(1.0, SLAB, weights)


def test_frozen_sweep():
    # Si(111) at 8 keV. Compare with doubled mesh, tails and angular order.
    slab = BraggSlab(2.92, 0.73, 35e-6, 69 * 6199.21 / 8000 / 3.136)
    drive = QuasiStaticDistribution(amplitude=100e-6)
    assert integrated_dtr_yield(1.0, slab, tilt=drive) == pytest.approx(1.18365, rel=0.005)
    assert integrated_dbr_yield(1.0, slab, [1], tilt=drive) == pytest.approx(1.20265, rel=0.005)


def test_depth_and_rotation_symmetry():
    def gain(angle, weights):
        return integrated_dbr_yield(1.0, SLAB, weights, tilt=QuasiStaticDistribution(offset=angle))

    assert gain(3e-5, [1, 0]) == gain(-3e-5, [2, 0])
    assert gain(3e-5, [1, 0]) != pytest.approx(gain(3e-5, [0, 1]))
