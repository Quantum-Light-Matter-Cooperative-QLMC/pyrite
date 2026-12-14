"""Research counterexample, not a validation of a physical source."""

import numpy as np
import pytest

from checks import cxr_crossings_2078 as probe
from pyrite._backend import xp


def test_kernel_pi_has_opposite_sign_to_boundary_second_axis():
    n = probe.AXIS
    sigma = probe.lab_vector(n, [1, 0])
    field = probe.lab_vector(n, [1, 2j])
    np.testing.assert_allclose(field, sigma - 2j * np.cross(n, sigma), atol=1e-14)
    assert np.vdot(field, field).real == pytest.approx(5, abs=1e-14, rel=0)


def test_uniform_angular_intensity_integrates_to_disk_solid_angle(monkeypatch):
    monkeypatch.setattr(probe, "field", lambda rows, direction, distance: np.array([1.0]))
    radius = 2.922
    expected = 2 * np.pi * (1 - probe.DISTANCE / np.hypot(radius, probe.DISTANCE))
    assert probe.disks(None, radius, 16)[0] == pytest.approx(expected, rel=1e-12)


@pytest.mark.slow
@pytest.mark.skipif(xp is not np, reason="CPU FP64 coefficient capture")
def test_single_flight_violates_positive_fourier_bound_and_blur_fills_minimum():
    rows = probe.flight.select(probe.flight.prefix(seed=411), slice(1))
    cross, mass = probe.witness(rows)
    assert cross > mass > 0
    sharp, single, both = probe.disks(rows, 0.01, 10)
    assert 0 < sharp < single < both
