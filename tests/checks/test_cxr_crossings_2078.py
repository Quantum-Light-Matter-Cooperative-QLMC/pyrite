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


def test_shifted_disk_integrates_anisotropic_quadratic(monkeypatch):
    # Each coordinate has variance R²/4 in a uniform disk.
    monkeypatch.setattr(probe, "density", lambda rows, x, y: 2 + x + 3 * y**2)
    offsets = np.array([[0, 0], [-0.5, 0], [0.3, -0.4], [0.0, 0.5]])
    radius = 0.2
    counts = probe.shifted_disks(None, radius, 6, offsets)
    expected = np.pi * radius**2 * (2 + offsets[:, 0] + 3 * (offsets[:, 1] ** 2 + radius**2 / 4))
    np.testing.assert_allclose(counts, expected, rtol=1e-13)


def test_one_percent_mixture_threshold():
    # A shift that triples counts requires a 0.5% mixture. Losses count too.
    assert probe.mixture_threshold(2, [6, 1]) == pytest.approx(0.005)
    assert probe.mixture_threshold(2, [0, 3]) == pytest.approx(0.01)
    assert probe.mixture_threshold(2, [2, 2.01]) is None
    with pytest.raises(ValueError, match="positive center"):
        probe.mixture_threshold(0, [1])
    with pytest.raises(ValueError, match="positive center"):
        probe.mixture_threshold(1, [-1])


def test_sightlines_keep_line_selection_and_average_only_window(monkeypatch):
    def spectrum(rows, energies, **kwargs):
        assert energies[0] == 250 and energies[-1] == 1500
        return 1 + (energies - probe.ENERGY) ** 2

    monkeypatch.setattr(probe.flight, "mc_cxr_spectrum", spectrum)
    # Four midpoints at +/- 1/8 and +/- 3/8 eV.
    values = probe.sightlines(None, 4)
    np.testing.assert_allclose(values, [[1, 1 + 5 / 64]] * 3)
