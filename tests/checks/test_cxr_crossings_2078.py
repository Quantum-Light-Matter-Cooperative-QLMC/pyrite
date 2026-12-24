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


@pytest.mark.parametrize("angle", [119, 165])
def test_matched_disk_uses_lab_axis_slant_distance_and_one_solid_angle(monkeypatch, angle):
    theta = np.deg2rad(angle)
    axis = np.array([np.sin(theta), 0, np.cos(theta)])
    radius, distance = 2.922, 20.0

    def field_pair(rows, direction, length, rule):
        mu = direction @ axis
        assert length * mu == pytest.approx(distance * 1e7)
        assert np.linalg.norm(direction) == pytest.approx(1)
        return 1.0, np.array([1j * np.sqrt(mu), 0, 0])

    monkeypatch.setattr(probe, "matched_field", field_pair)
    result = probe.matched_disk(None, angle, radius, 3, 64)
    edge = distance / np.hypot(distance, radius)
    np.testing.assert_allclose(result, [2 * np.pi * (1 - edge), np.pi * (1 - edge**2)], rtol=1e-13)


@pytest.mark.slow
@pytest.mark.skipif(xp is not np, reason="CPU FP64 coefficient capture")
def test_matched_disk_agrees_with_screen_quadrature_and_approaches_plane_limit():
    rows = probe.flight.select(probe.flight.prefix(seed=411), slice(1))
    near = probe.matched_disk(rows, 119, 0.01, 4, 64)
    far = probe.matched_disk(rows, 119, 0.1, 4, 64, distance=200)
    screen = probe.disks(rows, 0.01, 10)[0]
    assert near[1] == pytest.approx(screen, rel=1e-6, abs=0)
    assert near[0] == pytest.approx(far[0], rel=1e-10, abs=0)
    assert abs(far[1] - far[0]) < abs(near[1] - near[0])


def test_local_direction_replaces_plane_phase_once(monkeypatch):
    # Constant vector envelope. Both directions must give the same spherical field.
    rows = dict(
        r_mid=np.array([[120.0, -30.0, 40.0]]),
        v_hat=np.array([[0.0, 1.0, 0.0]]),
        L_ang=np.array([80.0]),
    )
    rule = np.polynomial.legendre.leggauss(16)
    r = rows["r_mid"][0] + np.outer(rule[0], [0.0, 40.0, 0.0])
    distance = 500.0
    point = distance * probe.AXIS @ probe.ROTATION
    rays = point - r
    lengths = np.linalg.norm(rays, axis=1)
    seen = []

    def samples(rows, direction, rule):
        seen.append(direction @ probe.ROTATION)
        phase = np.exp(-1j * probe.K * (r @ seen[-1]))
        return 0.0, phase[:, None] * np.array([1.0, 2j, 0.0])

    monkeypatch.setattr(probe, "plane_samples", samples)
    result = probe.local_field(rows, probe.AXIS, distance, rule)
    np.testing.assert_allclose(seen, rays / lengths[:, None], atol=1e-14)
    expected = rule[1] @ (distance / lengths * np.exp(1j * probe.K * (lengths - distance))) / 2
    np.testing.assert_allclose(result, expected * np.array([1.0, 2j, 0.0]), atol=1e-13)
