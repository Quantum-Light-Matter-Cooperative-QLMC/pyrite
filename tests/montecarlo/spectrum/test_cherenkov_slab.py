"""Limits and published comparisons for the local first-pass cone operator."""

from dataclasses import replace

import numpy as np
import pytest

from pyrite._planar_geometry import PlanarPose
from pyrite.materials.crystal import HC_EV_ANG
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from pyrite.montecarlo.spectrum._cherenkov_slab import (
    _downstream_rectangle_hits,
    _first_pass_cone,
    _vacuum_ray,
)
from pyrite.montecarlo.spectrum.cherenkov import ChargedPassage, frank_tamm_yield

BAND = (1.4, 3.2)


def _medium(n, kappa=0):
    base = fused_silica_cherenkov_medium(BAND)
    response = replace(
        base.response,
        medium="synthetic nondispersive reference",
        segments=((np.array(BAND), np.full(2, complex(n, kappa) ** 2)),),
        sample_state="synthetic test response",
    )
    return replace(base, response=response)


def _trace(n=1.5, kappa=0, **overrides):
    inputs = {
        "size_mm": (10.0, 10.0, 1.0),
        "point_mm": np.array([0.0, 0.0, 0.3]),
        "velocity_direction": np.array([0.0, 0.0, 1.0]),
        "beta": 0.8,
        "energy_eV": 2.0,
        "azimuth_rad": np.arange(32) * (2 * np.pi / 32),
    }
    inputs.update(overrides)
    return _first_pass_cone(_medium(n, kappa), **inputs)


@pytest.mark.parametrize("downstream", [True, False])
def test_lossy_normal_track_first_pass_ledger_and_refracted_polarization(downstream):
    normal_sign = 1 if downstream else -1
    rays = _trace(kappa=1e-5, velocity_direction=np.array([0.0, 0.0, normal_sign]))
    ci = 1 / (0.8 * 1.5)
    st = 1.5 * np.sqrt(1 - ci**2)
    ct = np.sqrt(1 - st**2)
    path_mm = (0.7 if downstream else 0.3) / ci
    # The synthetic medium is still weak loss, but the path is many wavelengths.
    wavelength_mm = HC_EV_ANG / 2.0 * 1e-7
    survival = np.exp(-4 * np.pi * 1e-5 * path_mm / wavelength_mm)
    rp = (ci - 1.5 * ct) / (ci + 1.5 * ct)
    assert rays.downstream is downstream
    np.testing.assert_allclose(rays.face_mm[:, 2], 1 if downstream else 0)
    np.testing.assert_allclose(rays.vacuum_direction[:, 2], normal_sign * ct)
    np.testing.assert_allclose(rays.absorbed, 1 - survival, atol=1e-15)
    np.testing.assert_allclose(rays.retained, survival * rp**2, atol=1e-15)
    np.testing.assert_allclose(rays.escaped, survival * (1 - rp**2), atol=1e-15)
    np.testing.assert_allclose(rays.absorbed + rays.retained + rays.escaped, 1, atol=1e-15)
    np.testing.assert_allclose(
        np.sum(rays.vacuum_direction * rays.vacuum_amplitude, axis=1), 0, atol=1e-15
    )


def test_fresnel_normal_and_brewster_incidence_resolve_p_and_s():
    theta = np.arctan(1 / 1.5)
    directions = np.array([[0, 0, 1], [np.sin(theta), 0, np.cos(theta)]])
    s = np.tile([0, 1, 0], (2, 1))
    p = np.cross(directions, s)
    _, s_amp = _vacuum_ray(directions, s, 1.5)
    _, p_amp = _vacuum_ray(directions, p, 1.5)
    np.testing.assert_allclose(np.sum(s_amp**2, axis=1), [0.96, 1 - (5 / 13) ** 2])
    np.testing.assert_allclose(np.sum(p_amp**2, axis=1), [0.96, 1.0])


@pytest.mark.parametrize("beta", [1 / np.sqrt(1.5**2 - 1), 0.95])
def test_critical_and_total_internal_reflection_remain_retained(beta):
    rays = _trace(beta=beta)
    np.testing.assert_array_equal(rays.escaped, 0.0)
    np.testing.assert_array_equal(rays.absorbed, 0.0)
    np.testing.assert_array_equal(rays.vacuum_direction, 0.0)
    np.testing.assert_array_equal(rays.retained, 1.0)


def test_full_cone_geometry_refuses_unsampled_sidewall_and_grazing():
    with pytest.raises(ValueError, match="sidewall"):
        _trace(size_mm=(10, 0.7, 1), azimuth_rad=np.array([np.pi / 2]))
    with pytest.raises(ValueError, match="grazes"):
        _trace(velocity_direction=np.array([1.0, 0.0, 0.0]), azimuth_rad=np.array([0.0]))


def test_invalid_band_threshold_and_overlapping_aperture_refused():
    with pytest.raises(ValueError, match="photon band"):
        _trace(energy_eV=3.5)
    with pytest.raises(ValueError, match="above-threshold"):
        _trace(beta=0.5)
    with pytest.raises(ValueError, match="wholly beyond"):
        _downstream_rectangle_hits(_trace(), PlanarPose((0.0, 0.0, 0.9)), (2.0, 2.0), exit_z_mm=1.0)


def test_finite_strip_azimuth_measure_and_tilted_aperture():
    count = 2**14
    rays = _trace(azimuth_rad=(np.arange(count) + 0.5) * (2 * np.pi / count))
    ci = 1 / (0.8 * 1.5)
    si = np.sqrt(1 - ci**2)
    st = 1.5 * si
    ring_radius = 0.7 * si / ci + st / np.sqrt(1 - st**2)
    pose = PlanarPose((0.0, 0.0, 2.0))
    hits = _downstream_rectangle_hits(rays, pose, (ring_radius, 3 * ring_radius), exit_z_mm=1.0)
    # |cos(phi)| <= 1/2 covers one third of the circle.
    assert hits.mean() == pytest.approx(1 / 3, abs=4 / count)
    assert np.mean(rays.escaped * hits) == pytest.approx(rays.escaped[0] / 3, abs=4 / count)

    tilted = PlanarPose((ring_radius, 0, 2), normal=(0.6, 0, 0.8), x_axis=(0.8, 0, -0.6))
    hits = _downstream_rectangle_hits(rays, tilted, (0.1, 0.1), exit_z_mm=1.0)
    assert hits.any()
    assert np.all(rays.vacuum_direction[hits, 0] / st > 0.99)
    upstream = _trace(velocity_direction=np.array([0.0, 0.0, -1.0]))
    assert not _downstream_rectangle_hits(upstream, pose, (100.0, 100.0), exit_z_mm=1.0).any()


@pytest.mark.parametrize(
    ("n", "tilt_deg", "reference", "relative_difference"),
    [(1.05, 0.0, 5.66, -0.0076), (1.76, 24.25, 5.42, 0.0820)],
)
def test_potylitsyn_finite_slab_forward_hemisphere(n, tilt_deg, reference, relative_difference):
    """Published polarization-current results, Fig. 4 and Fig. 8, 400–850 nm.

    DOI 10.61011/EOS.2024.02.58444.5385-23. Uses the paper's scalar,
    nondispersive approximations, gamma=50 and 1 mm normal thickness.
    Comparison integrates the forward escape from the slab before a detector.
    """
    tilt = np.deg2rad(tilt_deg)
    beta = np.sqrt(1 - 50.0**-2)
    energy = HC_EV_ANG / np.array([8500.0, 4000.0])
    azimuth = (np.arange(2**15) + 0.5) * (2 * np.pi / 2**15)
    # Translation of the emission point changes no escape weight in these
    # lossless, wide-slab cases. The charged path length still accounts for tilt.
    rays = _trace(
        n=n,
        size_mm=(100.0, 100.0, 1.0),
        beta=beta,
        velocity_direction=np.array([np.sin(tilt), 0, np.cos(tilt)]),
        azimuth_rad=azimuth,
    )
    source = frank_tamm_yield(
        ChargedPassage(beta, path_length_m=0.001 / np.cos(tilt)), energy, _medium(n).response
    )
    escaped = np.trapezoid(source.photons_per_eV(), energy) * rays.escaped.mean()
    assert rays.downstream
    # Pin the comparison including the *unresolved* inclined-case discrepancy.
    # Agreement for a broad normal cone cannot establish oblique validity.
    assert escaped / reference - 1 == pytest.approx(relative_difference, abs=0.001)


def test_potylitsyn_inclined_thick_limit_polarizations():
    """Inspect the discrepancy in the printed Eqs. (7) and (8) at phase match."""
    n, beta, tilt = 1.76, np.sqrt(1 - 50.0**-2), np.deg2rad(24.25)
    alpha = 1 / 137.035999084
    epsilon = n**2
    sin_tilt, cos_tilt = np.sin(tilt), np.cos(tilt)
    cone_angle = np.arccos(1 / (beta * n))
    count = 2**15
    azimuth = (np.arange(count) + 0.5) * 2 * np.pi / count
    sin_c, cos_c = np.sin(cone_angle), np.cos(cone_angle)
    nx = n * sin_c * np.cos(azimuth)
    ny = n * (sin_tilt * cos_c + cos_tilt * sin_c * np.sin(azimuth))
    z = n * (cos_tilt * cos_c - sin_tilt * sin_c * np.sin(azimuth))
    external = nx**2 + ny**2 < 1
    nx, ny, z = nx[external], ny[external], z[external]
    transverse = np.hypot(nx, ny)
    nz = np.sqrt(1 - transverse**2)
    by, bz = beta * sin_tilt, beta * cos_tilt
    common = (nz * (epsilon - 1) / (epsilon * ((1 - by * ny) ** 2 - (bz * nz) ** 2))) ** 2
    p = (epsilon / (z + epsilon * nz)) * (
        (bz**2 + by * ny + bz * z - 1) * transverse - by * bz * z * ny / transverse
    )
    s = (by * bz) ** 2 * (nx / transverse) ** 2 / (n * (z + nz))
    # dOmega_out/dOmega_in = n*Z/nz; sinc-squared contributes cos(tilt)/n
    # after conversion to the wavelength integral and one residual power of L.
    scale = 4 * alpha * 1000 * (1 / 0.4 - 1 / 0.85) * (2 * np.pi / count)
    measure = scale * common * z * cos_tilt / nz

    rays = _trace(
        n=n,
        beta=beta,
        azimuth_rad=azimuth,
        size_mm=(100.0, 100.0, 1.0),
        velocity_direction=np.array([0.0, sin_tilt, cos_tilt]),
    )
    vx, vy = rays.vacuum_direction[:, :2].T
    norm = np.hypot(vx, vy)
    s_out = np.column_stack((-vy, vx, np.zeros_like(vx))) / np.where(norm > 0, norm, 1)[:, None]
    ray_s = np.sum(rays.vacuum_amplitude * s_out, axis=1) ** 2
    band_yield = 2 * np.pi * alpha * 1000 / cos_tilt * (1 / 0.4 - 1 / 0.85) * sin_c**2
    assert (rays.escaped - ray_s).mean() * band_yield == pytest.approx(np.sum(p**2 * measure))
    assert ray_s.mean() * band_yield == pytest.approx(0.110, abs=0.001)
    assert np.sum(s**2 * measure) == pytest.approx(0.000113, abs=1e-6)


def _potylitsyn_normal_annulus(n, beta, thickness_um, wavelength_um, half_span_rad):
    """Eq. (7) at normal incidence over an annular far-field aperture.

    All wavelengths and thicknesses use micrometres. The first sinc argument
    uses Z (Eq. 10 and the psi=0 specialization Eq. 13), correcting the L
    printed there in Eq. 7. Eq. 8 vanishes at normal incidence.
    """
    epsilon = n**2
    peak = np.arcsin(np.sqrt(epsilon - beta**-2))
    theta = peak + np.linspace(-half_span_rad, half_span_rad, 20_001)
    si, co = np.sin(theta), np.cos(theta)
    z = np.sqrt(epsilon - si**2)
    alpha = 1 / 137.035999084
    field = (
        co
        / (1 - beta**2 * co**2)
        * ((epsilon - 1) / (z + epsilon * co))
        * (beta**2 + beta * z - 1)
        * si
        * np.sinc(thickness_um / wavelength_um * (1 / beta - z))
    )
    density = 4 * alpha * thickness_um**2 / wavelength_um**3 * field**2
    return np.trapezoid(density * 2 * np.pi * si, theta)


@pytest.mark.parametrize(
    ("thickness_um", "half_span_rad", "relative_difference"),
    [
        (20.0, 0.03, 0.8163),
        (100.0, 0.03, 0.07157),
        (1000.0, 0.03, 0.00656),
        (1000.0, 0.002, 0.1076),
        (1000.0, 0.0001, 8.938),
    ],
)
def test_local_source_difference_from_finite_track_in_matched_annulus(
    thickness_um, half_span_rad, relative_difference
):
    n, beta, wavelength_um = 1.05, np.sqrt(1 - 50.0**-2), 0.6
    energy = HC_EV_ANG / (wavelength_um * 1e4)
    rays = _trace(
        n=n,
        beta=beta,
        energy_eV=energy,
        size_mm=(10.0, 10.0, thickness_um / 1e3),
        point_mm=np.array([0.0, 0.0, thickness_um / 2e3]),
    )
    theta = np.arccos(rays.vacuum_direction[:, 2])
    peak = np.arcsin(np.sqrt(n**2 - beta**-2))
    collected_fraction = np.mean(rays.escaped * (np.abs(theta - peak) <= half_span_rad))
    source = frank_tamm_yield(
        ChargedPassage(beta, path_length_m=thickness_um * 1e-6),
        np.array([energy]),
        _medium(n).response,
    )
    # Convert density per eV to density per micrometre of vacuum wavelength.
    local = source.photons_per_eV()[0] * energy / wavelength_um * collected_fraction
    field = _potylitsyn_normal_annulus(n, beta, thickness_um, wavelength_um, half_span_rad)
    assert local / field - 1 == pytest.approx(relative_difference, abs=0.001)
