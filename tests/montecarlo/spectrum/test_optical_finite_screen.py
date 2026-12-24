"""Reference and refusal checks of normal-incidence PEC finite TR / aperture DR (#616)."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.optical_finite_screen import (
    _E_CHARGE_C,
    PECCircularScreen,
    ScreenSpectralField,
    circular_pec_transition_field,
    far_field_photons_per_eV_sr,
    ginzburg_frank_photons_per_eV_sr,
    hemisphere_energy_per_eV,
    observe_screen_green,
    propagate_screen_field,
    spectral_energy_per_eV,
)

_RADII = "screen radii require 0 <= inner_radius_m <= outer_radius_m"
_BACKWARD = r"PEC backward emission requires beta_z < 0 and \|beta_xyz\| < 1"
_CHARGE = "charge_c must be one elementary charge"


def _source(*, hole=0, outer=4e-6, time=0.0, charge=-1.602176634e-19, n=256):
    screen = PECCircularScreen(outer, hole, beta_z=-0.95, arrival_time_s=time, charge_c=charge)
    return circular_pec_transition_field(
        1.0, screen, nx=n, ny=n, dx_m=12.8e-6 / n, dy_m=12.8e-6 / n
    )


def test_zero_screen_is_zero_in_field_angular_yield_and_energy():
    f = _source(outer=0)
    assert not np.any(f.electric_xy_v_s_m)
    assert spectral_energy_per_eV(f) == 0
    theta, phi, density = far_field_photons_per_eV_sr(f)
    assert not np.any(density)
    assert theta.shape == phi.shape == density.shape == (256, 256)


def test_large_disc_matches_ginzburg_frank_absolute_angular_yield():
    # Independently normalized electromagnetic limit: this comparison checks
    # the factors 2*pi, Z0, hbar and photon energy, not just the angular shape.
    f = _source(n=512)
    theta, _, density = far_field_photons_per_eV_sr(f)
    useful = np.isfinite(theta) & (theta > 0.2) & (theta < 0.9)
    analytic = ginzburg_frank_photons_per_eV_sr(1.0, theta[useful], 0.95)
    assert useful.sum() > 50
    np.testing.assert_allclose(density[useful], analytic, rtol=0.012)
    assert np.all(density >= 0)


def test_aperture_dr_without_crossing_has_nonzero_but_suppressed_emission():
    disc = _source(hole=0)
    aperture = _source(hole=0.5e-6)
    remote_aperture = _source(hole=2e-6)
    disc_energy = spectral_energy_per_eV(disc)
    assert disc_energy > 0
    assert 0 < spectral_energy_per_eV(aperture) < disc_energy
    assert 0 < spectral_energy_per_eV(remote_aperture) < 0.01 * disc_energy
    assert not np.any(aperture.electric_xy_v_s_m[:, 123:133, 123:133])


def test_charge_sign_and_arrival_phase_are_linear_fields_quadratic_yields():
    base = _source()
    opposite = _source(charge=1.602176634e-19)
    np.testing.assert_allclose(opposite.electric_xy_v_s_m, -base.electric_xy_v_s_m, rtol=2e-14)
    shifted_time = _source(time=1.0e-16)
    factor = np.exp(1j * (1.0 / 6.582119569e-16) * 1e-16)
    np.testing.assert_allclose(
        shifted_time.electric_xy_v_s_m, base.electric_xy_v_s_m * factor, rtol=2e-14
    )
    np.testing.assert_allclose(
        spectral_energy_per_eV(base), spectral_energy_per_eV(opposite), rtol=1e-14
    )


def test_finite_distance_propagation_composes_and_conserves_outgoing_energy():
    f = _source()
    before = spectral_energy_per_eV(f)
    first = propagate_screen_field(f, 1e-6)
    later = propagate_screen_field(first, 2e-6)
    direct = propagate_screen_field(f, 3e-6)
    np.testing.assert_allclose(
        later.electric_xy_v_s_m, direct.electric_xy_v_s_m, rtol=1e-12, atol=1e-25
    )
    np.testing.assert_allclose(spectral_energy_per_eV(later), before, rtol=1e-12)
    assert later.z_m == pytest.approx(3e-6)
    assert np.any(np.abs(later.electric_xy_v_s_m - f.electric_xy_v_s_m) > 0)
    assert not f.electric_xy_v_s_m.flags.writeable


def test_far_field_solid_angle_quadrature_matches_spectral_energy():
    f = _source()
    theta, _, dN_dE_dOmega = far_field_photons_per_eV_sr(f)
    k0 = 1.0 / 1.973269804593025e-7
    dkx = 2 * np.pi / (256 * f.dx_m)
    dky = 2 * np.pi / (256 * f.dy_m)
    keep = np.isfinite(theta)
    # dOmega = dkx*dky / (k0^2*cos(theta)); photon->joule uses E*e.
    dOmega = dkx * dky / (k0**2 * np.cos(theta[keep]))
    flux = np.sum(dN_dE_dOmega[keep] * dOmega) * 1.602176634e-19
    np.testing.assert_allclose(flux, spectral_energy_per_eV(f), rtol=1e-13)


def test_mesh_refinement_and_aperture_radius_limits():
    coarse = _source(n=256)
    fine = _source(n=512)
    # At fixed FFT window, the normal-emission energy converges with 2x
    # pixel resolution despite the integrable 1/r source singularity.
    assert abs(spectral_energy_per_eV(coarse) / spectral_energy_per_eV(fine) - 1) < 0.01
    assert spectral_energy_per_eV(_source(hole=4e-6)) == 0


@pytest.mark.parametrize(
    "screen,message",
    [
        (dict(outer_radius_m=-1), _RADII),
        (dict(outer_radius_m=2e-6, inner_radius_m=3e-6), _RADII),
        (dict(outer_radius_m=1e-6, beta_z=0), _BACKWARD),
        (dict(outer_radius_m=1e-6, beta_z=1), _BACKWARD),
        (dict(outer_radius_m=1e-6, charge_c=0), _CHARGE),
        (dict(outer_radius_m=1e-6, charge_c=-2 * 1.602176634e-19), _CHARGE),
        (dict(outer_radius_m=1e-6, beta_z=0.8), _BACKWARD),
        (
            dict(outer_radius_m=2e-6, inner_radius_m=1e-6, electron_x_m=1.2e-6),
            "electron must pass strictly inside the hole",
        ),
    ],
)
def test_refuse_invalid_screen(screen, message):
    with pytest.raises(ValueError, match=message):
        PECCircularScreen(**screen)


def test_refuse_unresolved_and_wrong_units():
    screen = PECCircularScreen(1e-6)
    with pytest.raises(ValueError, match="window"):
        circular_pec_transition_field(1.0, screen, nx=32, ny=32, dx_m=40e-9, dy_m=40e-9)
    with pytest.raises(ValueError, match="nx and ny"):
        circular_pec_transition_field(1.0, screen, nx=33, ny=32, dx_m=0.2e-6, dy_m=0.2e-6)
    with pytest.raises(ValueError, match="electron intercept"):
        circular_pec_transition_field(
            1.0,
            PECCircularScreen(2e-6, electron_x_m=0.5e-6, electron_y_m=0.5e-6),
            nx=32,
            ny=32,
            dx_m=1e-6,
            dy_m=1e-6,
        )
    with pytest.raises(ValueError, match="distance_m"):
        propagate_screen_field(_source(), -1)
    with pytest.raises(ValueError, match="complex"):
        ScreenSpectralField(1.0, 1e-6, 1e-6, np.ones((2, 16, 16)))


def test_direct_green_finite_distance_agrees_with_fft_wavefront():
    # Independent numerical representations of Maxwell's outgoing field:
    # direct retarded Green curl vs periodic angular-spectrum FFT. The finite
    # source is kept well inside the FFT cell to bound periodic-image error.
    screen = PECCircularScreen(outer_radius_m=2e-6, beta_z=-0.95)
    f = circular_pec_transition_field(1.0, screen, nx=256, ny=256, dx_m=25e-9, dy_m=25e-9)
    ix, iy, distance = 135, 128, 0.2e-6
    x = (ix - 127.5) * f.dx_m
    y = (iy - 127.5) * f.dy_m
    green = observe_screen_green(f, np.array([[x, y, distance]]))[0]
    fft = propagate_screen_field(f, distance).electric_xy_v_s_m[:, iy, ix]
    np.testing.assert_allclose(green[:2], fft, rtol=0.012)
    # It is a genuinely vector field, not two independent scalar rays.
    assert np.abs(green[2]) > 0


def test_30kev_nonrelativistic_limit_ginzburg_frank():
    beta = np.sqrt(1 - (511.0 / 541.0) ** 2)
    f = circular_pec_transition_field(
        1.0,
        PECCircularScreen(outer_radius_m=2.5e-6, beta_z=-beta),
        nx=512,
        ny=512,
        dx_m=15e-9,
        dy_m=15e-9,
    )
    theta, _, density = far_field_photons_per_eV_sr(f)
    keep = np.isfinite(theta) & (theta > 0.25) & (theta < 0.9)
    gf = ginzburg_frank_photons_per_eV_sr(1.0, theta[keep], beta)
    assert keep.sum() > 40
    np.testing.assert_allclose(density[keep], gf, rtol=0.015)


def test_green_refuses_upstream_or_malformed_points():
    f = _source()
    with pytest.raises(ValueError, match="downstream"):
        observe_screen_green(f, [[0, 0, 0]])
    with pytest.raises(ValueError, match="array"):
        observe_screen_green(f, [0, 0, 1e-6])
    with pytest.raises(ValueError, match="max_interactions"):
        observe_screen_green(f, [[0, 0, 1e-6]], max_interactions=0)


def test_hemisphere_quadrature_is_window_independent_and_reaches_ginzburg_frank():
    small = PECCircularScreen(outer_radius_m=2e-6)
    grids = [
        circular_pec_transition_field(1.0, small, nx=n, ny=n, dx_m=0.2e-6, dy_m=0.2e-6)
        for n in (32, 64, 128)
    ]
    quad = [hemisphere_energy_per_eV(f) for f in grids]
    fft = [spectral_energy_per_eV(f) for f in grids]
    np.testing.assert_allclose(quad, quad[0], rtol=1e-12)
    # The k-grid Riemann sum is biased by the light-circle 1/kz singularity.
    assert max(fft) / min(fft) - 1 > 0.05
    # Large disc -> infinite-PEC Ginzburg--Frank hemisphere yield (beta=0.95).
    t, w = np.polynomial.legendre.leggauss(400)
    u = (t + 1) / 2
    gf = np.pi * np.sum(w * ginzburg_frank_photons_per_eV_sr(1.0, np.arccos(u), 0.95))
    big = circular_pec_transition_field(
        1.0, PECCircularScreen(outer_radius_m=5e-6), nx=108, ny=108, dx_m=0.1e-6, dy_m=0.1e-6
    )
    photons = hemisphere_energy_per_eV(big) / (1.0 * _E_CHARGE_C)
    assert photons == pytest.approx(gf, rel=1e-4)
    with pytest.raises(ValueError, match="compact"):
        hemisphere_energy_per_eV(propagate_screen_field(grids[0], 1e-6))


@pytest.mark.parametrize("offset", [(0.49, 0.51), (0.13, -0.34), (0.5, 0.5)])
@pytest.mark.parametrize("tilt", [0.0, 0.025])
def test_subpixel_green_matches_translated_fine_disc(offset, tilt):
    # At 30 keV, 1 eV the transverse decay length is 69 nm. Moving the
    # 2 um rim by < 0.1 um is negligible. Translate the observation points
    # instead, keeping the fine reference symmetric about the trajectory.
    h = 1e-7
    x, y = np.multiply(offset, h)
    points = np.array([[0, 0, 5], [3, -2, 5], [-4, 5, 6]]) * h
    centered = PECCircularScreen(2e-6, beta_z=-0.328, beta_x=tilt)
    fine = circular_pec_transition_field(1.0, centered, nx=512, ny=512, dx_m=h / 10, dy_m=h / 10)
    reference = observe_screen_green(fine, points - [x, y, 0])
    screen = PECCircularScreen(2e-6, electron_x_m=x, electron_y_m=y, beta_z=-0.328, beta_x=tilt)
    field = circular_pec_transition_field(
        1.0, screen, nx=64, ny=64, dx_m=h, dy_m=h, subpixel_core=True
    )
    observed = observe_screen_green(field, points)
    # Budget 1% of peak complex amplitude for the mesh at z >= 5 pitches.
    assert np.max(abs(observed - reference)) < 0.01 * np.max(abs(reference))


@pytest.mark.parametrize(
    ("options", "dy", "message"),
    [
        (dict(inner_radius_m=1e-6), 1e-7, "metal intercept"),
        (dict(electron_x_m=1.2e-6), 1e-7, "nine pixels"),
        (dict(beta_x=0.1), 1e-7, "transverse speed"),
        (dict(beta_z=-0.1), 1e-7, "decay length"),
        ({}, 1.1e-7, "square pixels"),
    ],
)
def test_subpixel_refuses_unresolved_geometry(options, dy, message):
    with pytest.raises(ValueError, match=message):
        circular_pec_transition_field(
            1.0,
            PECCircularScreen(2e-6, **options),
            nx=64,
            ny=64,
            dx_m=1e-7,
            dy_m=dy,
            subpixel_core=True,
        )
