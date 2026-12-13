"""Finite-track Maxwell reference for the slab scorer, independent of its rays.

Chi et al., Light Sci. Appl. 14, 111 (2025), DOI 10.1038/s41377-024-01712-x,
Eq. (2): overlap the charge current with a reciprocal plane wave. Solve
the two interfaces with tangential E/H continuity, then integrate the
straight passage in the three regions analytically. All lengths in mm.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyrite._planar_geometry import PlanarPose
from pyrite.materials.crystal import HC_EV_ANG
from pyrite.montecarlo.spectrum._cherenkov_slab import _downstream_rectangle_hits
from pyrite.montecarlo.spectrum.cherenkov import ChargedPassage, frank_tamm_yield
from pyrite.montecarlo.spectrum.transition_radiation import planar_transition_radiation
from tests.montecarlo.spectrum.test_cherenkov_slab import _medium, _trace

_ALPHA = 1 / 137.035999084


def _integrated_wave(phase: np.ndarray, thickness_mm: float) -> np.ndarray:
    """Integral of exp(i*phase*z/thickness) for 0 <= z <= thickness."""
    exponent = 1j * phase
    return thickness_mm * np.where(
        exponent == 0, 1, np.expm1(exponent) / np.where(exponent == 0, 1, exponent)
    )


def _slab_photon_density(
    nx: np.ndarray,
    ny: np.ndarray,
    *,
    index: complex,
    beta: float,
    tilt: float,
    thickness_mm: float,
    energy_eV: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct interior term and complete crossing, both [photons/eV/sr], s then p."""
    rho = np.hypot(nx, ny)
    vacuum_z = np.sqrt((1 - rho) * (1 + rho))
    film_z = np.sqrt(index**2 - rho**2 + 0j)
    ux, uz = np.sin(tilt), np.cos(tilt)
    hx = np.divide(nx, rho, out=np.ones_like(rho), where=rho != 0)
    hy = np.divide(ny, rho, out=np.zeros_like(rho), where=rho != 0)
    k = 2 * np.pi * energy_eV / (HC_EV_ANG * 1e-7)
    phase_z = (1 / beta - nx * ux) / uz

    # Wave admittance for tangential electric amplitude, in vacuum units.
    y0 = np.stack((vacuum_z, 1 / vacuum_z), axis=-1)
    y1 = np.stack((film_z, index**2 / film_z), axis=-1)
    internal_r = (y1 - y0) / (y1 + y0)
    enter, leave = 1 - internal_r, 1 + internal_r
    transit = np.exp(1j * k * film_z * thickness_mm)[..., None]
    cavity = 1 - (internal_r * transit) ** 2
    reflected = -internal_r + enter * leave * internal_r * transit**2 / cavity
    transmitted = enter * leave * transit / cavity

    # Track velocity projected on a unit tangential-E mode traveling toward
    # (-) or away from (+) the entrance in the reciprocal experiment.
    transverse = np.stack((-ux * hy, ux * hx), axis=-1)
    film_longitudinal = np.stack((np.zeros_like(rho), uz * rho / film_z), axis=-1)
    vacuum_longitudinal = np.stack((np.zeros_like(rho), uz * rho / vacuum_z), axis=-1)
    incident_e = np.stack((np.ones_like(rho), vacuum_z), axis=-1)

    direct_track = _integrated_wave(k * (film_z - phase_z) * thickness_mm, thickness_mm)
    direct = enter * (transverse - film_longitudinal) * direct_track[..., None]
    reflected_track = _integrated_wave(k * (film_z + phase_z) * thickness_mm, thickness_mm)
    entrance_phase = np.exp(1j * k * (film_z - phase_z) * thickness_mm)[..., None]
    once_reflected = (
        enter
        * internal_r
        * (transverse + film_longitudinal)
        * entrance_phase
        * reflected_track[..., None]
    )
    # Vacuum tracks are integrated with adiabatic convergence on each side.
    upstream_integral = np.exp(-1j * k * phase_z * thickness_mm) / (1j * k * (phase_z - vacuum_z))
    downstream_in = -1 / (1j * k * (phase_z - vacuum_z))
    downstream_out = -1 / (1j * k * (phase_z + vacuum_z))
    complete = (
        (direct + once_reflected) / cavity
        + transmitted * (transverse - vacuum_longitudinal) * upstream_integral[..., None]
        + (transverse - vacuum_longitudinal) * downstream_in[..., None]
        + reflected * (transverse + vacuum_longitudinal) * downstream_out[..., None]
    )
    # Parseval over positive frequencies with a two-sided Fourier transform.
    scale = _ALPHA * k**2 / (4 * np.pi**2 * energy_eV)
    return (
        scale * np.abs(incident_e * direct / uz) ** 2,
        scale * np.abs(incident_e * complete / uz) ** 2,
    )


@pytest.mark.parametrize(("index", "thickness_mm"), [(1.0, 0.37), (1.55 + 2e-5j, 0.0)])
def test_complete_crossing_has_no_radiation_in_vacuum_or_at_zero_thickness(index, thickness_mm):
    _, complete = _slab_photon_density(
        np.array([-0.3, 0.15]),
        np.array([0.2, 0.1]),
        index=index,
        beta=0.8,
        tilt=0.3,
        thickness_mm=thickness_mm,
        energy_eV=2.0,
    )
    np.testing.assert_allclose(complete, 0, atol=1e-25)


def _normal_annulus(
    half_span: float,
    *,
    index: complex,
    beta: float,
    energy_eV: float,
    thickness_mm: float,
    nodes: int,
) -> np.ndarray:
    peak = np.arcsin(np.sqrt(index.real**2 - beta**-2))
    theta = peak + np.linspace(-half_span, half_span, nodes)
    density = _slab_photon_density(
        np.sin(theta),
        np.zeros_like(theta),
        index=index,
        beta=beta,
        tilt=0,
        thickness_mm=thickness_mm,
        energy_eV=energy_eV,
    )
    return np.trapezoid(np.stack(density) * (2 * np.pi * np.sin(theta))[:, None], theta, axis=1)


def _slab_local_annulus(*, index, beta, energy_eV, thickness_mm):
    medium = _medium(index.real, index.imag)
    # Uniform emission in z yields exactly this mean of Beer–Lambert loss
    # on the normal cone. Trace the limiting exit point for interface power.
    rays = _trace(
        n=index.real,
        kappa=index.imag,
        beta=beta,
        energy_eV=energy_eV,
        size_mm=(10.0, 10.0, thickness_mm),
        point_mm=np.array([0, 0, thickness_mm]),
    )
    wavelength_mm = (HC_EV_ANG * 1e-7) / energy_eV
    tau = 4 * np.pi * index.imag * thickness_mm * beta * index.real / wavelength_mm
    mean_survival = -np.expm1(-tau) / tau if tau > 0 else 1
    bulk = frank_tamm_yield(
        ChargedPassage(beta, path_length_m=thickness_mm * 1e-3),
        np.array([energy_eV]),
        medium.response,
    )
    return bulk.photons_per_eV()[0] * rays.escaped.mean() * mean_survival


@pytest.mark.parametrize(
    ("index", "beta", "half_span", "thickness_mm", "expected_excess"),
    [
        (1.05, np.sqrt(1 - 50.0**-2), 0.03, 1.0, (0.00697, 0.00682)),
        (1.05, np.sqrt(1 - 50.0**-2), 0.002, 1.0, (0.10765, 0.10763)),
        (1.46 + 2e-5j, 0.8, 0.03, 0.5, (0.01066, 0.01066)),
        (1.46, 0.686, 0.03, 0.5, (0.07017, 0.07044)),
    ],
)
def test_normal_finite_slab_annulus_convergence(
    index, beta, half_span, thickness_mm, expected_excess
):
    params = dict(index=complex(index), beta=beta, energy_eV=2.0, thickness_mm=thickness_mm)
    coarse = _normal_annulus(half_span, **params, nodes=8193)
    fine = _normal_annulus(half_span, **params, nodes=16385)
    np.testing.assert_allclose(coarse, fine, rtol=2e-6, atol=1e-12)
    np.testing.assert_array_equal(fine[:, 0], 0)  # normal incidence is p-only
    local = _slab_local_annulus(**params)
    np.testing.assert_allclose(local / fine[:, 1] - 1, expected_excess, atol=2e-5)


def _rectangular_field(params, bounds, nx):
    xlo, xhi, ylo, yhi = bounds
    x = np.linspace(xlo, xhi, nx)[:, None]
    y = np.linspace(ylo, yhi, 193)[None, :]
    length = np.sqrt(1 + x**2 + y**2)
    density = np.stack(_slab_photon_density(x / length, y / length, **params))
    # dOmega of a rectangle on z=1, in coordinates x/z and y/z.
    return np.trapezoid(
        np.trapezoid(density / length[..., None] ** 3, y.ravel(), axis=2), x.ravel(), axis=1
    )


def test_inclined_lossless_slab_in_far_field_rectangle():
    index, beta, tilt = 1.76, np.sqrt(1 - 50.0**-2), np.deg2rad(24.25)
    params = dict(index=index, beta=beta, tilt=tilt, energy_eV=2.0, thickness_mm=1.0)
    bounds = (-2.7, -1.6, -0.45, 0.45)
    field = _rectangular_field(params, bounds, nx=4097)
    np.testing.assert_allclose(_rectangular_field(params, bounds, nx=2049), field, rtol=4e-4)

    rays = _trace(
        n=index,
        beta=beta,
        energy_eV=2.0,
        size_mm=(100.0, 100.0, 1.0),
        point_mm=np.array([0.0, 0.0, 1.0]),
        velocity_direction=np.array([np.sin(tilt), 0, np.cos(tilt)]),
        azimuth_rad=(np.arange(2**17) + 0.5) * 2 * np.pi / 2**17,
    )
    xlo, xhi, ylo, yhi = bounds
    hits = _downstream_rectangle_hits(
        rays,
        PlanarPose(((xlo + xhi) / 2, (ylo + yhi) / 2, 2.0)),
        (xhi - xlo, yhi - ylo),
        exit_z_mm=1.0,
    )
    vx, vy = rays.vacuum_direction[:, :2].T
    rho = np.hypot(vx, vy)
    s_hat = np.column_stack((-vy, vx, np.zeros_like(vx))) / np.where(rho > 0, rho, 1)[:, None]
    s_fraction = np.sum(rays.vacuum_amplitude * s_hat, axis=1) ** 2
    p_fraction = rays.escaped - s_fraction
    bulk = frank_tamm_yield(
        ChargedPassage(beta, path_length_m=1e-3 / np.cos(tilt)),
        np.array([2.0]),
        _medium(index).response,
    ).photons_per_eV()[0]
    local = np.array([np.mean(s_fraction * hits), np.mean(p_fraction * hits)]) * bulk
    np.testing.assert_allclose(local / field[0] - 1, [0.00026, 0.00137], atol=4e-4)
    np.testing.assert_allclose(field[1] / field[0] - 1, [0.12328, 0.000246], atol=4e-4)


def _inclined_phase_strip(energy_eV, *, nodes):
    """Collect a subset of the forward hemisphere around phase match."""
    n, beta, tilt = 1.76, np.sqrt(1 - 50.0**-2), np.deg2rad(24.25)
    thickness_mm = 1.0
    wavelength_mm = (HC_EV_ANG * 1e-7) / energy_eV
    uz, ux = np.cos(tilt), np.sin(tilt)
    dmu = wavelength_mm * uz / (thickness_mm * n)
    phase = np.linspace(-10, 10, nodes + 1)
    mu = (1 / (beta * n) + phase * dmu)[:, None]
    transverse = np.sqrt((1 - mu) * (1 + mu))
    critical_z = np.sqrt(1 - n**-2)
    span = np.arccos((critical_z - uz * mu) / (ux * transverse))

    # The external forward channel opens only in this azimuth interval.
    # Midpoints avoid the singular solid-angle Jacobian at the critical rim.
    phi = np.pi - span * (np.arange(nodes) + 0.5) / nodes
    nx = n * (ux * mu + uz * transverse * np.cos(phi))
    ny = n * transverse * np.sin(phi)
    z = n * (uz * mu - ux * transverse * np.cos(phi))
    density = _slab_photon_density(
        nx, ny, index=n, beta=beta, tilt=tilt, thickness_mm=thickness_mm, energy_eV=energy_eV
    )
    jac = n * z / np.sqrt(1 - nx**2 - ny**2)
    ring_integral = np.mean(np.stack(density) * jac[..., None], axis=2) * (2 * span) * dmu
    return np.trapezoid(ring_integral, phase, axis=1)


def test_inclined_direct_phase_strip_reproduces_potylitsyn_p_equation():
    grid, weights = np.polynomial.legendre.leggauss(12)
    elo, ehi = HC_EV_ANG / np.array([8500, 4000])
    energy = (ehi + elo) / 2 + (ehi - elo) * grid / 2
    bands = []
    for nodes in (256, 512):
        yields = np.array([_inclined_phase_strip(e, nodes=nodes)[0] for e in energy])
        bands.append(np.tensordot(weights * (ehi - elo) / 2, yields, axes=1))
    np.testing.assert_allclose(*bands, atol=4e-4, rtol=0)
    # Reference is the previous direct integration of the printed p equation.
    assert bands[-1][1] == pytest.approx(5.6963, abs=4e-4)
    assert bands[-1][0] == pytest.approx(0.10886, abs=4e-4)


@pytest.mark.parametrize(("index", "tilt"), [(1.46, 0.0), (1.76 + 2e-5j, np.deg2rad(24.25))])
def test_complete_crossing_matches_existing_planar_stack_by_polarization(index, tilt):
    nx = np.array([-0.91, -0.72, -0.33, 0.15, 0.35])
    ny = np.array([0.12, -0.28, 0.14, 0.15, 0.22])
    rho = np.hypot(nx, ny)
    nz = np.sqrt(1 - rho**2)
    direction = np.column_stack((nx, ny, nz))
    beta, thickness_mm, energy_eV = 0.92, 0.041, 2.0
    velocity = beta * np.array([np.sin(tilt), 0, np.cos(tilt)])
    _, complete = _slab_photon_density(
        nx,
        ny,
        index=index,
        beta=beta,
        tilt=tilt,
        thickness_mm=thickness_mm,
        energy_eV=energy_eV,
    )
    stack_yield, amplitude = planar_transition_radiation(
        energy_eV,
        direction,
        velocity,
        [(index**2, thickness_mm * 1e7)],
        return_amplitude=True,
    )
    s_hat = np.column_stack((-ny, nx, np.zeros_like(rho))) / rho[:, None]
    p_hat = np.cross(direction, s_hat)
    component = np.stack(
        (np.sum(amplitude * s_hat, axis=1), np.sum(amplitude * p_hat, axis=1)), axis=-1
    )
    stack_density = (energy_eV * nz**2 / (16 * np.pi**4))[:, None] * np.abs(component) ** 2
    np.testing.assert_allclose(stack_density.sum(axis=1), stack_yield, rtol=1e-13)
    np.testing.assert_allclose(complete, stack_density, rtol=2e-5, atol=1e-13)


def test_near_critical_cone_and_totally_internally_reflected_limit():
    index, thickness_mm, energy_eV = 1.46, 0.5, 2.0
    near_critical_beta = 1 / np.sqrt(index**2 - np.sin(np.deg2rad(88.5)) ** 2)
    params = dict(
        index=index, beta=near_critical_beta, energy_eV=energy_eV, thickness_mm=thickness_mm
    )
    near_critical = _normal_annulus(0.01, **params, nodes=16385)
    local = _slab_local_annulus(**params)
    np.testing.assert_allclose(local / near_critical[:, 1] - 1, [1.55462, 1.38130], atol=3e-5)

    theta = np.linspace(1.3, 1.57, 8193)
    _, complete = _slab_photon_density(
        np.sin(theta),
        np.zeros_like(theta),
        index=index,
        beta=0.96,
        tilt=0,
        thickness_mm=thickness_mm,
        energy_eV=energy_eV,
    )
    field = np.trapezoid(complete[:, 1] * 2 * np.pi * np.sin(theta), theta)
    assert _slab_local_annulus(**(params | {"beta": 0.96})) == 0
    assert field == pytest.approx(0.0135583, rel=3e-5)
