"""Finite-track Maxwell reference for the slab scorer, independent of its rays.

Chi et al., Light Sci. Appl. 14, 111 (2025), DOI 10.1038/s41377-024-01712-x,
Eq. (2): overlap the charge current with a reciprocal plane wave. Solve
the two interfaces with tangential E/H continuity, then integrate the
straight passage in the three regions analytically. All lengths in mm.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import j1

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


def _piecewise_direct_amplitude(nx, ny, *, index, energy_eV, steps):
    """Coherent direct field of a continuous path of (beta, tilt, dz_mm) legs.

    Integrate each constant-velocity current back from its endpoint against
    the same reciprocal transmitted wave as in _slab_photon_density. Keep
    absolute time and position through each bend or speed change.
    """
    legs = []
    position = np.zeros(3)
    ct = 0.0
    for beta, tilt, dz in steps:
        direction = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
        length = dz / direction[2]
        position = position + direction * length
        ct += length / beta
        legs.append((direction, position, ct, length, length / beta))
    return _reciprocal_current_overlap(
        nx, ny, index=index, energy_eV=energy_eV, thickness=position[2], legs=legs
    )[0]


def _current_projection(direction, hx, hy, rho, axial):
    ux, uy, uz = direction
    return np.stack((-ux * hy + uy * hx, ux * hx + uy * hy - uz * rho / axial), axis=-1)


def _reciprocal_current_overlap(
    nx, ny, *, index, energy_eV, thickness, legs, vacuum_betas=None, exit_upstream=False
):
    """Direct and optionally complete field for a continuous arbitrary 3D crossing.

    Each interior leg gives its direction, end point, end clock ct,
    arclength and clock increment c*dt (all distances mm). Inside the leg
    the reference approximates ct as linear in arclength. When entrance
    and exit beta are supplied, extend straight vacuum paths from the
    boundary states and include both reflectors of the slab. The entrance
    is at z=0. A returning charge exits through the same face, where its
    exterior leg couples only to the reciprocal transmitted wave.
    """
    rho = np.hypot(nx, ny)
    vacuum_z = np.sqrt((1 - rho) * (1 + rho))
    hx = np.divide(nx, rho, out=np.ones_like(rho), where=rho != 0)
    hy = np.divide(ny, rho, out=np.zeros_like(rho), where=rho != 0)
    return _polar_overlap(
        nx,
        ny,
        rho,
        vacuum_z,
        hx,
        hy,
        index=index,
        energy_eV=energy_eV,
        thickness=thickness,
        legs=legs,
        vacuum_betas=vacuum_betas,
        exit_upstream=exit_upstream,
    )


def _polar_overlap(
    nx, ny, rho, vacuum_z, hx, hy, *, index, energy_eV, thickness, legs, vacuum_betas, exit_upstream
):
    """Reciprocal slab overlap for real and complex polar directions.

    Chi et al. (2025), Eq. (2), extended by the Weyl expansion for
    forward exterior legs. Uniform vacuum motion cancels.
    Validation: cherenkov-sommerfeld-plane
    """
    film_z = np.sqrt(index**2 - rho**2 + 0j)
    y0 = np.stack((vacuum_z, 1 / vacuum_z), axis=-1)
    y1 = np.stack((film_z, index**2 / film_z), axis=-1)
    enter = 2 * y0 / (y0 + y1)
    incident_e = np.stack((np.ones_like(rho), vacuum_z), axis=-1)
    k = 2 * np.pi * energy_eV / (HC_EV_ANG * 1e-7)

    def transverse_phase(point, ct):
        return ct - nx * point[0] - ny * point[1]

    def inside(axial):
        amplitude = np.zeros((*rho.shape, 2), dtype=complex)
        for direction, end, ct, length, delta_ct in legs:
            ux, uy, uz = direction
            phase = k * (transverse_phase(end, ct) + film_z * thickness - axial * end[2])
            mismatch = k * ((nx * ux + ny * uy + axial * uz) * length - delta_ct)
            overlap = np.exp(1j * phase) * _integrated_wave(mismatch, length)
            amplitude += _current_projection(direction, hx, hy, rho, axial) * overlap[..., None]
        return amplitude

    scale = np.sqrt(_ALPHA * k**2 / (4 * np.pi**2 * energy_eV)) * incident_e
    direct = enter * inside(film_z)
    if vacuum_betas is None:
        return scale * direct, None

    internal_r = (y1 - y0) / (y1 + y0)
    transit = np.exp(1j * k * film_z * thickness)[..., None]
    cavity = 1 - (internal_r * transit) ** 2
    transmitted = enter * (1 + internal_r) * transit / cavity
    reflected = -internal_r + internal_r * transmitted * transit

    start_u, first_end, first_ct, length, delta_ct = legs[0]
    end_u, end, ct, _, _ = legs[-1]
    initial_phase = transverse_phase(first_end - length * start_u, first_ct - delta_ct)
    final_phase = transverse_phase(end, ct)

    def outside(direction, beta, phase, axial):
        ux, uy, uz = direction
        mismatch = k * (1 / beta - nx * ux - ny * uy - axial * uz)
        integral = np.exp(1j * k * phase) / (1j * mismatch)
        return _current_projection(direction, hx, hy, rho, axial) * integral[..., None]

    complete = (direct + enter * internal_r * inside(-film_z)) / cavity
    complete += transmitted * outside(start_u, vacuum_betas[0], initial_phase, vacuum_z)
    exiting = outside(end_u, vacuum_betas[1], final_phase, vacuum_z)
    if exit_upstream:
        complete -= transmitted * exiting
    else:
        complete -= exiting + reflected * outside(end_u, vacuum_betas[1], final_phase, -vacuum_z)
    return scale * direct, scale * complete


def test_complete_upstream_exit_recovers_vacuum_velocity_kink():
    energy, beta, thickness = 2.0, 0.8, 0.025
    incoming = np.array([0.0, 0.0, 1.0])
    outgoing = np.array([0.6, 0.0, -0.8])
    kink = incoming * 0.008
    end = kink + outgoing * 0.010
    ct = 0.008 / beta
    legs = [
        (incoming, kink, ct, 0.008, ct),
        (outgoing, end, ct + 0.010 / beta, 0.010, 0.010 / beta),
    ]
    nx = np.array([-0.7, -0.2, 0.3, 0.5])
    ny = np.array([-0.45, 0.1, 0.4, -0.35])
    q = np.sqrt(1 - nx**2 - ny**2)
    direction = np.column_stack((nx, ny, q))
    rho = np.hypot(nx, ny)
    basis_s = np.column_stack((-ny / rho, nx / rho, np.zeros_like(q)))
    basis_p = np.cross(basis_s, direction)
    k0 = 2 * np.pi * energy / (HC_EV_ANG * 1e-7)
    phase = np.exp(1j * k0 * (ct - direction @ kink + q * thickness))
    current = incoming / (1 / beta - direction @ incoming)[:, None]
    current -= outgoing / (1 / beta - direction @ outgoing)[:, None]
    projected = np.column_stack(((current * basis_s).sum(axis=1), (current * basis_p).sum(axis=1)))
    expected = np.sqrt(_ALPHA / energy) / (2j * np.pi) * phase[:, None] * projected
    _, complete = _reciprocal_current_overlap(
        nx,
        ny,
        index=1,
        energy_eV=energy,
        thickness=thickness,
        legs=legs,
        vacuum_betas=(beta, beta),
        exit_upstream=True,
    )
    np.testing.assert_allclose(complete, expected, rtol=2e-12, atol=1e-16)


def test_piecewise_reciprocal_field_matches_straight_reference_with_absorption():
    nx = np.array([-0.77, -0.2, 0.0, 0.13, 0.61])
    ny = np.array([0.07, -0.4, 0.0, 0.12, 0.05])
    params = dict(index=1.46 + 2e-5j, energy_eV=2.0)
    direct, _ = _slab_photon_density(nx, ny, beta=0.8, tilt=0.2, thickness_mm=0.4, **params)
    steps = [(0.8, 0.2, 0.11), (0.8, 0.2, 0.29)]
    split = np.abs(_piecewise_direct_amplitude(nx, ny, steps=steps, **params)) ** 2
    np.testing.assert_allclose(split, direct, rtol=2e-11, atol=2e-17)


def test_complete_piecewise_crossing_matches_straight_reference():
    nx = np.array([-0.77, -0.2, 0.0, 0.13, 0.61])
    ny = np.array([0.07, -0.4, 0.12, 0.05, 0.0])
    index, beta, tilt, thickness = 1.46 + 2e-5j, 0.8, 0.2, 0.4
    direction = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    length = thickness / direction[2]
    fractions = (0.35, 0.65)
    legs = [
        (
            direction,
            length * position * direction,
            length * position / beta,
            fraction * length,
            fraction * length / beta,
        )
        for position, fraction in zip(np.cumsum(fractions), fractions, strict=True)
    ]
    params = dict(index=index, energy_eV=2.0)
    expected = _slab_photon_density(nx, ny, beta=beta, tilt=tilt, thickness_mm=thickness, **params)
    amplitudes = _reciprocal_current_overlap(
        nx, ny, thickness=thickness, legs=legs, vacuum_betas=(beta, beta), **params
    )
    np.testing.assert_allclose(np.abs(amplitudes) ** 2, expected, rtol=2e-10, atol=2e-16)


@pytest.mark.parametrize("thickness_mm", [0.02, 0.5])
def test_local_cones_against_piecewise_velocity_field(thickness_mm, record_property):
    # A hard energy loss between equal vertical legs. The two phase-matched
    # cones and their interference are resolved in the same far-field annulus.
    index, energy_eV = 1.46, 2.0
    betas = (0.8, 0.78)
    peaks = np.arcsin(np.sqrt(index**2 - np.asarray(betas) ** -2))
    lo, hi = peaks[1] - 0.03, peaks[0] + 0.03
    steps = [(beta, 0.0, thickness_mm / 2) for beta in betas]
    field = []
    for nodes in (4097, 8193):
        theta = np.linspace(lo, hi, nodes)
        amplitude = _piecewise_direct_amplitude(
            np.sin(theta), np.zeros_like(theta), index=index, energy_eV=energy_eV, steps=steps
        )
        density = np.abs(amplitude) ** 2
        np.testing.assert_array_equal(density[:, 0], 0.0)
        field.append(np.trapezoid(2 * np.pi * np.sin(theta) * density[:, 1], theta))
    np.testing.assert_allclose(*field, rtol=2e-6)
    local = sum(
        _slab_local_annulus(index=complex(index), beta=beta, energy_eV=energy_eV, thickness_mm=dz)
        for beta, _, dz in steps
    )
    excess = local / field[-1] - 1
    record_property("local_cone_excess", float(excess))
    if thickness_mm == 0.02:
        assert excess > 0.05
    else:
        assert abs(excess) < 0.02


def _normal_plane_annulus(
    inner_mm, outer_mm, distance_mm, *, beta, thickness_mm, nodes, energy_eV=2.0
):
    """Propagate both normal-crossing p fields and integrate their normal flux.

    Use outgoing propagating vacuum modes only. With p=sin(theta), the
    normalized angular spectrum is A(theta)/cos(theta) for far-field
    density |A|^2 per sr. The radial E and azimuthal H azimuth integrals
    both give J1; E's radial projection supplies one factor cos(theta).
    """
    k = 2 * np.pi * energy_eV / (HC_EV_ANG * 1e-7)
    theta = np.linspace(0.0, np.pi / 2, nodes, endpoint=False) + np.pi / (4 * nodes)
    p, q = np.sin(theta), np.cos(theta)
    direction = np.array([0.0, 0.0, 1.0])
    end = thickness_mm * direction
    ct = thickness_mm / beta
    direct, complete = _reciprocal_current_overlap(
        p,
        np.zeros_like(p),
        index=1.46,
        energy_eV=energy_eV,
        thickness=thickness_mm,
        legs=[(direction, end, ct, thickness_mm, ct)],
        vacuum_betas=(beta, beta),
    )
    wave = np.column_stack((direct[:, 1], complete[:, 1]))
    return _annular_flux(wave, p, q, k, inner_mm, outer_mm, distance_mm)


def _annular_flux(wave, p, q, k, inner_mm, outer_mm, distance_mm):
    """Propagate p amplitudes on the uniform polar midpoint grid above."""
    nodes = len(p)
    wave = wave * (p * np.exp(1j * k * distance_mm * q))[:, None]
    r = np.linspace(inner_mm, outer_mm, nodes // 8 + 1)
    hankel = j1(k * r[:, None] * p) * (np.pi / (2 * nodes))
    radial_e = hankel @ (q[:, None] * wave)
    azimuthal_h = hankel @ wave
    return (
        2
        * np.pi
        * k**2
        * np.trapezoid(r[:, None] * (radial_e * azimuthal_h.conj()).real, r, axis=0)
    )


@pytest.mark.parametrize(
    ("distance_mm", "expected_excess"), [(0.012, (0.0992, 0.0952)), (0.07, (0.3119, 0.3097))]
)
def test_local_rays_against_finite_distance_propagating_fields(
    distance_mm, expected_excess, record_property
):
    index, beta, thickness_mm = 1.46, 0.8, 0.02
    cone = np.arccos(1 / (beta * index))
    refracted = np.arcsin(index * np.sin(cone))
    # Uniform emission along the track fills this finite ring geometrically.
    # An additional 1 micron margin lies outside each geometric edge.
    inner_mm = distance_mm * np.tan(refracted) - 0.001
    outer_mm = distance_mm * np.tan(refracted) + thickness_mm * np.tan(cone) + 0.001
    field = [
        _normal_plane_annulus(
            inner_mm, outer_mm, distance_mm, beta=beta, thickness_mm=thickness_mm, nodes=nodes
        )
        for nodes in (1024, 2048)
    ]
    np.testing.assert_allclose(*field, rtol=2e-4)
    local = _slab_local_annulus(
        index=complex(index), beta=beta, energy_eV=2.0, thickness_mm=thickness_mm
    )
    excess = local / field[-1] - 1
    record_property("direct_field_local_cone_excess", float(excess[0]))
    record_property("complete_propagating_field_local_cone_excess", float(excess[1]))
    np.testing.assert_allclose(excess, expected_excess, atol=5e-4, rtol=0)


def _propagating_plane_flux(amplitudes, *, energy_eV, distance_mm, nodes, padding=2):
    """Normal photon flux of an outgoing transverse spectrum on a vacuum plane.

    The callback supplies s and p amplitudes whose squared magnitudes are
    photons/eV/sr. Use the same propagating-mode normalization as the
    axisymmetric Hankel integral. Return photons/eV/mm² and pixel spacing.
    """
    wavelength = HC_EV_ANG * 1e-7 / energy_eV
    freq = np.fft.fftfreq(nodes) * 2
    nx, ny = np.meshgrid(freq, freq, indexing="ij")
    rho = np.hypot(nx, ny)
    propagating = rho < 1
    nx, ny, rho = nx[propagating], ny[propagating], rho[propagating]
    q = np.sqrt((1 - rho) * (1 + rho))
    hx = np.divide(nx, rho, out=np.ones_like(rho), where=rho != 0)
    hy = np.divide(ny, rho, out=np.zeros_like(rho), where=rho != 0)
    a_s, a_p = amplitudes(nx, ny).T

    # Tangential E and impedance-scaled H of the outgoing s/p basis.
    # d(nx)d(ny) = q dΩ, so the field spectrum carries 1/q.
    phase = np.exp(2j * np.pi * distance_mm * q / wavelength)
    fields = (
        phase * (-hy * a_s / q + hx * a_p),
        phase * (hx * a_s / q + hy * a_p),
        phase * (-hx * a_s - hy * a_p / q),
        phase * (-hy * a_s + hx * a_p / q),
    )
    padded = nodes * padding
    start = (padded - nodes) // 2
    window = slice(start, start + nodes)
    planes = []
    for component in fields:
        spectrum = np.zeros((nodes, nodes), dtype=complex)
        spectrum[propagating] = component
        expanded = np.zeros((padded, padded), dtype=complex)
        expanded[window, window] = np.fft.fftshift(spectrum)
        plane = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(expanded)))
        planes.append(plane * (4 * padding**2 / wavelength))
    ex, ey, hx, hy = planes
    return (ex * hy.conj() - ey * hx.conj()).real, wavelength / (2 * padding)


def test_propagating_plane_fft_recovers_axisymmetric_annulus():
    energy, beta, thickness, distance = 2.0, 0.8, 0.020, 0.012
    index = 1.46
    cone = np.arccos(1 / (beta * index))
    exit_radius = distance * np.tan(np.arcsin(index * np.sin(cone)))
    inner = exit_radius - 0.001
    outer = exit_radius + thickness * np.tan(cone) + 0.001
    direction = np.array([0.0, 0.0, 1.0])
    ct = thickness / beta

    def complete(nx, ny):
        return _reciprocal_current_overlap(
            nx,
            ny,
            index=index,
            energy_eV=energy,
            thickness=thickness,
            legs=[(direction, thickness * direction, ct, thickness, ct)],
            vacuum_betas=(beta, beta),
        )[1]

    flux, spacing = _propagating_plane_flux(
        complete, energy_eV=energy, distance_mm=distance, nodes=384
    )
    axis = (np.arange(len(flux)) - len(flux) // 2) * spacing
    radius = np.hypot(axis[:, None], axis[None, :])
    fft = np.sum(flux[(radius >= inner) & (radius <= outer)]) * spacing**2
    _, hankel = _normal_plane_annulus(
        inner, outer, distance, beta=beta, thickness_mm=thickness, nodes=2048
    )
    assert fft == pytest.approx(hankel, rel=5e-4)


def test_local_cones_against_bent_track_in_far_field_rectangle(record_property):
    index, beta, energy_eV, thickness_mm = 1.46, 0.8, 2.0, 0.02
    tilts = (-0.025, 0.025)
    steps = [(beta, tilt, thickness_mm / 2) for tilt in tilts]
    xlo, xhi, ylo, yhi = (0.95, 1.4, -0.1, 0.1)
    field = []
    for nodes in (513, 1025):
        x = np.linspace(xlo, xhi, nodes)[:, None]
        y = np.linspace(ylo, yhi, nodes // 4 + 1)[None, :]
        length = np.sqrt(1 + x**2 + y**2)
        amplitude = _piecewise_direct_amplitude(
            x / length, y / length, index=index, energy_eV=energy_eV, steps=steps
        )
        density = np.abs(amplitude) ** 2 / length[..., None] ** 3
        field.append(np.trapezoid(np.trapezoid(density, y.ravel(), axis=1), x.ravel(), axis=0))
    np.testing.assert_allclose(*field, rtol=2e-4)

    local = []
    for n_azimuth in (2**15, 2**17):
        total = 0.0
        for _, tilt, dz in steps:
            rays = _trace(
                n=index,
                beta=beta,
                energy_eV=energy_eV,
                size_mm=(10.0, 10.0, thickness_mm),
                point_mm=np.array([0.0, 0.0, thickness_mm]),
                velocity_direction=np.array([np.sin(tilt), 0.0, np.cos(tilt)]),
                azimuth_rad=(np.arange(n_azimuth) + 0.5) * (2 * np.pi / n_azimuth),
            )
            hits = _downstream_rectangle_hits(
                rays,
                PlanarPose(((xlo + xhi) / 2, (ylo + yhi) / 2, thickness_mm + 1)),
                (xhi - xlo, yhi - ylo),
                exit_z_mm=thickness_mm,
            )
            bulk = frank_tamm_yield(
                ChargedPassage(beta, path_length_m=dz * 1e-3 / np.cos(tilt)),
                np.array([energy_eV]),
                _medium(index).response,
            ).photons_per_eV()[0]
            total += bulk * np.mean(rays.escaped * hits)
        local.append(total)
    np.testing.assert_allclose(*local, rtol=2e-3)
    excess = local[-1] / field[-1].sum() - 1
    record_property("local_cone_excess", float(excess))
    assert excess > 0.05
