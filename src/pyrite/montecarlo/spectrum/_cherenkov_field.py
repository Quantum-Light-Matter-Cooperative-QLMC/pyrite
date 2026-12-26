"""Joint field for a complete primary in an infinite planar film.

One joint observable includes transition radiation, the Cherenkov pole and
velocity changes. Never add a planar-stack spectrum or a Frank--Tamm tally
to it. No sidewall model, detector response or production energy budget.

Validation: cherenkov-joint-slab-field
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np

from ...materials.crystal import ALPHA_FS, HC_EV_ANG, M_E_EV
from ...materials.optical_media import CherenkovMedium
from ..transport.events import EVENT_EXIT_BOTTOM, EVENT_EXIT_TOP, TERMINAL_EVENTS
from .cherenkov import gated_refractive_index
from .cherenkov_tracks import CherenkovTrackRows, cherenkov_track_rows


def _crossing(segments: Mapping[str, Any], thickness_mm: float):
    """Require one contiguous FP64 primary entering through the top face."""
    rows = cherenkov_track_rows(segments)
    if (
        not len(rows)
        or np.any(np.asarray(segments["layer"]) != 0)
        or not rows.primary.all()
        or np.unique(rows.electron_id).size != 1
        or np.unique(rows.track_id).size != 1
        or np.any(rows.charge != -1)
    ):
        raise ValueError("joint field requires one primary electron in one homogeneous layer")
    times = np.asarray(segments.get("t_start_ang"), dtype=float)
    if (
        times.shape != (len(rows),)
        or not np.isfinite(times).all()
        or np.unique(times).size != len(rows)
    ):
        raise ValueError("expected distinct finite row start times")
    order = np.argsort(times)
    events = np.asarray(segments["event_kind"])[order]
    if events[-1] not in (EVENT_EXIT_TOP, EVENT_EXIT_BOTTOM) or np.any(
        np.isin(events[:-1], list(TERMINAL_EVENTS))
    ):
        raise ValueError("expected exactly one terminal face exit")
    upstream = events[-1] == EVENT_EXIT_TOP
    _check_geometry(rows, order, upstream, thickness_mm)
    return rows, order, upstream


def _check_geometry(
    rows: CherenkovTrackRows, order: np.ndarray, upstream: bool, thickness_mm: float
) -> None:
    start = rows.start_ang[order]
    direction = rows.direction[order]
    end = start + rows.length_ang[order, None] * direction
    depth = thickness_mm * 1e7
    tol = 1e-8  # angstrom, FP64 midpoint reconstruction
    if (
        not np.isfinite(start).all()
        or not np.isfinite(end).all()
        or not np.allclose(np.linalg.norm(direction, axis=1), 1, rtol=0, atol=1e-12)
        or np.any(rows.length_ang <= 0)
        or np.any(rows.kinetic_end_keV <= 0)
        or not np.allclose(start[1:], end[:-1], rtol=0, atol=tol)
        or abs(start[0, 2]) > tol
        or direction[0, 2] <= 0
        or abs(end[-1, 2] - (0 if upstream else depth)) > tol
        or (direction[-1, 2] >= 0 if upstream else direction[-1, 2] <= 0)
        or np.any(start[:, 2] < -tol)
        or np.any(start[:, 2] > depth + tol)
    ):
        raise ValueError("expected continuous moving path from entrance to declared slab face")


def _cells(rows: CherenkovTrackRows, order: np.ndarray, subdivisions: int):
    """Yield start, direction, length, ct and delta ct in mm.

    Integrate d(ct)/ds = gamma/sqrt(gamma²-1) for linear gamma by
    differencing momenta and rationalizing, giving 1/beta at fixed speed.

    Validation: cherenkov-joint-slab-field
    """
    ct = 0.0
    for i in order:
        u = rows.direction[i]
        step = rows.length_ang[i] * 1e-7 / subdivisions
        kinetic = np.linspace(rows.kinetic_start_keV[i], rows.kinetic_end_keV[i], subdivisions + 1)
        tau = kinetic * (1e3 / M_E_EV)
        p = np.sqrt(tau * (tau + 2))
        clocks = step * (2 + tau[:-1] + tau[1:]) / (p[:-1] + p[1:])
        for j, delta in enumerate(clocks):
            yield rows.start_ang[i] * 1e-7 + j * step * u, u, step, ct, delta
            ct += delta


def _joint_permittivity(medium: CherenkovMedium, energy_eV: np.ndarray) -> np.ndarray:
    """Validate the host energy coordinates and weak-loss input before staging."""
    lo, hi = medium.band_eV
    if not np.all((lo <= energy_eV) & (energy_eV <= hi)):
        raise ValueError("photon energy outside the bound band")
    eps = medium.response.epsilon(energy_eV)
    gated_refractive_index(energy_eV, eps, max_loss_tangent=medium.max_loss_tangent)
    if np.any(eps.real < 1):
        raise ValueError("prototype requires dielectric permittivity with real part >= 1")
    return eps


def _joint_slab_field(
    segments: Mapping[str, Any],
    medium: CherenkovMedium,
    nx: np.ndarray,
    ny: np.ndarray,
    *,
    energy_eV: float,
    thickness_mm: float,
    subdivisions: int,
    observe_upstream: bool = False,
) -> np.ndarray:
    """Outgoing s,p amplitudes at the observed face, modulus² in photons/eV/sr.

    Chi et al. (2025), doi:10.1038/s41377-024-01712-x, Eq. (2). Integrate
    the reciprocal electric field along one electron with exp(+i omega t).
    Tangential E/H continuity at both faces sums all reflections. Exterior
    velocities continue to infinity. Uniform motion in vacuum cancels.
    Only propagating vacuum modes, p tangential projection along (nx,ny).
    At either face s is (-hy,hx,0) and p has positive tangential projection.
    Reflecting z about mid-film reverses the axial wave numbers and exchanges
    the incident and transmitted half-spaces without reversing the clock.
    The path clock is linear within each cell. Refine subdivisions to check
    convergence before using a history for comparison.

    Validation: cherenkov-joint-slab-field
    Validation: cherenkov-joint-face-energy
    """
    if not np.isfinite(thickness_mm) or thickness_mm <= 0:
        raise ValueError("expected positive finite slab thickness in mm")
    if isinstance(subdivisions, bool) or not isinstance(subdivisions, Integral) or subdivisions < 1:
        raise ValueError("expected positive integer subdivisions")
    energy = np.asarray(energy_eV, dtype=float)
    eps = _joint_permittivity(medium, energy)
    crossing = _crossing(segments, thickness_mm)
    nx, ny = np.broadcast_arrays(np.asarray(nx, float), np.asarray(ny, float))
    if not np.all(np.hypot(nx, ny) < 1):
        raise ValueError("expected propagating vacuum directions")
    return _joint_modes(
        crossing,
        nx,
        ny,
        energy,
        eps,
        thickness_mm=thickness_mm,
        subdivisions=subdivisions,
        observe_upstream=observe_upstream,
        xp=np,
    )


def _polar_basis(nx, ny, xp):
    """Transverse magnitude and radial unit vector, choosing +x on axis."""
    rho = xp.hypot(nx, ny)
    safe = xp.where(rho > 0, rho, 1.0)
    return rho, xp.where(rho > 0, nx / safe, 1.0), ny / safe


def _cell_weight(length, phase, span, xp):
    """Cell length times the mean of exp(i*(phase + t*span)) on t in [0,1].

    Validation: cherenkov-joint-slab-field
    """
    if span.dtype.kind == "f":
        # Real phase: (exp(iD)-1)/(iD) = exp(iD/2) sinc(D/2).
        # Avoid cancellation near the Cherenkov pole on either backend.
        half = span / 2
        return length * xp.exp(1j * (phase + half)) * xp.sinc(half / np.pi)
    # For absorption, evaluate from the less attenuated end.
    reverse = span.imag < 0
    exponent = 1j * xp.where(reverse, -span, span)
    avg = xp.expm1(exponent) / xp.where(exponent == 0, 1, exponent)
    return (
        length
        * xp.exp(1j * xp.where(reverse, phase + span, phase))
        * xp.where(exponent == 0, 1, avg)
    )


def _joint_modes(
    crossing, nx, ny, energy_eV, eps, *, thickness_mm, subdivisions, observe_upstream=False, xp
):
    """Evaluate Chi et al. Eq. (2) for validated propagating modes on NumPy or CuPy.

    Broadcast photon energies against directions, retaining the coherent
    cell order of _joint_slab_field. The final axis holds s,p amplitudes.

    Validation: cherenkov-joint-slab-field
    Validation: cherenkov-joint-face-energy
    """
    rows, order, upstream = crossing
    nx, ny, eps = xp.broadcast_arrays(nx, ny, eps)
    rho, hx, hy = _polar_basis(nx, ny, xp)
    k = 2 * np.pi * energy_eV / (HC_EV_ANG * 1e-7)
    q = xp.sqrt(1 - rho**2)
    g = xp.sqrt(eps - rho**2)
    # Anchor each wave on its launch face to avoid exponential growth.
    # The admittances use the positive outward-frame direction cosine.
    y = xp.stack((q, 1 / q), axis=-1)
    film = xp.stack((g, eps / g), axis=-1)
    r = (film - y) / (film + y)
    transit = xp.exp(1j * k * thickness_mm * g)[..., None]
    incident = xp.stack((xp.ones_like(q), q), axis=-1)
    forward = incident * (1 - r) / (1 - (r * transit) ** 2)
    backward = forward * r * transit
    transmitted = forward * transit + backward
    reflected = forward + backward * transit - incident

    def project(u, axial):
        return xp.stack(
            (hx * u[1] - hy * u[0], hx * u[0] + hy * u[1] - rho * u[2] / axial), axis=-1
        )

    def exterior(point, u, kinetic, clock, axial):
        tau = kinetic * (1e3 / M_E_EV)
        slowness = (1 + tau) / np.sqrt(tau * (tau + 2))
        phase = k * (clock - nx * point[0] - ny * point[1])
        slope = k * (slowness - nx * u[0] - ny * u[1] - axial * u[2])
        return project(u, axial) * (xp.exp(1j * phase) / (1j * slope))[..., None]

    near, far = (0.0, thickness_mm) if observe_upstream else (thickness_mm, 0.0)
    axial_vacuum, axial_film = (-q, -g) if observe_upstream else (q, g)

    def endpoint(point, u, kinetic, clock, at_observer):
        primitive = exterior(point, u, kinetic, clock, axial_vacuum)
        if not at_observer:
            return transmitted * primitive
        return incident * primitive + reflected * exterior(point, u, kinetic, clock, -axial_vacuum)

    first, last = order[0], order[-1]
    amplitude = endpoint(
        rows.start_ang[first] * 1e-7,
        rows.direction[first],
        rows.kinetic_start_keV[first],
        0,
        observe_upstream,
    )
    for point, u, length, ct, delta in _cells(rows, order, subdivisions):
        base = ct - nx * point[0] - ny * point[1]
        change = delta - length * (nx * u[0] + ny * u[1])
        for axial, distance, wave in (
            (axial_film, near - point[2], forward),
            (-axial_film, far - point[2], backward),
        ):
            phase = k * (base + axial * distance)
            span = k * (change - axial * u[2] * length)
            weight = _cell_weight(length, phase, span, xp)
            amplitude += wave * project(u, axial) * weight[..., None]
    end = point + length * u
    kinetic = rows.kinetic_end_keV[last]
    amplitude -= endpoint(end, u, kinetic, ct + delta, upstream == observe_upstream)
    return amplitude * (k / (2 * np.pi))[..., None] * xp.sqrt(ALPHA_FS / energy_eV)[..., None]
