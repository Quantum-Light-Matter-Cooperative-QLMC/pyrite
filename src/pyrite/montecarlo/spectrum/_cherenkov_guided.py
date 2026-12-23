"""Lossless symmetric slab reference for #692.

Validation: cherenkov-guided-spectrum
"""

from numbers import Integral

import numpy as np

from ...materials.crystal import ALPHA_FS, HC_EV_ANG, M_E_EV
from ._cherenkov_field import _cells, _crossing


def _branches(eps, depth, tm):
    """Solve transverse resonance in k-scaled lengths.

    Tangential Maxwell continuity for f = E_s (TE) or Z0 H_s (TM)
    requires continuity of f and f'/w, w = 1 or epsilon respectively.
    Each half period above cutoff adds one mode, excluding the light line.

    Validation: cherenkov-guided-spectrum
    """
    v = np.sqrt(eps - 1)
    w = eps if tm else 1.0
    order = np.arange(np.ceil(v * depth / np.pi))
    low = np.zeros_like(order)
    high = np.full_like(order, np.pi / 2)
    # g = v cos(theta) in the film, a = v sin(theta) in vacuum.
    # g D - 2 delta decreases strictly from v D to -pi.
    for _ in range(56):
        theta = (low + high) / 2
        residual = v * depth * np.cos(theta) - 2 * np.arctan(w * np.tan(theta)) - order * np.pi
        low = np.where(residual > 0, theta, low)
        high = np.where(residual > 0, high, theta)
    g, a = v * np.cos(theta), v * np.sin(theta)
    delta = np.arctan(w * np.tan(theta))
    # Integral of f²/w including both cladding tails for f=cos(g kz-delta).
    norm = (depth + np.sin(2 * delta) / g) / (2 * w) + np.cos(delta) ** 2 / a
    return g[:, None], a[:, None], delta[:, None], norm[:, None]


def _polarized(rows, order, upstream, cells, k, depth, eps, phi, tm):
    """Project the current onto reciprocal modes (Eq. 4.3 above).

    Use exp(-i omega t) and conjugated outgoing electric profiles.
    Normal incidence has zero TE overlap.

    Validation: cherenkov-guided-spectrum
    """
    g, a, delta, norm = _branches(eps, depth, tm)
    rho = np.hypot(1, a)
    hx, hy = np.cos(phi), np.sin(phi)

    def parallel(u):
        return hx * u[0] + hy * u[1]

    def project(u, axial, dielectric):
        if tm:
            return (-axial * parallel(u) - rho * u[2]) / dielectric
        return hx * u[1] - hy * u[0]

    def phase(point, clock):
        return k * (clock - rho * parallel(point))

    def tail(point, u, kinetic, clock, top):
        tau = kinetic * (1e3 / M_E_EV)
        slow = (1 + tau) / np.sqrt(tau * (tau + 2))
        decay = a if top else -a
        face = np.cos(delta if top else g * depth - delta)
        slope = decay * u[2] + 1j * (slow - rho * parallel(u))
        return face * project(u, -1j * decay, 1) * np.exp(1j * phase(point, clock)) / slope

    first = order[0]
    overlap = tail(cells[0][0], rows.direction[first], rows.kinetic_start_keV[first], 0, True)
    for point, u, length, ct, change in cells:
        base = phase(point, ct)
        span = phase(length * u, change)
        for sign in (-1, 1):
            axial = sign * g
            half = (span + axial * k * length * u[2]) / 2
            angle = base + axial * k * point[2] - sign * delta + half
            weight = 0.5 * k * length * np.exp(1j * angle) * np.sinc(half / np.pi)
            overlap += project(u, axial, eps) * weight
    overlap -= tail(point + length * u, u, rows.kinetic_end_keV[order[-1]], ct + change, upstream)
    return np.sum(np.mean(np.abs(overlap) ** 2, axis=1, keepdims=True) / norm)


def _guided_spectrum(
    segments, *, index: float, energy_eV: float, thickness_mm: float, subdivisions: int, n_phi: int
):
    """Return TE, TM guided photons/eV for one complete primary crossing.

    Lorentz reciprocity (DTU MFP thesis, section 4.2, Eq. 4.3), positive
    frequency Parseval and transverse periodic mode counting. Real scalar
    index at the requested energy, homogeneous nonmagnetic infinite film
    in vacuum. Include both uniform vacuum tails and the linear cell clock
    of cherenkov-joint-slab-field. Index one gives zero guided light.
    No finite edges, absorption or detector projection.

    Validation: cherenkov-guided-spectrum
    """
    if not np.isrealobj(index) or not 1 <= index < np.inf:
        raise ValueError("expected a real lossless index >= 1")
    if not 0 < energy_eV < np.inf or not 0 < thickness_mm < np.inf:
        raise ValueError("expected finite positive energy and thickness")
    if any(
        isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in (subdivisions, n_phi)
    ):
        raise ValueError("expected positive integer clock and azimuth counts")
    rows, order, upstream = _crossing(segments, thickness_mm)
    if index == 1:
        return np.zeros(2)
    k = 2 * np.pi * energy_eV / (HC_EV_ANG * 1e-7)
    phi = np.arange(n_phi) * (2 * np.pi / n_phi)
    cells = list(_cells(rows, order, subdivisions))
    args = rows, order, upstream, cells, k, k * thickness_mm, index**2, phi
    return (ALPHA_FS / energy_eV) * np.array([_polarized(*args, tm) for tm in (False, True)])
