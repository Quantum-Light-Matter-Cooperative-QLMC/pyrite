"""Propagating joint light from one screened 1 µm crossing in photons/eV.

Use the infinite-film approximation at the two studied disk windows or
integrate the entire downstream hemisphere. These are alternative views.
No detector response, evanescent waves, guided power or rim correction.
Passage and energy coordinates are on the host. Field, propagation and
reduction use FP64 on the requested array backend.

Validation: cherenkov-joint-slab-field
Validation: cherenkov-joint-face-energy
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ...materials.crystal import HC_EV_ANG
from ...materials.optical_media import CherenkovMedium
from ._cherenkov_field import _crossing, _joint_modes, _joint_permittivity, _polar_basis
from .optical_transition_validity import hemisphere_directions

_DEPTH_MM = 0.001
_NODES = 128
_PADDING = 4
_SIZE = _NODES * _PADDING


def _field_tiles(passage, medium, energy, nx, ny, xp):
    """Stage the path once and bound the energy-direction working set."""
    if energy.ndim != 1 or not energy.size:
        raise ValueError("expected a nonempty photon energy vector in eV")
    eps = _joint_permittivity(medium, energy)
    crossing = _crossing(passage, _DEPTH_MM)
    if np.all(eps.imag == 0):
        eps = eps.real
    # A nondispersive film shares its admittances across the entire tile.
    uniform = np.all(eps == eps[0])
    dielectric = xp.asarray(eps[:1] if uniform else eps)[:, None]
    photon = xp.asarray(energy)[:, None]
    # Keep one FFT plane at a time on CPU. On CUDA, amortize launches
    # over several energies while bounding storage independently of N.
    mode_budget = _NODES**2 * (1 if xp is np else 8)
    width = max(1, mode_budget // nx.size)
    for start in range(0, energy.size, width):
        tile = slice(start, start + width)
        field = _joint_modes(
            crossing,
            nx,
            ny,
            photon[tile],
            dielectric if uniform else dielectric[tile],
            thickness_mm=_DEPTH_MM,
            subdivisions=2,
            xp=xp,
        )
        yield tile, photon[tile], field


def _joint_downstream_spectrum(
    passage: Mapping[str, Any],
    medium: CherenkovMedium,
    energy_eV: np.ndarray,
    *,
    xp: Any = np,
) -> Any:
    """Downstream photons/eV per passage on NumPy or CuPy, shape (N,).

    Chi et al. (2025), Eq. (2). As in _joint_face_spectrum, integrate
    |A_s|² + |A_p|² against d(cos theta) dphi. No extra cosine factor.
    Uniform motion through vacuum gives zero.

    Validation: cherenkov-joint-face-energy
    """
    energy = np.asarray(energy_eV, dtype=float)
    directions, weights = hemisphere_directions(64, 24, forward=True)
    nx, ny = xp.asarray(directions[:, :2].T)
    weights = xp.asarray(weights)
    spectrum = xp.empty(energy.size, dtype=xp.float64)
    for tile, _, field in _field_tiles(passage, medium, energy, nx, ny, xp):
        spectrum[tile] = xp.sum(xp.abs(field) ** 2, axis=-1) @ weights
    return spectrum


def _pixel_widths(spacing, lower, upper, xp):
    """Signed FFT indices and physical widths of all intersected pixels in mm."""
    indices = np.arange(-_SIZE // 2, _SIZE // 2)
    axis = spacing * indices
    low, high = axis - spacing / 2, axis + spacing / 2
    if np.any(low[:, 0] > lower) or np.any(high[:, -1] < upper):
        raise ValueError("aperture outside sampled plane")
    widths = np.maximum(0, np.minimum(upper, high) - np.maximum(lower, low))
    keep = np.any(widths > 0, axis=0)
    return xp.asarray(indices[keep]), xp.asarray(widths[:, keep])


def _window_fields(components, kx, ky, x, y, xp):
    """Zero-padded inverse 2D FFT, evaluated only at needed output pixels."""
    # Signed indices put negative frequencies at the high end. Transform
    # x first while y still has only 128 modes, then pad y only for those
    # x pixels inside the rectangle. Both inverse transforms divide by SIZE.
    modes = xp.zeros((4, components.shape[1], _NODES, _SIZE), dtype=xp.complex128)
    modes[..., ky, kx] = components
    strip = xp.fft.ifft(modes, axis=-1)[..., x].swapaxes(-1, -2)
    padded = xp.zeros((*strip.shape[:-1], _SIZE), dtype=xp.complex128)
    half = _NODES // 2
    padded[..., :half] = strip[..., :half]
    padded[..., -half:] = strip[..., -half:]
    return xp.fft.ifft(padded, axis=-1)[..., y]


def _joint_window_spectrum(
    passage: Mapping[str, Any],
    medium: CherenkovMedium,
    energy_eV: np.ndarray,
    *,
    distance_um: float,
    xp: Any = np,
) -> Any:
    """Signed photons/eV through x=[0.25,2.25], y=[-2,2] µm, shape (N,).

    Chi et al. (2025), Eq. (2), and positive-frequency Poynting flux
    (Jackson, 3rd ed., §6.7). In vacuum dΩ = dnx dny / q. Propagate
    tangential electric and impedance-scaled magnetic components to the
    plane. Each inverse FFT carries (2/nodes)² * size² / wavelength.
    Uniform vacuum motion cancels before propagation. Weight edge pixels
    by their overlap area, retaining the sign of the normal flux.

    Validation: cherenkov-joint-slab-field
    """
    if isinstance(distance_um, (bool, np.bool_)) or distance_um not in (1, 2):
        raise ValueError("expected a downstream distance of 1 or 2 µm")
    energy = np.asarray(energy_eV, dtype=float)
    modes = np.fft.fftfreq(_NODES) * _NODES
    ix, iy = np.nonzero(modes[:, None] ** 2 + modes**2 < (_NODES / 2) ** 2)
    kx, ky = xp.asarray(modes[ix], dtype=xp.int64), xp.asarray(modes[iy], dtype=xp.int64)
    nx, ny = kx * (2 / _NODES), ky * (2 / _NODES)
    rho, hx, hy = _polar_basis(nx, ny, xp)
    q = xp.sqrt((1 - rho) * (1 + rho))
    spectrum = xp.empty(energy.size, dtype=xp.float64)
    for tile, photon, field in _field_tiles(passage, medium, energy, nx, ny, xp):
        spacing = (HC_EV_ANG * 1e-7 / energy[tile, None]) / (2 * _PADDING)
        x, dx = _pixel_widths(spacing, 0.00025, 0.00225, xp)
        y, dy = _pixel_widths(spacing, -0.002, 0.002, xp)
        wavelength = HC_EV_ANG * 1e-7 / photon
        phase = xp.exp(2j * np.pi * distance_um * 1e-3 * q / wavelength)
        s, p = field[..., 0], field[..., 1]
        components = phase * xp.stack(
            (-hy * s / q + hx * p, hx * s / q + hy * p, -hx * s - hy * p / q, -hy * s + hx * p / q)
        )
        planes = _window_fields(components, kx, ky, x, y, xp)
        ex, ey, bx, by = planes * (4 * _PADDING**2 / wavelength)[..., None]
        flux = (ex * by.conj() - ey * bx.conj()).real
        spectrum[tile] = xp.sum(dx[:, :, None] * flux * dy[:, None, :], axis=(-2, -1))
    return spectrum
