"""Direct plane quadrature for a crossing of a laterally infinite film.

Validation: cherenkov-sommerfeld-plane
"""

import numpy as np
import pytest

from pyrite.materials.crystal import HC_EV_ANG, M_E_EV
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from tests.montecarlo.spectrum.test_cherenkov_disk_rectangle import _BOUNDS_UM, _DISTANCES_UM
from tests.montecarlo.spectrum.test_cherenkov_slab_reciprocity import _polar_overlap
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import (
    _history_legs,
    _silica_pass,
    _slab_histories,
)

_DEPTH = 0.001


def _gauss(start, stop, count):
    nodes, weights = np.polynomial.legendre.leggauss(count)
    half = (stop - start) / 2
    return start + half * (nodes + 1), half * weights


def _axial_rule(order, shift, cutoff, propagating):
    """Weyl measure -dw on the outgoing branch for the silica film.

    Pass right of the guided poles. The propagating interval alone
    integrates a constant to one.
    Validation: cherenkov-sommerfeld-plane
    """
    if propagating:
        # Resolve rapid changes near grazing incidence.
        t, weight = _gauss(0, 1, 2 * order)
        return t**2, weight * (2 * t)
    corners = (1, shift, shift + 1.4j, 1.4j, cutoff * 1j)
    counts = (order, order, order // 3, order)
    parts = [_gauss(a, b, n) for a, b, n in zip(corners[:-1], corners[1:], counts, strict=True)]
    points, weights = np.concatenate(parts, axis=1)
    return points, -weights


def _plane_spectrum(
    *,
    index,
    energy_eV,
    legs,
    vacuum_betas,
    propagating=False,
    order=36,
    azimuths=112,
    window=24,
    shift=0.2,
    cutoff=3.0,
):
    """Signed outgoing photon equivalents/eV through each fixed rectangle.

    Chi et al. (2025), Eq. (2), and the Weyl expansion of the outgoing
    Green function. Near-normal forward crossing of a laterally infinite
    1 µm silica film, piecewise linear clock and position in mm. Subtract
    the uniform exiting charge field. Uniform vacuum motion gives zero.
    Validation: cherenkov-sommerfeld-plane
    """
    if not (0 < shift <= 0.3 and 1.4 < cutoff <= 5 and 1 <= index.real <= 1.5 and index.imag >= 0):
        raise ValueError("outside silica contour study")
    if any(leg[0][2] < 0.99 for leg in (legs[0], legs[-1])) or not all(
        0 < beta <= 0.75 for beta in vacuum_betas
    ):
        raise ValueError("requires forward near-normal exterior legs")
    wavelength = HC_EV_ANG * 1e-7 / energy_eV
    ik = 2j * np.pi / wavelength
    axial, dw = _axial_rule(order, shift, cutoff, propagating)
    w = np.repeat(axial, azimuths)
    rho = np.sqrt(1 - w**2)
    phi = np.tile(np.arange(azimuths) * (2 * np.pi / azimuths), len(axial))
    x, y = np.cos(phi), np.sin(phi)
    nx, ny = rho * x, rho * y
    _, complete = _polar_overlap(
        nx,
        ny,
        rho,
        w,
        x,
        y,
        index=index,
        energy_eV=energy_eV,
        thickness=_DEPTH,
        legs=legs,
        vacuum_betas=vacuum_betas,
        exit_upstream=False,
    )
    s, p = complete.T
    # Tangential projections of E and Z0 H. Keep the complex phase
    # through both integrations before forming the Poynting vector.
    fields = (w * x * p - y * s, w * y * p + x * s, -w * x * s - y * p, -w * y * s + x * p)
    left, right, bottom, top = np.array(_BOUNDS_UM) * 1e-3
    xs, wx = _gauss(left, right, window)
    ys, wy = _gauss(bottom, top, 2 * window)
    px = np.exp(ik * xs[:, None] * nx)
    py = np.exp(ik * ny[:, None] * ys)
    weights = np.repeat(dw, azimuths) * (2 * np.pi / (azimuths * wavelength))
    result = []
    for distance in _DISTANCES_UM:
        phase = weights * np.exp(ik * w * distance * 1e-3)
        ex, ey, hx, hy = ((px * (component * phase)) @ py for component in fields)
        result.append(wx @ (ex * hy.conj() - ey * hx.conj()).real @ wy)
    return np.array(result)


def _axial():
    beta = np.sqrt(1 - (1 + 230_000 / M_E_EV) ** -2)
    z = np.array([0.0, 0.0, 1.0])
    return [(z, z * _DEPTH, _DEPTH / beta, _DEPTH, _DEPTH / beta)], (beta, beta)


def test_vacuum_has_no_outgoing_field():
    legs, speeds = _axial()
    values = _plane_spectrum(index=1, energy_eV=2.25, legs=legs, vacuum_betas=speeds)
    np.testing.assert_allclose(values, 0, atol=1e-24)


def test_axial_plane_matches_independent_maxwell_mesh():
    medium = fused_silica_cherenkov_medium((1.5, 3.0))
    legs, speeds = _axial()
    inputs = dict(
        index=np.sqrt(medium.response.epsilon(2.25)), energy_eV=2.25, legs=legs, vacuum_betas=speeds
    )
    # Job 25629, 160 cells/µm. Allow 1% (one fifth of the study target)
    # for the discretization of the independent staggered Maxwell grid.
    full = _plane_spectrum(**inputs)
    # Forced Maxwell solution with radial Bessel projection, independently
    # evaluated in cherenkov-sommerfeld-plane. The two direct quadratures
    # agree to 5e-14 relative. Allow 1e-9 for platform and summation noise
    # while resolving the sub-percent effect of the excluded modes.
    np.testing.assert_allclose(full, [0.0006885926152545513, 0.0005144611865707503], rtol=1e-9)
    np.testing.assert_allclose(full, [0.0006930872347711955, 0.0005175039843761868], rtol=0.01)
    np.testing.assert_allclose(full, _plane_spectrum(**inputs, shift=0.15), rtol=1e-4)


def test_bent_path_matches_propagating_fft():
    medium, segments = _silica_pass(_DEPTH, 6)
    rows, histories = _slab_histories(segments, 6, _DEPTH)
    order, speeds, upstream = histories[3]
    assert len(order) == 8 and not upstream
    inputs = dict(
        index=np.sqrt(medium.response.epsilon(2.25)),
        energy_eV=2.25,
        legs=_history_legs(rows, order, 2),
        vacuum_betas=speeds,
    )
    # Job 25622, primary 4, 128 nodes and padding four. Reserve a tenth
    # of the study target for the two numerical plane integrations.
    prop = _plane_spectrum(**inputs, propagating=True)
    np.testing.assert_allclose(prop, [0.000644724881096305, 0.0005237316341569672], rtol=0.005)


def test_evanescent_polarization_at_half_wave():
    # q=3/4, k*d=4π/3. A single film half-wave transmits -1 and
    # reflects zero. See the independent endpoint calculation.
    energy = HC_EV_ANG * 1e-7 * 2 / (3 * _DEPTH)
    z = np.array([0.0, 0.0, 1.0])
    ct = 1.5 * _DEPTH
    u = np.array([1.25])
    _, full = _polar_overlap(
        u,
        u * 0,
        u,
        u * 0 + 0.75j,
        u * 0 + 1,
        u * 0,
        index=np.sqrt(17 / 8),
        energy_eV=energy,
        thickness=_DEPTH,
        legs=[(z, z * _DEPTH, ct, _DEPTH, ct)],
        vacuum_betas=(2 / 3, 2 / 3),
        exit_upstream=False,
    )
    scaled = full[0] * (2 * np.pi * np.sqrt(energy * 137.035999084))
    np.testing.assert_allclose(scaled, [0, -4 / 9 - 44j / 153], atol=1e-13, rtol=0)


def test_contour_refuses_unverified_poles_and_exterior_directions():
    legs, speeds = _axial()
    inputs = dict(energy_eV=2.25, legs=legs, vacuum_betas=speeds)
    with pytest.raises(ValueError, match="contour"):
        _plane_spectrum(index=1.8, **inputs)
    with pytest.raises(ValueError, match="contour"):
        _plane_spectrum(index=1.46, shift=0, **inputs)
    legs[0][0][:] = [0.6, 0, 0.8]
    with pytest.raises(ValueError, match="forward"):
        _plane_spectrum(index=1.46, **inputs)
