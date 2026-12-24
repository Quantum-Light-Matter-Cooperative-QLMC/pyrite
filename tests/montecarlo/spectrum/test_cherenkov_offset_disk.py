"""Azimuthal Maxwell modes for an off-axis crossing.

Validation: cherenkov-offset-disk
"""

from typing import NamedTuple

import numpy as np
import pytest
from scipy.sparse import bmat, diags, eye, kron
from scipy.sparse.linalg import spsolve
from scipy.special import iv, j1, kv

from pyrite.materials.crystal import ALPHA_FS, HC_EV_ANG
from tests.montecarlo.spectrum.test_cherenkov_disk import (
    _disk_flux,
    _normal_joint,
    _propagating_reference,
    _stretch,
    _study_flux,
)


def _difference(x):
    """Staggered derivative from nodes to intervals."""
    inv = 1 / np.diff(x)
    return diags([-inv, inv], [0, 1], shape=(len(inv), len(x)), format="csr")


def _radial_mode(r, m, source, b):
    """Vacuum line source with unit radial integral for one Fourier coefficient.

    Maxwell curls at axial difference symbol i b. The transverse Green
    function decays for b > 1. For nonzero order the axis is Dirichlet
    and a centered charge has no such component.

    Validation: cherenkov-offset-disk
    """
    mid = (r[1:] + r[:-1]) / 2
    first = int(m != 0)
    nodes = r[first:-1]
    grad = _difference(r)[:, first:-1]
    area = np.diff(np.r_[0, mid**2])[first:] / 2
    ring = mid * np.diff(r)
    azimuth = m / nodes if m else np.zeros_like(nodes)
    operator = grad.T @ diags(ring) @ grad + diags(area * (azimuth**2 + b**2 - 1))
    rhs = np.zeros(len(nodes))
    if source >= first:
        rhs[source - first] = 1
    g = spsolve(operator.tocsc(), rhs)
    # Er, Ez multiply cos(m phi), Ephi multiplies sin(m phi). These are
    # half the real-basis coefficients for m>0. Restore the pair in flux.
    radial = -b * (grad @ g)
    tangent = b * (azimuth * g)[1 - first :]
    axial = -1j * (b**2 - 1) * g
    return grad, ring, area, (radial, tangent, axial)


def _curl(r, z, m, grad):
    """Cylindrical curl on electric edges with zero outer tangential field.

    Maxwell curls, cos/sin basis as in _radial_mode. At order zero the
    meridional and azimuthal fields decouple. The axis has zero circumference.

    Validation: cherenkov-offset-disk
    """
    nr, nz = len(r) - 1, len(z) - 1
    mid = (r[:-1] + r[1:]) / 2
    dz = _difference(z)[:, 1:-1]
    angular = diags(m / r[1:-1], offsets=int(m == 0), shape=(nr - 1, grad.shape[1]))
    circulation = diags(1 / mid) @ _difference(r)[:, 1:-1] @ diags(r[1:-1])
    return bmat(
        [
            [None, -kron(dz, eye(nr - 1)), -kron(eye(nz), angular)],
            [kron(dz, eye(nr)), None, -kron(eye(nz), grad)],
            [kron(eye(nz - 1), diags(m / mid)), kron(eye(nz - 1), circulation), None],
        ],
        format="csr",
    )


class _ModeFields(NamedTuple):
    er: np.ndarray
    ep: np.ndarray
    ez: np.ndarray
    hr: np.ndarray
    hp: np.ndarray
    hz: np.ndarray
    drive: np.ndarray


def _scattered(r, z, eps, m, source, b, phase):
    """Solve curl curl E - epsilon E = (epsilon - 1) E_vac for one mode.

    Maxwell curls in k-scaled coordinates. The weighted transpose uses
    analytic continuation through the absorber, without conjugation.
    Unit permittivity gives zero scattered field.

    Validation: cherenkov-offset-disk
    """
    grad, ring, area, incident = _radial_mode(r, m, source, b)
    curl = _curl(r, z, m, grad)
    dz = np.diff(z)
    dual = (dz[1:] + dz[:-1]) / 2
    # Electric edges parallel to r, phi, z. Ez on axis exists only at m=0.
    side = area[int(m == 0) :]
    we = np.concatenate([np.kron(dual, ring), np.kron(dual, side), np.kron(dz, area)])
    wh = np.concatenate([np.kron(dz, side), np.kron(dz, ring), np.kron(dual, ring)])
    er = (eps[1:] + eps[:-1]) / 2
    ep = (er[:, :-1] + er[:, 1:]) / 2
    ez = (eps[:, :-1] + eps[:, 1:]) / 2
    if not m:
        ez = np.column_stack((eps[:, 0], ez))
    material = np.concatenate([er.ravel(), ep.ravel(), ez.ravel()])
    vacuum = np.concatenate([np.kron(phase[1 if i == 2 else 0], v) for i, v in enumerate(incident)])
    matrix = curl.T @ diags(wh) @ curl - diags(we * material)
    drive = we * (material - 1) * vacuum
    electric = spsolve(matrix.tocsc(), drive)
    magnetic = -1j * (curl @ electric)
    nz, nr = eps.shape
    split = er.size
    radial = electric[:split].reshape(er.shape)
    tangent = electric[split : split + ep.size].reshape(ep.shape)
    axial = electric[split + ep.size :].reshape(ez.shape)
    split = nz * (nr - 1)
    hr = magnetic[:split].reshape(nz, nr - 1)
    hp = magnetic[split : split + nz * nr].reshape(nz, nr)
    hz = magnetic[split + nz * nr :].reshape(nz - 1, nr)
    return _ModeFields(radial, tangent, axial, hr, hp, hz, drive)


def _flux(fields, h, planes, inner, outer, *, energy_eV=2):
    """Positive-frequency Parseval in photons/eV per signed Fourier order.

    Forward unit plane waves have positive normal Poynting flux.
    Validation: cherenkov-offset-disk
    """
    er, ep, hr, hp = fields.er, fields.ep, fields.hr, fields.hp
    cells = slice(inner, outer)
    nodes = slice(inner - 1, outer)
    magnetic = (hp[planes, cells] + hp[planes - 1, cells]) / 2
    radial = (hr[planes, nodes] + hr[planes - 1, nodes]) / 2
    first = (er[planes - 1, cells] * magnetic.conj()).real @ (np.arange(inner, outer) + 0.5)
    second = (ep[planes - 1, nodes] * radial.conj()).real * np.arange(inner, outer + 1)
    return 2 * ALPHA_FS / (np.pi * energy_eV) * h**2 * (first - np.trapezoid(second, axis=1))


def _offset_modes(radius, offset, resolution, max_mode, *, padding=1, index=1.46):
    """Signed scattered flux by absolute azimuthal order and observation plane.

    Maxwell curls (Jackson, Classical Electrodynamics, 3rd ed., §6.3),
    vacuum charge transform and positive-frequency Parseval. A straight
    electron at fixed transverse offset travels along +z at beta=0.8
    through a nonmagnetic dielectric disk in vacuum. At 2 eV the disk is
    one vacuum wavelength thick. All lengths in vacuum wavelengths.
    Radius None extends the film through the absorber. Collect through
    the disk-centered annulus [0.5, 2] at distances 1 and 2 beyond exit.
    Return photons/eV in each |m|=0,...,max_mode including both signs.
    Subtract the vacuum field before forming flux. Unit index gives zero,
    centered incidence excites only m=0. No heating or detector model.

    Validation: cherenkov-offset-disk
    """
    modes = _disk_modes(radius, offset, resolution, max_mode, padding, index, depth=1)
    flux = []
    for m, fields, _, end, _ in modes:
        planes = end + np.array([resolution, 2 * resolution])
        flux.append(
            (2 if m else 1)
            * _flux(fields, 2 * np.pi / resolution, planes, resolution // 2, 2 * resolution)
        )
    return np.array(flux)


def _disk_modes(
    radius, offset, resolution, max_mode, padding, index, *, depth, unit_wavelengths=1, beta=0.8
):
    """Yield scattered fields on the staggered grid, one order at a time.

    Uniform axial motion in a homogeneous disk. Maxwell curls in units
    of the current wavelength. Geometry and resolution use a common
    length unit spanning unit_wavelengths current vacuum wavelengths.
    Unit index leaves no contrast source.

    Validation: cherenkov-offset-disk
    """
    if not isinstance(resolution, int) or resolution < 8 or resolution % 2:
        raise ValueError("expected even resolution of at least eight")
    if not isinstance(max_mode, int) or max_mode < 0:
        raise ValueError("invalid mode cutoff")
    if not 0 <= offset < (radius if radius is not None else 2) or not 0 < index < np.inf:
        raise ValueError("expected positive index and offset inside disk")

    def mesh(x):
        if not np.isfinite(x) or abs(x * resolution - round(x * resolution)) > 1e-10:
            raise ValueError("geometry must align to mesh")
        return round(x * resolution)

    pad, source = mesh(padding), mesh(offset)
    if pad < 1:
        raise ValueError("missing absorber")
    h = 2 * np.pi * unit_wavelengths / resolution
    if not 0 < beta < 1 or not 0 < h < np.pi * beta:
        raise ValueError("expected a subluminal speed resolved by the axial mesh")
    b = 2 * np.sin(h / (2 * beta)) / h
    if b <= 1:
        raise ValueError("mesh must resolve the evanescent vacuum charge field")
    outer = 2 * resolution
    start = pad + resolution
    end = start + mesh(depth)
    edge = outer if radius is None else mesh(radius)
    nr = max(edge, outer) + resolution + pad
    nz = end + outer + resolution + pad
    r = _stretch(h * np.arange(nr + 1), 0, h * (nr - pad), h * pad)
    coord = h * (np.arange(nz + 1) - start)
    z = _stretch(coord, coord[pad], coord[-1 - pad], h * pad)
    phase = (np.exp(1j * coord[1:-1] / beta), np.exp(1j * (coord[:-1] + h / 2) / beta))
    eps = np.ones((nz, nr))
    eps[start:end, : nr if radius is None else edge] = index**2
    for m in range(max_mode + 1):
        yield m, _scattered(r, z, eps, m, source, b, phase), start, end, edge


def _translated_flux(radii, density, offset, samples=128, *, scale=1):
    """Average a translated axial flux density on the fixed annulus.

    Integrate in disk coordinates using the cosine rule. The profile
    includes 2 pi, so only the angular mean remains. A constant profile
    integrates to the same result for every displacement.

    Validation: cherenkov-offset-disk
    """
    phi = 2 * np.pi * np.arange(samples) / samples
    r = np.linspace(np.pi, 4 * np.pi, samples + 1) * scale
    x = 2 * np.pi * offset * scale
    distance = np.sqrt((r[:, None] - x) ** 2 + 2 * x * r[:, None] * (1 - np.cos(phi)))
    # Check the exact outer tangency in the same units as the profile grid.
    # The cosine-rule square root can round one ulp past the final knot.
    outer = (2 + abs(offset)) * 2 * np.pi * scale
    if distance.min() < radii[0] or outer > radii[-1]:
        raise ValueError("profile does not cover the translated aperture")
    return np.array(
        [np.trapezoid(r * np.interp(distance, radii, row).mean(axis=1), r) for row in density]
    )


def _translated_film(offset, resolution):
    """Translate the centered scalar Maxwell solution for an extended film.

    The uniform film has no preferred transverse origin. This control
    includes evanescent terms and cannot represent a finite rim.

    Validation: cherenkov-offset-disk
    """
    radii, density = _disk_flux(
        index=1.46,
        beta=0.8,
        energy_eV=2,
        radius=None,
        depth=1,
        distances=(1, 2),
        annulus=(0, 2.5),
        resolution=resolution,
        profile=True,
    )
    return _translated_flux(radii, density, offset)


def _translated_joint(offset, nodes, *, energy_eV=2, beta=0.8):
    """Translate the normal propagating field using the centered Hankel integral.

    As in _annular_flux, J1 supplies the radial E and azimuthal H transforms.
    With x=k r, the density per x dx has no remaining power of k.
    Hold depth, offset, annulus and distances fixed in units of the
    2 eV vacuum wavelength. At zero offset recover the centered result.

    Validation: cherenkov-offset-disk
    """
    theta = (np.arange(nodes) + 0.5) * np.pi / (2 * nodes)
    p, q = np.sin(theta), np.cos(theta)
    scale = energy_eV / 2
    wave = _normal_joint(p, energy_eV, HC_EV_ANG * 1e-7 / 2, beta)[:, 1]
    amplitude = (p * wave)[:, None] * np.exp(2j * np.pi * scale * q[:, None] * np.array([1, 2]))
    radii = np.linspace(0, 5 * np.pi, nodes + 1) * scale
    transform = j1(radii[:, None] * p) * (np.pi / (2 * nodes))
    electric = transform @ (q[:, None] * amplitude)
    magnetic = transform @ amplitude
    density = 2 * np.pi * (electric * magnetic.conj()).real.T
    return _translated_flux(radii, density, offset, samples=nodes // 4, scale=scale)


@pytest.mark.parametrize("m", [0, 1, 2])
@pytest.mark.parametrize("beta", [0.8, 0.98 / 1.46, 1 / 1.46, 1.02 / 1.46])
def test_displaced_vacuum(m, beta):
    # Modified Bessel expansion of K0 about the disk axis, away from
    # the charge ring. Test points on both sides of the source.
    h = 2 * np.pi / 256
    r = h * np.arange(1537)
    source = 64
    b = 2 * np.sin(h / (2 * beta)) / h
    _, _, _, (er, ep, ez) = _radial_mode(r, m, source, b)
    i = np.array([32, 128])
    a = np.sqrt(beta**-2 - 1)

    def green(x):
        return iv(m, a * np.minimum(x, r[source])) * kv(m, a * np.maximum(x, r[source]))

    expected = green(r[i])
    np.testing.assert_allclose(ez[i - int(m != 0)], -1j * a**2 * expected, rtol=0.002)
    np.testing.assert_allclose(ep[i - 1], m * expected / beta / r[i], rtol=0.002)
    np.testing.assert_allclose(er[i], -(green(r[i + 1]) - expected) / (beta * h), rtol=0.002)


def test_centered_and_vacuum():
    modes = _offset_modes(1, 0, 8, 1)
    # Different outer truncation after the absorbing stretch.
    np.testing.assert_allclose(modes[0], _study_flux(1, 8), rtol=0.001)
    np.testing.assert_array_equal(modes[1], 0)
    np.testing.assert_array_equal(_offset_modes(1, 0.25, 8, 1, index=1), 0)
    with pytest.raises(ValueError, match="align"):
        _offset_modes(1, 0.1, 8, 2)
    with pytest.raises(ValueError, match="inside disk"):
        _offset_modes(1, 1, 8, 2)


def test_translated_aperture():
    # Constant density is translation invariant. Check the area normalization
    # and reject any extrapolation beyond the sampled radial profile.
    radii = np.array([0, 5 * np.pi])
    np.testing.assert_allclose(_translated_flux(radii, np.ones((1, 2)), 0.25), 7.5 * np.pi**2)
    with pytest.raises(ValueError, match="cover"):
        _translated_flux(radii, np.ones((1, 2)), 1)
    np.testing.assert_allclose(_translated_joint(0, 512), _propagating_reference(1024), rtol=0.0003)


def test_translated_aperture_at_profile_boundary():
    # At offset L/2 the farthest point lies exactly on the last radial knot.
    for scale in np.linspace(0.75, 1.25, 17):
        radii = np.array([0, 5 * np.pi]) * scale
        density = np.ones((1, 2))
        got = _translated_flux(radii, density, 0.5, scale=scale)
        np.testing.assert_allclose(got, 7.5 * np.pi**2 * scale**2, rtol=1e-14)
        radii[-1] = np.nextafter(radii[-1], 0)
        with pytest.raises(ValueError, match="cover"):
            _translated_flux(radii, density, 0.5, scale=scale)


def test_offset_film_translation_and_rim():
    # Both independent discretizations have second-order differences.
    # Require the mismatch to at least halve on doubling resolution.
    def compare(cells):
        modes = _offset_modes(None, 0.25, cells, 4)
        return np.abs(modes.sum(axis=0) / _translated_film(0.25, cells) - 1)

    coarse = compare(8)
    fine = compare(16)
    assert np.all(fine < coarse / 2)
    assert np.all(fine < 0.01)
    # Finite rim, nonzero order. Omitting the pair changes the result
    # substantially. This coarse check establishes no accuracy threshold.
    disk = _offset_modes(1, 0.25, 8, 4)
    assert np.all(disk[1] > 0.1 * disk[0])
    assert np.all(np.abs(disk[-1]) < 0.001 * disk.sum(axis=0))


@pytest.mark.parametrize(
    ("photon", "expected"),
    [
        (1.5, [0.0010883589748501, 0.0005943928047513]),
        (2.5, [0.0017360421364811, 0.0009370430714972]),
    ],
)
def test_displaced_joint_at_band_edges(photon, expected):
    # Independent reciprocal wave and charge-centered circle differences,
    # cherenkov-offset-disk, "Fixed physical aperture over a band".
    # Allow 0.01% for midpoint propagation and radial interpolation,
    # well below the 5% physical study target.
    np.testing.assert_allclose(_translated_joint(0.25, 512, energy_eV=photon), expected, rtol=1e-4)


def test_displaced_joint_against_finite_disk_band():
    # Independent Maxwell reference, job 25285 at 8d095372838d, 96 cells/L.
    # Sum orders 0..6 on the same nine energies and annulus as the film.
    # Apply the 5% study target separately to each plane's photon count.
    # This does not qualify individual energies (see cherenkov-offset-disk).
    disk_photons = np.array([0.00140580, 0.00077994])
    grid = np.linspace(1.5, 2.5, 9)
    spectra = [_translated_joint(0.25, 512, energy_eV=e) for e in grid]
    np.testing.assert_allclose(np.trapezoid(spectra, grid, axis=0), disk_photons, rtol=0.05)
