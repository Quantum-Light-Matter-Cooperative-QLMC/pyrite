"""Axisymmetric Maxwell reference for a finite dielectric disk.

Validation: cherenkov-finite-disk
"""

import numpy as np
import pytest
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.special import k0, k1

from pyrite.materials.crystal import ALPHA_FS, HC_EV_ANG, M_E_EV
from pyrite.montecarlo.spectrum._cherenkov_field import _joint_slab_field
from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM
from tests.montecarlo.spectrum.test_cherenkov_slab import _medium
from tests.montecarlo.spectrum.test_cherenkov_slab_reciprocity import (
    _annular_flux,
    _normal_plane_annulus,
    _reciprocal_current_overlap,
)
from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows


def _stretch(x, left, right, width):
    """Integrate a quadratic imaginary stretch in the absorbing layers."""
    return x + 4j * (np.maximum(x - right, 0) ** 3 - np.maximum(left - x, 0) ** 3) / (3 * width**2)


def _radial(r):
    """Coefficients of (1/r) d(r H_phi)/dr at radial faces.

    Stokes' circulation on the first half-cell gives 2 H_phi/r_mid.
    The outer ghost field vanishes beyond the absorbing layer.

    Validation: cherenkov-finite-disk
    """
    mid = (r[1:] + r[:-1]) / 2
    width = np.diff(np.r_[0, mid, 2 * r[-1] - mid[-1]])
    plus = np.r_[2 / mid[0], mid[1:] / (r[1:-1] * width[1:-1]), 0]
    minus = np.r_[0, mid / (r[1:] * width[1:])]
    return plus, minus


def _vacuum(r, h, beta):
    """Discrete vacuum solution of curl curl H - H = curl J.

    H in q k/(2 pi), coordinates in 1/k. The Fourier current has
    transverse integral 2 pi and phase exp(i z/beta). The centered
    axial difference therefore has symbol i b. For zero current the
    decaying solution is zero.

    Validation: cherenkov-finite-disk
    """
    plus, minus = _radial(r)
    dr = np.diff(r)
    b = 2 * np.sin(h / (2 * beta)) / h
    diag = (plus[:-1] + minus[1:]) / dr + b * b - 1
    matrix = diags([-minus[1:-1] / dr[1:], diag, -plus[1:-1] / dr[:-1]], [-1, 0, 1], format="csc")
    current = 8 / h**2
    rhs = np.zeros_like(diag)
    rhs[0] = current / h
    field = spsolve(matrix, rhs)
    axial = plus * np.r_[field, 0] - minus * np.r_[0, field]
    axial[0] -= current
    return -1j * b * field, axial


def _operator(r, z, radial_inv, axial_inv):
    """Staggered curl (epsilon^-1 curl H) - H in stretched coordinates.

    Maxwell, azimuthal H only. In uniform vacuum the two axial
    neighbours have coefficients -1/h² away from the absorbing layers.

    Validation: cherenkov-finite-disk
    """
    plus, minus = _radial(r)
    nr = len(r) - 1
    dz = np.diff(z)[:, None]
    dr = np.diff(r)[None, :]
    mid = (z[1:] + z[:-1]) / 2
    vertical = radial_inv / np.diff(np.r_[2 * z[0] - mid[0], mid, 2 * z[-1] - mid[-1]])[:, None]
    diag = (vertical[1:] + vertical[:-1]) / dz - 1
    diag += (axial_inv[:, :-1] * plus[:-1] + axial_inv[:, 1:] * minus[1:]) / dr
    lower = -axial_inv[:, :-1] * minus[:-1] / dr
    upper = -axial_inv[:, 1:] * plus[1:] / dr
    return diags(
        [
            (-vertical[1:-1] / dz[1:]).ravel(),
            lower.ravel()[1:],
            diag.ravel(),
            upper.ravel()[:-1],
            (-vertical[1:-1] / dz[:-1]).ravel(),
        ],
        [-nr, -1, 0, 1, nr],
        format="csc",
    )


def _disk_flux(
    *,
    index,
    beta,
    energy_eV,
    radius,
    depth,
    distances,
    annulus,
    resolution,
    padding=1,
    profile=False,
):
    """Return scattered net axial flux in photons/eV for each downstream plane.

    Maxwell curl equations (Jackson, Classical Electrodynamics, 3rd ed.,
    §6.3), vacuum point-charge field of optical-finite-boundary-field,
    positive-frequency Parseval. All lengths in vacuum wavelengths.
    Straight constant-speed electron along +z through the axis of a
    nonmagnetic dielectric cylinder in vacuum. Exclude the vacuum charge
    field before taking the flux. Unit index gives zero. Resolve the
    sidewall, faces and aperture on the mesh. No material heating estimate.
    With radius=None the film continues through the radial absorber.

    Validation: cherenkov-finite-disk
    """
    if radius is not None and not 0 < radius < np.inf:
        raise ValueError("expected positive radius")
    if not 0 < energy_eV < np.inf or resolution <= 0:
        raise ValueError("expected positive photon energy and resolution")
    h = 2 * np.pi / resolution
    if not 0 < beta < 1 or 2 * np.sin(h / (2 * beta)) <= h or h / beta >= np.pi:
        raise ValueError("mesh must resolve the evanescent vacuum charge field")
    if not (0 <= annulus[0] < annulus[1] and min(distances) > 0 and depth > 0 and padding > 0):
        raise ValueError("invalid geometry")

    def mesh(x):
        if not np.isclose(x * resolution, round(x * resolution), rtol=0, atol=1e-10):
            raise ValueError("geometry must align to mesh")
        return round(x * resolution)

    inner, outer = map(mesh, annulus)
    pad = mesh(padding)
    start = pad + resolution
    end = start + mesh(depth)
    planes = end + np.array([mesh(x) for x in distances])
    edge = outer if radius is None else mesh(radius)
    nr = max(edge, outer) + resolution + pad
    nz = max(planes) + resolution + pad
    r = _stretch(h * np.arange(nr + 1), 0, h * (nr - pad), h * pad)
    z = _stretch(
        h * (np.arange(nz + 1) - start), h * (pad - start), h * (nz - pad - start), h * pad
    )
    eps = np.ones((nz, nr), complex)
    eps[start:end, : nr if radius is None else edge] = index**2
    # Tangential electric fields share a dual cell across each interface.
    radial_inv = 2 / (np.vstack((eps[:1], eps)) + np.vstack((eps, eps[-1:])))
    axial_inv = 2 / (np.column_stack((eps[:, :1], eps)) + np.column_stack((eps, eps[:, -1:])))
    sr, sz = _vacuum(r, h, beta)
    # Contrast source curl [(1-1/eps)(curl H_vac - J)] inside the disk.
    coord = h * (np.arange(nz + 1) - start)
    radial = (1 - radial_inv) * sr * np.exp(1j * coord[:, None] / beta)
    axial = (1 - axial_inv) * sz * np.exp(1j * (coord[:-1, None] + h / 2) / beta)
    rhs = np.diff(radial, axis=0) / np.diff(z)[:, None] - np.diff(axial, axis=1) / np.diff(r)
    matrix = _operator(r, z, radial_inv, axial_inv)
    field = spsolve(matrix, rhs.ravel()).reshape(nz, nr)
    above, below = field[planes, inner:outer], field[planes - 1, inner:outer]
    electric = -1j * (above - below) / h
    magnetic = (above + below) / 2
    radii = (np.arange(inner, outer) + 0.5) * h
    density = 2 * ALPHA_FS / (np.pi * energy_eV) * (electric * magnetic.conj()).real
    if profile:
        # Radial coordinate in 1/k and density per r dr, already integrated over azimuth.
        return radii, density
    return h * (density @ radii)


def _study_flux(radius, resolution, padding=1, index=1.46, *, energy_eV=2):
    # Physical dimensions are multiples of the 2 eV wavelength. The solver
    # takes lengths in wavelengths at the current energy, including for the rim.
    scale = energy_eV / 2
    return _disk_flux(
        index=index,
        beta=0.8,
        energy_eV=energy_eV,
        radius=None if radius is None else scale * radius,
        depth=scale,
        distances=(scale, 2 * scale),
        annulus=(0.5 * scale, 2 * scale),
        resolution=resolution,
        padding=padding,
    )


def _propagating_reference(nodes, *, energy_eV=2):
    wavelength = HC_EV_ANG * 1e-7 / 2
    return np.array(
        [
            _normal_plane_annulus(
                wavelength / 2,
                2 * wavelength,
                distance * wavelength,
                beta=0.8,
                thickness_mm=wavelength,
                nodes=nodes,
                energy_eV=energy_eV,
            )[1]
            for distance in (1, 2)
        ]
    )


def _normal_passage(depth, beta):
    kinetic = (1 / np.sqrt(1 - beta**2) - 1) * M_E_EV * 1e-3
    return _rows(
        [kinetic],
        [kinetic],
        depth * 1e7,
        t_start_ang=np.zeros(1),
        event_kind=np.array([EVENT_EXIT_BOTTOM]),
    )


def _normal_joint(p, energy_eV, depth, beta):
    return _joint_slab_field(
        _normal_passage(depth, beta),
        _medium(1.46),
        p,
        np.zeros_like(p),
        energy_eV=energy_eV,
        thickness_mm=depth,
        subdivisions=1,
    )


@pytest.mark.parametrize("energy_eV", [1.5, 2, 2.5])
def test_propagating_reference_matches_joint(energy_eV):
    # Match the complex p wave on every node of the annulus propagation.
    beta = 0.8
    depth = HC_EV_ANG * 1e-7 / 2
    p = np.sin((np.arange(2048) + 0.5) * np.pi / 4096)
    direction = np.array([0.0, 0.0, 1.0])
    ct = depth / beta
    _, reference = _reciprocal_current_overlap(
        p,
        np.zeros_like(p),
        index=1.46,
        energy_eV=energy_eV,
        thickness=depth,
        legs=[(direction, depth * direction, ct, depth, ct)],
        vacuum_betas=(beta, beta),
    )
    joint = _normal_joint(p, energy_eV, depth, beta)
    np.testing.assert_allclose(joint, reference, rtol=1e-9, atol=1e-12)


def test_joint_band_against_finite_disks():
    # checks.cherenkov_joint_692 --disk-band at 211d1ba74271, job 24753.
    # Signed scattered photons per crossing. Rows are film and radii L, 2L,
    # 4L. Columns are distances L and 2L. Mesh 128, one wavelength absorber.
    maxwell = np.array(
        [
            [0.001440414987, 0.000788923828],
            [0.001541553380, 0.000825708888],
            [0.001436191102, 0.000793864470],
            [0.001440703879, 0.000789858376],
        ]
    )
    depth = HC_EV_ANG * 1e-7 / 2
    energies = np.linspace(1.5, 2.5, 17)
    nodes = 1024
    theta = (np.arange(nodes) + 0.5) * np.pi / (2 * nodes)
    p, q = np.sin(theta), np.cos(theta)
    spectra = []
    for energy in energies:
        wave = _normal_joint(p, energy, depth, 0.8)[:, 1:2]
        k = 2 * np.pi * energy / (HC_EV_ANG * 1e-7)
        spectra.append(
            [
                _annular_flux(wave, p, q, k, depth / 2, 2 * depth, distance)[0]
                for distance in (depth, 2 * depth)
            ]
        )
    photons = np.trapezoid(spectra, energies, axis=0)
    # Pin the propagating calculation separately. Doubling the angular and
    # radial resolution changed each reciprocal spectral sample by < 0.003%.
    np.testing.assert_allclose(photons, [0.001471092601, 0.000782297036], rtol=5e-5)
    # The 5% study cut classifies these discrete comparisons only. Mesh
    # sensitivity alone exceeds the margin for the smallest disk at 2L.
    within = np.abs(photons / maxwell - 1) <= 0.05
    np.testing.assert_array_equal(within, [[True, True], [True, False], [True, True], [True, True]])
    # Passing the band integral can hide a spectral miss for radius 2L
    # at distance L (2.125 eV, reference in photons/eV).
    assert spectra[10][0] > 1.05 * 0.001494295524


def test_fixed_disk_band_geometry():
    # At 1.5 eV the 2 eV reference length occupies 12 cells at resolution 16.
    expected = _disk_flux(
        index=1.46,
        beta=0.8,
        energy_eV=1.5,
        radius=1.5,
        depth=0.75,
        distances=(0.75, 1.5),
        annulus=(0.375, 1.5),
        resolution=16,
    )
    np.testing.assert_allclose(_study_flux(2, 16, energy_eV=1.5), expected)
    # The same dimensionless geometry at 2 eV gives the same E dN/dE.
    w = HC_EV_ANG * 1e-7 / 2
    scaled = np.array(
        [
            _normal_plane_annulus(
                0.375 * w, 1.5 * w, d * w, beta=0.8, thickness_mm=0.75 * w, nodes=256
            )[1]
            for d in (0.75, 1.5)
        ]
    )
    np.testing.assert_allclose(1.5 * _propagating_reference(256, energy_eV=1.5), 2 * scaled)


def test_vacuum_charge_profile():
    # Independent continuum K0/K1 transform in optical-finite-boundary-field.
    h = 2 * np.pi / 128
    r = h * np.arange(513)
    beta = 0.8
    b = np.sqrt(beta**-2 - 1)
    sr, sz = _vacuum(r, h, beta)
    i = np.array([16, 32, 64])
    np.testing.assert_allclose(1j * sr[i], b / beta * k1(b * (r[i] + h / 2)), rtol=0.003)
    np.testing.assert_allclose(sz[i], -b * b * k0(b * r[i]), rtol=0.003)


def test_disk_vacuum_and_alignment():
    np.testing.assert_array_equal(_study_flux(1, 8, index=1), [0, 0])
    with pytest.raises(ValueError, match="radius"):
        _study_flux(-1, 8)
    with pytest.raises(ValueError, match="align"):
        _study_flux(1.01, 8)


@pytest.mark.slow
def test_disk_refinement():
    coarse = _study_flux(2, 16)
    middle = _study_flux(2, 24)
    fine = _study_flux(2, 32)
    padded = _study_flux(2, 32, padding=1.5)
    film = _study_flux(None, 32)
    assert np.all(film > 0)
    assert np.all(fine > 0)
    np.testing.assert_allclose(fine, padded, rtol=0.005)
    # Vacuum propagation alone is not an independent finite-edge anchor.
    reference = _propagating_reference(1024)
    np.testing.assert_allclose(reference, _propagating_reference(2048), rtol=0.0005)
    assert np.all(np.abs(fine - middle) < np.abs(middle - coarse))
