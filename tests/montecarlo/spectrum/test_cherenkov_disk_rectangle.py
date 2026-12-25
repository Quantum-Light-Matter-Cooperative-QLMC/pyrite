"""Rectangular acceptance for an axisymmetric Maxwell solution.

Validation: cherenkov-disk-rectangle
"""

import numpy as np
import pytest

from pyrite.materials.crystal import HC_EV_ANG
from tests.montecarlo.spectrum.test_cherenkov_disk import _disk_flux

_BOUNDS_UM = (0.25, 2.25, -2.0, 2.0)
_DISTANCES_UM = (1.0, 2.0)


def _rectangle_from_rings(edges, density, bounds):
    """Integrate signed scattered flux over a rectangle, in photons/eV.

    Positive-frequency Parseval as in cherenkov-finite-disk (Jackson
    §6.3). Coordinates are scaled by vacuum k. Each density per s ds
    (s = k times the physical radius)
    already contains 2 pi for the full azimuth. Hold it constant within
    each ring and weight by overlap area divided by 2 pi. A constant
    profile gives the same weight per unit area for every mesh.

    Validation: cherenkov-disk-rectangle
    """
    xlo, xhi, ylo, yhi = bounds
    if not (0 <= xlo < xhi and yhi > 0 and ylo == -yhi):
        raise ValueError("expected rectangle at positive x symmetric about y=0")
    if (
        edges.ndim != 1
        or edges.size < 2
        or edges[0] != 0
        or not np.isfinite(edges).all()
        or not np.all(np.diff(edges) > 0)
        or edges[-1] < np.hypot(xhi, yhi)
    ):
        raise ValueError("radial grid must cover the rectangle")
    if density.ndim != 2 or density.shape[1] != len(edges) - 1 or not np.isfinite(density).all():
        raise ValueError("expected a finite density per plane and ring")

    def cumulative(x):
        # First-quadrant disk area inside [0,x] by [0,yhi].
        # Integrate the rectangle height up to the circle crossing,
        # then the circle height up to the rightmost covered point.
        end = np.minimum(edges, x)
        split = np.minimum(end, np.sqrt(np.maximum(edges**2 - yhi**2, 0)))

        def primitive(t):
            angle = np.arcsin(np.divide(t, edges, out=np.zeros_like(t), where=edges > 0))
            return (t * np.sqrt(np.maximum(edges**2 - t**2, 0)) + edges**2 * angle) / 2

        return yhi * split + (primitive(end) - primitive(split))

    area = 2 * (cumulative(xhi) - cumulative(xlo))
    return density @ np.diff(area) / (2 * np.pi)


def _disk_rectangle(*, energy_eV, index, beta, radius_um, cells_per_um, padding_um=1):
    """Scattered photons/eV at the two silica study planes for axial motion.

    Use the cherenkov-finite-disk Maxwell solution (Jackson §6.3) with
    the micrometre as the length unit. One unit spans E/(hc) wavelengths
    with hc in eV µm. Retain the centered constant-speed path and signed
    flux. Unit index gives zero on both planes.

    Validation: cherenkov-disk-rectangle
    """
    wavelengths = energy_eV / (HC_EV_ANG * 1e-4)
    # Four micrometres covers the farthest corner at just over 3 µm.
    radii, density = _disk_flux(
        index=index,
        beta=beta,
        energy_eV=energy_eV,
        radius=radius_um,
        depth=1,
        distances=_DISTANCES_UM,
        annulus=(0, 4),
        resolution=cells_per_um,
        padding=padding_um,
        profile=True,
        unit_wavelengths=wavelengths,
    )
    k = 2 * np.pi * wavelengths
    edges = np.arange(len(radii) + 1) * (k / cells_per_um)
    return _rectangle_from_rings(edges, density, np.array(_BOUNDS_UM) * k)


def test_signed_rectangle_and_partial_rings():
    edges = np.array([0, 0.25, 1, 2, 3, 4, 5], dtype=float)
    # Unscaled density of +/- one photon per unit area. The rectangle
    # excludes the axis, has area 8, and extends slightly past radius 3.
    density = np.array([[1.0], [-1.0]]) * np.ones((1, 6)) * (2 * np.pi)
    result = _rectangle_from_rings(edges, density, _BOUNDS_UM)
    np.testing.assert_allclose(result, [8, -8], atol=1e-14, rtol=0)
    areas = _rectangle_from_rings(edges, np.eye(6) * (2 * np.pi), _BOUNDS_UM)
    # At radius one only the circular segment beyond x=1/4 contributes.
    assert areas[1] == pytest.approx(np.arccos(0.25) - 0.25 * np.sqrt(1 - 0.25**2))
    assert areas[0] == areas[-1] == 0
    assert np.all(areas[1:-1] > 0)
    with pytest.raises(ValueError, match="cover"):
        _rectangle_from_rings(edges[:-2], density[:, :-2], _BOUNDS_UM)
    with pytest.raises(ValueError, match="symmetric"):
        _rectangle_from_rings(edges, density, (0, 1, -1, 2))


def test_rectangle_vacuum_limit():
    result = _disk_rectangle(energy_eV=3, index=1, beta=0.72, radius_um=2, cells_per_um=16)
    np.testing.assert_array_equal(result, 0)


def test_fixed_mesh_matches_wavelength_coordinates():
    # When the wavelength is one micrometre both mesh conventions coincide.
    energy = HC_EV_ANG * 1e-4
    options = dict(index=1.46, beta=0.72, energy_eV=energy)
    cells = 16
    radii, density = _disk_flux(
        **options,
        radius=2,
        depth=1,
        distances=(1, 2),
        annulus=(0, 4),
        resolution=cells,
        profile=True,
    )
    step = 2 * np.pi / cells
    edges = np.r_[0, radii + step / 2]
    expected = _rectangle_from_rings(edges, density, np.array(_BOUNDS_UM) * (2 * np.pi))
    actual = _disk_rectangle(**options, radius_um=2, cells_per_um=cells)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


def test_right_half_of_each_complete_ring():
    # Rectangle includes the right half of the first two rings. Each
    # weight is half the integral of s ds, including the cell at zero.
    edges = np.array([0.0, 0.2, 1, 2])
    areas = _rectangle_from_rings(edges, np.eye(3), (0, 1, -1, 1))
    np.testing.assert_allclose(areas[:2], np.diff(edges[:3] ** 2) / 4, rtol=1e-14)


@pytest.mark.parametrize("energy", [1.5, 3.0])
def test_physical_profile_covers_the_same_rectangle(monkeypatch, energy):
    from tests.montecarlo.spectrum import test_cherenkov_disk_rectangle as aperture

    # A uniform areal density of one photon/eV/µm² must yield eight
    # photons/eV at either wavelength in the fixed 2 × 4 µm aperture.
    k = 2 * np.pi * energy * 1e4 / HC_EV_ANG

    def uniform(**kwargs):
        assert kwargs["energy_eV"] == energy
        assert kwargs["unit_wavelengths"] == pytest.approx(k / (2 * np.pi))
        assert kwargs["distances"] == (1, 2) and kwargs["depth"] == 1
        assert kwargs["radius"] == 4 and kwargs["padding"] == 1
        assert kwargs["resolution"] == 64 and kwargs["profile"]
        radii = (np.arange(256) + 0.5) * k / 64
        return radii, np.full((2, 256), 2 * np.pi / k**2)

    monkeypatch.setattr(aperture, "_disk_flux", uniform)
    actual = _disk_rectangle(energy_eV=energy, index=1.46, beta=0.72, radius_um=4, cells_per_um=64)
    np.testing.assert_allclose(actual, [8, 8], rtol=1e-14)


def test_signed_profile_against_independent_ray_integral():
    # Piecewise angular integration in cherenkov-disk-rectangle.
    # Allow roundoff in the differences of cumulative disk areas
    # and the independently tabulated result rounded to 15 decimals.
    edges = np.array([0, 0.7, 1.9, 2.1, 2.8, 3.2])
    density = np.array([[-2, 1, -4, 0.5, 3]])
    result = _rectangle_from_rings(edges, density, _BOUNDS_UM)
    np.testing.assert_allclose(result, [0.044174624298935], rtol=0, atol=1e-14)
