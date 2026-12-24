"""Energy radiated in a finite lossless dielectric disk crossing.

Validation: cherenkov-disk-energy
"""

import numpy as np
import pytest

from pyrite.materials.crystal import ALPHA_FS
from tests.montecarlo.spectrum.test_cherenkov_offset_disk import _disk_modes, _flux


def _disk_energy_modes(
    radius, offset, resolution, max_mode, *, energy_eV=2, index=1.46, clearance=0.5, padding=1
):
    """Return spectral energy per crossing by absolute azimuthal order.

    Maxwell curls and Poynting balance (Jackson, Classical Electrodynamics,
    3rd ed., §§6.3, 6.7), positive-frequency Parseval. Uniform +z motion at
    beta=0.8 in vacuum and through a finite, real-index nonmagnetic disk.
    Disk thickness L is the 2 eV vacuum wavelength. Radius, offset and the
    clearance of a concentric closed cylinder beyond both faces and rim
    are in L. Padding in current vacuum wavelengths. Resolution in cells
    per current wavelength. Subtract the vacuum charge field first.
    Columns give signed outward scattered flux upstream, downstream and
    laterally, and a volume work check, in eV/eV for each absolute order
    0 through max_mode (including both signs). Sum only the first three
    columns for total radiation. Unit index gives zero. The total should
    be independent of clearance. No lossy response or feedback bound.

    Validation: cherenkov-disk-energy
    """
    if radius is None or not np.isfinite(radius) or not np.isrealobj(index):
        raise ValueError("expected a finite disk and real lossless index")
    if not 0 < energy_eV < np.inf or not 0 < clearance < np.inf:
        raise ValueError("expected positive finite energy and clearance")
    scale = energy_eV / 2
    gap = clearance * scale * resolution
    if not 1 <= gap < resolution or abs(gap - round(gap)) > 1e-10:
        raise ValueError("clearance must align to mesh and fit inside the vacuum buffer")
    gap = round(gap)
    modes = _disk_modes(
        radius * scale, offset * scale, resolution, max_mode, padding, index, depth=scale
    )
    h = 2 * np.pi / resolution
    return np.array([_energy_order(*mode, gap, h) for mode in modes])


def _energy_order(m, fields, start, end, edge, gap, h):
    """Signed caps, wall and volume work including both signs for m > 0.

    Validation: cherenkov-disk-energy
    """
    faces = _outward(fields, start - gap, end + gap, edge + gap, m, h)
    # Interior work uses the existing volume weights in the source vector.
    work = np.vdot(
        fields.drive, np.concatenate([fields.er.ravel(), fields.ep.ravel(), fields.ez.ravel()])
    ).imag
    return (2 * ALPHA_FS / np.pi) * (2 if m else 1) * np.array([*faces, work])


def _paired_disk_modes(cells, max_mode, *, energy_eV, offset=0.25, padding=1, radius=2, beta=0.8):
    """Measure two annular spectra and closed energy on the same fields.

    Use the lossless radius-2L or radius-3L crossing of _disk_energy_modes with n=1.46
    and the two planes of _offset_modes. All distances, including vacuum
    buffers and absorber, are in L (the 2 eV wavelength), with cells per L.
    In k-scaled coordinates one L spans 2 pi times E/(2 eV). Positive-
    frequency Parseval gives photons/eV for the annuli and eV/eV for
    each energy column. At 2 eV recover both separate calculations.

    Validation: cherenkov-offset-disk, cherenkov-disk-energy
    """
    if not 1.5 <= energy_eV <= 2.5:
        raise ValueError("expected study energy in [1.5, 2.5] eV")
    scale = energy_eV / 2
    if radius not in (2, 3):
        raise ValueError("expected disk radius 2L or 3L")
    modes = _disk_modes(
        radius, offset, cells, max_mode, padding, 1.46, depth=1, unit_wavelengths=scale, beta=beta
    )
    h = 2 * np.pi * scale / cells
    flux, energy = [], []
    for m, fields, start, end, edge in modes:
        planes = end + np.array([cells, 2 * cells])
        order = _flux(fields, h, planes, cells // 2, 2 * cells, energy_eV=energy_eV)
        flux.append((2 if m else 1) * order)
        energy.append(_energy_order(m, fields, start, end, edge, cells // 2, h))
    return np.array(flux), np.array(energy)


def _outward(fields, lo, hi, wall, m, h):
    """Discrete Maxwell surface term for a vacuum cylinder in k-scaled units.

    Average the two summation-by-parts traces. A forward plane wave
    leaves the upper cap and enters the lower one. At the axis the
    azimuthal edge has zero length.

    Validation: cherenkov-disk-energy
    """
    planes = np.array([lo, hi])
    er = fields.er[planes - 1, :wall]
    ep = fields.ep[planes - 1, :wall]
    hp = (fields.hp[planes - 1, :wall] + fields.hp[planes, :wall]) / 2
    hr = (fields.hr[planes - 1, :wall] + fields.hr[planes, :wall]) / 2
    axial = (er * hp.conj()).real @ (np.arange(wall) + 0.5)
    weights = np.arange(1, wall + 1, dtype=float)
    weights[-1] /= 2
    axial -= (ep * hr.conj()).real @ weights

    # Ez includes the axis only at m=0. The radial difference in
    # curl(E)_phi carries the magnetic half-cell radius in its measure.
    ep = fields.ep[lo - 1 : hi, wall - 1]
    hz = (fields.hz[lo - 1 : hi, wall - 1] + fields.hz[lo - 1 : hi, wall]) / 2
    ez = fields.ez[lo:hi, wall - int(m != 0)]
    rhp = ((wall - 0.5) * fields.hp[lo:hi, wall - 1] + (wall + 0.5) * fields.hp[lo:hi, wall]) / 2
    radial = wall * np.trapezoid((ep * hz.conj()).real) - np.vdot(rhp, ez).real
    return -(h**2) * axial[0], h**2 * axial[1], h**2 * radial


def test_closed_cylinder_balance():
    near = _disk_energy_modes(1, 0.25, 8, 3, clearance=0.25)
    far = _disk_energy_modes(1, 0.25, 8, 3, clearance=0.75)
    for result in (near, far):
        # Discrete summation by parts holds to sparse solve roundoff.
        # A missed cylindrical half-cell weight fails at percent scale.
        assert np.all(result[:, 3] > 0)
        np.testing.assert_allclose(result[:, :3].sum(axis=1), result[:, 3], rtol=1e-10)
    assert not np.allclose(near[:, 2], far[:, 2])
    np.testing.assert_allclose(near[:, :3].sum(axis=1), far[:, :3].sum(axis=1), rtol=1e-10)


@pytest.mark.parametrize("energy", [1.5, 2.5])
def test_centered_cap_matches_scalar_solver(energy):
    from tests.montecarlo.spectrum.test_cherenkov_disk import _disk_flux

    # Match the downstream cap to the separate azimuthal H solve in
    # photons/eV. Only the truncation beyond the absorber differs.
    scale = energy / 2
    result = _disk_energy_modes(1, 0, 16, 1, energy_eV=energy)
    scalar = _disk_flux(
        index=1.46,
        beta=0.8,
        energy_eV=energy,
        radius=scale,
        depth=scale,
        distances=(0.5 * scale,),
        annulus=(0, 1.5 * scale),
        resolution=16,
    )
    np.testing.assert_allclose(result[0, 1], energy * scalar[0], rtol=0.001)
    np.testing.assert_array_equal(result[1], 0)


def test_energy_domain():
    np.testing.assert_array_equal(_disk_energy_modes(1, 0.25, 8, 1, index=1), 0)
    with pytest.raises(ValueError, match="lossless"):
        _disk_energy_modes(1, 0, 8, 0, index=1.46 + 1e-12j)
    with pytest.raises(ValueError, match="finite disk"):
        _disk_energy_modes(None, 0, 8, 0)
    for photon in (1.49, 2.51, np.nan):
        with pytest.raises(ValueError, match="study energy"):
            _paired_disk_modes(8, 0, energy_eV=photon)
    with pytest.raises(ValueError, match="disk radius"):
        _paired_disk_modes(8, 0, energy_eV=2, radius=None)
    for beta in (0, 1, np.nan, 0.1, 0.999):
        with pytest.raises(ValueError, match=r"speed|evanescent"):
            _paired_disk_modes(8, 0, energy_eV=2, beta=beta)
    for gap in (0, 0.3, 1):
        with pytest.raises(ValueError, match="clearance"):
            _disk_energy_modes(1, 0, 8, 0, clearance=gap)


@pytest.mark.slow
@pytest.mark.parametrize("radius,offset", [(2, 0.25), (3, 0.5)])
def test_paired_observables_reproduce_separate_solutions(radius, offset):
    from tests.montecarlo.spectrum.test_cherenkov_offset_disk import _offset_modes

    # At 2 eV the two meshes coincide. Check the signed mode contributions,
    # including the paired nonzero orders, before any integration.
    flux, energy = _paired_disk_modes(8, 3, energy_eV=2, radius=radius, offset=offset)
    np.testing.assert_allclose(flux, _offset_modes(radius, offset, 8, 3), rtol=1e-10)
    np.testing.assert_allclose(energy, _disk_energy_modes(radius, offset, 8, 3), rtol=1e-10)


@pytest.mark.slow
@pytest.mark.parametrize("photon", [1.5, 2.5])
def test_paired_observables_at_band_edges(photon):
    from tests.montecarlo.spectrum.test_cherenkov_disk import _propagating_reference, _study_flux
    from tests.montecarlo.spectrum.test_cherenkov_offset_disk import _translated_joint

    # At fixed cells per L, choose an integer resolution per current
    # wavelength for the independent scalar solve. Use a 2L absorber to
    # suppress reflections from the different outer terminations.
    scale = photon / 2
    cells = int(16 * scale)
    flux, energy = _paired_disk_modes(cells, 0, energy_eV=photon, offset=0, padding=2)
    scalar = _study_flux(2, 16, padding=2 * scale, energy_eV=photon)
    # Outer termination and buffer width differ beyond the physical domain.
    np.testing.assert_allclose(flux[0], scalar, rtol=0.001)
    np.testing.assert_allclose(energy[:, :3].sum(axis=1), energy[:, 3], rtol=1e-10)
    np.testing.assert_allclose(
        _translated_joint(0, 512, energy_eV=photon),
        _propagating_reference(1024, energy_eV=photon),
        rtol=0.0003,
    )


@pytest.mark.parametrize("ratio", [0.98, 1.0, 1.02])
def test_threshold_pair_centered_limit(ratio):
    from tests.montecarlo.spectrum.test_cherenkov_disk import _propagating_reference, _study_flux
    from tests.montecarlo.spectrum.test_cherenkov_offset_disk import _translated_joint

    beta = ratio / 1.46
    flux, energy = _paired_disk_modes(8, 0, energy_eV=2, offset=0, radius=3, beta=beta)
    np.testing.assert_allclose(flux[0], _study_flux(3, 8, beta=beta), rtol=0.001)
    np.testing.assert_allclose(energy[0, :3].sum(), energy[0, 3], rtol=1e-10)
    np.testing.assert_allclose(
        _translated_joint(0, 512, beta=beta), _propagating_reference(1024, beta=beta), rtol=0.0003
    )
