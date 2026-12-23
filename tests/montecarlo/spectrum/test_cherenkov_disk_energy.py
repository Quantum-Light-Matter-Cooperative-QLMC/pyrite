"""Energy radiated in a finite lossless dielectric disk crossing.

Validation: cherenkov-disk-energy
"""

import numpy as np
import pytest

from pyrite.materials.crystal import ALPHA_FS
from tests.montecarlo.spectrum.test_cherenkov_offset_disk import _disk_modes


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
    result = []
    for m, fields, start, end, edge in modes:
        faces = _outward(fields, start - gap, end + gap, edge + gap, m, 2 * np.pi / resolution)
        # Interior work uses the existing volume weights in the source vector.
        work = np.vdot(
            fields.drive, np.concatenate([fields.er.ravel(), fields.ep.ravel(), fields.ez.ravel()])
        ).imag
        result.append([*faces, work])
    weights = np.full(len(result), 2.0)
    weights[0] = 1
    return (2 * ALPHA_FS / np.pi) * weights[:, None] * result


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
    for gap in (0, 0.3, 1):
        with pytest.raises(ValueError, match="clearance"):
            _disk_energy_modes(1, 0, 8, 0, clearance=gap)
