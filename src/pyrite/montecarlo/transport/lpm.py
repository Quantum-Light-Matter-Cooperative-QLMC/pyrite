"""Bulk electron bremsstrahlung suppression for experimental host partitions.

Klein, Rev. Mod. Phys. 71 (1999), arXiv:hep-ph/9802442, Eqs. 31,
72–76, 80 and 84. Amorphous infinite medium, complete screening, no
boundary radiation. Validation: lpm-suppression
"""

import numpy as np
from scipy.special import digamma

from ...materials.crystal import ALPHA_FS, HBARC_EV_ANG, M_E_EV

# Klein Eq. 31, about 7.7 TeV per cm of radiation length.
_LPM_EV_PER_ANG = ALPHA_FS * M_E_EV**2 / (4 * np.pi * HBARC_EV_ANG)


def _migdal_functions(s):
    """Return G and phi from Klein Eqs. 73–74 for nonnegative s.

    Expand 1/sinh(t/2) and coth(t/2) in exponentials. Each integral
    then sums to an imaginary digamma, with the constant coth term
    giving 6s. Both functions tend to one. Above 32 retain the leading
    inverse fourth powers to avoid cancellation of the common pi/4.

    Validation: lpm-suppression
    """
    s = np.asarray(s, dtype=float)
    x = np.minimum(s, 32.0)
    z = (1 + 1j) * x
    g = 48 * x**2 * (np.pi / 4 - digamma(0.5 + z).imag)
    phi = 6 * x + 24 * x**2 * (digamma(1 + z).imag - np.pi / 4)
    inverse4 = (1 / np.maximum(s, 32.0)) ** 4
    return np.where(s > 32, 1 - 31 * inverse4 / 1344, g), np.where(s > 32, 1 - inverse4 / 84, phi)


def _lpm_factor(k, energy, z, lpm_eV, plasma_eV):
    """Additional suppression relative to the dielectric-only energy spectrum.

    k > 0 and total electron energy E in eV. Divide Klein Eq. 72 by
    Eq. 80, using the same ratio for nuclear and atomic-electron terms.
    Apply the Eq. 84 formation-length shift to both spin terms as in
    the Geant4 physics reference manual. Cap the logarithmic model's
    small overshoot at unity. The dielectric cross-section factor 1/Gamma
    is left to the exact cell integrator. At zero plasma energy and
    very small k the ratio tends to 3 sqrt(k E_LPM)/E (Eq. 82).

    Validation: lpm-suppression
    """
    y = k / energy
    s0 = np.sqrt(k * lpm_eV / (8 * energy * (energy - k)))
    log_s1 = np.log(z ** (2 / 3) / 184**2)
    s = s0
    # Fixed point of Eqs. 75–76. The log-space slope is bounded by
    # 1/(2 |log s1|) < 0.07 for Z <= 100.
    for _ in range(12):
        xi = 1 + np.clip(np.log(s) / log_s1, 0, 1)
        s = s0 / np.sqrt(xi)
    shifted = s * (1 + (energy / M_E_EV * plasma_eV / k) ** 2)
    g, phi = _migdal_functions(shifted)
    weight = 2 * (1 + (1 - y) ** 2)
    return np.minimum(1.0, xi * (y**2 * g + weight * phi) / (y**2 + weight))


def refine_lpm_spectrum(nodes, chi, z, radiation_length_ang, plasma_eV):
    """Refine the linear spectrum before inserting the transport cutoff.

    The last photon node is the kinetic energy in eV. X0 is for the
    entire layer in angstroms. Resolve the square-root limit on a log
    grid down to 1e-16 of the smaller of T and the Eq. 30 onset scale.
    The endpoint ratio is zero without dielectric suppression and one
    with finite plasma energy, where dielectric suppression dominates.

    Validation: lpm-suppression
    """
    if not np.isfinite(radiation_length_ang) or radiation_length_ang <= 0:
        raise ValueError("radiation_length_ang must be positive and finite")
    energy = nodes[-1] + M_E_EV
    lpm_eV = _LPM_EV_PER_ANG * radiation_length_ang
    start = min(nodes[-1], energy**2 / lpm_eV) * 1e-16
    count = int(np.ceil(128 * np.log10(nodes[-1] / start))) + 1
    grid = np.union1d(nodes, np.geomspace(start, nodes[-1], count))
    refined = np.interp(grid, nodes, chi)
    refined[0] *= float(plasma_eV > 0)
    refined[1:] *= _lpm_factor(grid[1:], energy, z, lpm_eV, plasma_eV)
    return grid, refined
