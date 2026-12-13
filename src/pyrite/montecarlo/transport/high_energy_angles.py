"""Experimental BremsLib angular transfer for Seltzer–Berger photons.

The photon aberration identity maps the entire sphere. Transferring a
conditional distribution between different beam energies by this map is
a model assumption, not Lorentz covariance of the scattering experiment.

Validation: high-energy-brem-angular
"""

from dataclasses import dataclass

import numpy as np

from ..._bremslib_extension import ELECTRON_REST_ENERGY_MEV, schiff_density
from ..._bremslib_table import BremsLibBremsstrahlungTable, solid_angle_integral


def _aberrate(anchor_rad, boost):
    """Photon half-angle map. Validation: high-energy-brem-angular"""
    half = 0.5 * np.asarray(anchor_rad)
    return 2 * np.arctan2(np.sin(half), boost * np.cos(half))


@dataclass(frozen=True, slots=True)
class AngularTransfer:
    """Linear density per steradian on the anchor grid and the relative boost."""

    anchor_rad: np.ndarray
    anchor_density_sr: np.ndarray
    boost: float

    def polar_rad(self, anchor_rad):
        """Photon aberration: tan(theta/2) = tan(a/2) / D. Identity at D=1.

        Validation: high-energy-brem-angular
        """
        return _aberrate(anchor_rad, self.boost)

    def density_sr(self, theta_rad):
        """Return probability per sr, with dOmega_a/dOmega = (da/dtheta)^2.

        Azimuth is unchanged. The Jacobian tends to D² on axis and
        D^-2 at the backward pole. Validation: high-energy-brem-angular
        """
        half = 0.5 * np.asarray(theta_rad)
        if not np.all((half >= 0) & (half <= np.pi / 2)):
            raise ValueError("polar angle must be in [0, pi]")
        sine = self.boost * np.sin(half)
        cosine = np.cos(half)
        anchor = 2 * np.arctan2(sine, cosine)
        jacobian = (self.boost / (sine**2 + cosine**2)) ** 2
        return np.interp(anchor, self.anchor_rad, self.anchor_density_sr) * jacobian


def _schiff_ratio(z, kinetic_MeV, x, angle):
    """Koch–Motz 2BS relative to its soft limit, unity for x=0.

    Validation: high-energy-brem-angular
    """
    return schiff_density(z, kinetic_MeV, x, angle) / schiff_density(z, kinetic_MeV, 0.0, angle)


def angular_transfer(
    table: BremsLibBremsstrahlungTable,
    kinetic_MeV: float,
    kappa: float,
    *,
    anchor_MeV: float = 100.0,
) -> AngularTransfer:
    """Transfer one staged row at fixed k/T. Other anchors are for back-tests.

    At nodes a on the anchor grid use the BremsLib density times
    R(T,x,theta)/R(Ta,x,a), with R = Schiff(x)/Schiff(0), Koch–Motz
    (1959) Table I, 2BS. Use photon aberration with rapidity difference
    acosh(gamma)-acosh(gamma_a). Hold the shape at the final library
    fraction. At T=Ta recover the normalized library row, at x=0 pure
    aberration. Small-angle Born ratios are extrapolated in the tail.
    Neither dielectric nor LPM suppression redistributes the angles here.

    Validation: high-energy-brem-angular
    """
    if not 0 < anchor_MeV <= kinetic_MeV <= 1e4 or not 0 <= kappa <= 1:
        raise ValueError("expected anchor <= T <= 10000 MeV and k/T in [0, 1]")
    matches = np.flatnonzero(
        np.isclose(table.incident_energy_keV, anchor_MeV * 1e3, rtol=1e-12, atol=0)
    )
    if matches.size != 1:
        raise ValueError(f"BremsLib needs a {anchor_MeV:g} MeV angular anchor")
    row = int(matches[0])
    fractions = table.nominal_reduced_energy.copy()
    fractions[-1] = table.top_reduced_energy[row]
    x = min(kappa, fractions[-1])
    i = int(np.searchsorted(fractions[1:-1], x, side="right"))
    f = (x - fractions[i]) / (fractions[i + 1] - fractions[i])
    lo, hi = table.scaled_ddcs_mb_sr[row, i : i + 2]
    density = (1 - f) * lo + f * hi
    eta = np.arccosh(1 + kinetic_MeV / ELECTRON_REST_ENERGY_MEV)
    eta0 = np.arccosh(1 + anchor_MeV / ELECTRON_REST_ENERGY_MEV)
    boost = float(np.exp(eta - eta0))
    z = table.atomic_number
    density *= _schiff_ratio(z, kinetic_MeV, x, _aberrate(table.theta_rad, boost)) / _schiff_ratio(
        z, anchor_MeV, x, table.theta_rad
    )
    if not np.all(np.isfinite(density) & (density >= 0)):
        raise ValueError("invalid reweighted angular density")
    norm = float(solid_angle_integral(table.theta_rad, density))
    if not 0 < norm < np.inf:
        raise ValueError("empty reweighted angular density")
    return AngularTransfer(table.theta_rad, density / norm, boost)
