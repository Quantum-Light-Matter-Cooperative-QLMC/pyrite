"""Coherent all-band diamond film diagnostic for #585. No photon normalization.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_match

Validation: cr-submev-transition-current
"""

from __future__ import annotations

import json
import sys

import numpy as np

from checks.channeling_submev_slab import _mean_phase, reciprocal_factors
from checks.channeling_submev_width import response
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics, transverse_states
from pyrite.montecarlo.spectrum.transition_radiation import _outgoing_root


def matched_mode(initial, final, energy, eps, theta, phi, thickness_nm):
    """Return [s,p] × [transverse,longitudinal] × outgoing order amplitudes.

    Wistisen & Di Piazza (2019) Eqs. (16),(18),(19) motivate Bloch transfer.
    Use a spinless fixed-speed forward envelope with quadratic x,y dispersion.
    Schulz et al. (2018) Eq. (14) gives the reciprocal contraction. Divide by
    charge, longitudinal speed, thickness and incident field. Incident order
    zero, py=0. A straight track in vacuum cancels between film and free legs.

    Validation: cr-submev-transition-current
    """
    if not (energy > 0 and thickness_nm > 0 and 0 <= theta < np.pi / 2 and eps.imag >= 0):
        raise ValueError("require positive photon energy and thickness, forward mode, passive film")
    gamma = initial.gamma
    if gamma <= 1 or final.gamma != gamma or initial.profile is not final.profile:
        raise ValueError("require a common profile and relativistic mass")
    beta = np.sqrt(1 - gamma**-2)
    mass = gamma * M_E_EV
    length = 10 * thickness_nm / HBARC_EV_ANG
    mu, sine = np.cos(theta), np.sin(theta)
    cx, cy = np.cos(phi), np.sin(phi)
    qx, qy = energy * sine * np.array([cx, cy])
    if (
        not np.array_equal(initial.orders, final.orders)
        or abs((initial.k_inv_ang - final.k_inv_ang) * HBARC_EV_ANG - qx) > 1e-9
    ):
        raise ValueError("require matching orders without zone folding")

    # Momenta times c in eV. The common y kinetic shift belongs to every
    # final band, as well as to the final vacuum plane waves.
    px = HBARC_EV_ANG * (initial.k_inv_ang + initial.orders * initial.profile.g_inv_ang)
    vx = (px - qx / 2) / (mass * beta)
    vy = -qy / (2 * mass * beta)
    ci, cf = initial.coefficients, final.coefficients
    ti, tf = initial.energies_eV, final.energies_eV + qy**2 / (2 * mass)
    time = length / beta
    start = np.exp(-1j * time * tf)
    end = np.exp(1j * time * (energy - ti))
    phase = time * (energy - ti[None, :] + tf[:, None])
    free = length * (energy / beta - qx * vx - qy * vy)
    vacuum = length * energy * mu
    if np.any(free <= vacuum):
        raise ValueError("free leg outside subluminal forward regime")

    # Incident order zero at z=0. Final plane waves are specified at z=d.
    centre = len(px) // 2
    entry = ci[centre].conj()
    before = cf @ (start * cf[centre].conj())
    after = ci @ (end * entry)
    normal = _outgoing_root(eps - sine**2)
    if normal == 0 or eps == 0:
        raise ValueError("singular optical admittance")
    optical = length * energy * normal
    path = np.exp(1j * optical)
    direct = end * _mean_phase(optical - phase)
    reflected = start[:, None] * path * _mean_phase(optical + phase)
    result = np.zeros((2, 2, len(px)), complex)
    for pol, (factor, r) in enumerate(reciprocal_factors(eps, mu, normal, path**2)):
        incident = mu if pol else 1.0
        transmission = factor * path * (1 + r)
        reflection = factor * (1 + r * path**2) - incident
        tangent = cx * vx + cy * vy if pol else -cy * vx + cx * vy
        # Abel integrals outside: +1/(i mismatch) before, minus after.
        left = transmission * before / (1j * (free[centre] - vacuum))
        right = -incident * after / (1j * (free - vacuum))
        returning = -reflection * after / (1j * (free + vacuum))
        for part in range(pol + 1):
            velocity = np.ones_like(px) if part else tangent
            vertex = cf.conj().T @ (velocity[:, None] * ci)
            # Reciprocal tangential momentum is -q. Ez flips on reflection.
            sign = -1 if part else 1
            film = factor * (direct + sign * r * reflected)
            bulk = cf @ ((vertex * film) @ entry)
            legs = velocity[centre] * left + velocity * (right + sign * returning)
            result[pol, part] = -sine * (bulk / normal + legs / mu) if part else bulk + legs
    return result


def cone(initial, energy, eps, half_angle, order):
    """Average dimensionless powers over a cone for one incident plane wave."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    angles = np.arccos(1 - (1 - nodes) * np.sin(half_angle / 2) ** 2)
    azimuths = 2 * np.pi * np.arange(2 * order) / (2 * order)
    powers = np.zeros(3)
    for theta, weight in zip(angles, weights, strict=True):
        for phi in azimuths:
            q = energy * np.sin(theta) * np.cos(phi) / HBARC_EV_ANG
            final = transverse_states(
                initial.profile, initial.gamma, initial.k_inv_ang - q, len(initial.orders) // 2
            )
            amplitude = matched_mode(initial, final, energy, eps, theta, phi, 100)
            transverse, longitudinal = amplitude.transpose(1, 0, 2)
            terms = [
                np.sum(abs(transverse) ** 2),
                np.sum(abs(longitudinal) ** 2),
                2 * np.vdot(transverse, longitudinal).real,
            ]
            powers += np.asarray(terms) * weight / (2 * len(azimuths))
    return dict(zip(("transverse", "longitudinal", "cross"), powers.tolist(), strict=True)) | {
        "total": float(powers.sum())
    }


def main():
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    optics = response("diamond")
    gamma, _ = longitudinal_kinematics(500_000)
    rows = []
    for cutoff, order in ((12, 4), (12, 8), (24, 8)):
        initial = transverse_states(profile, gamma, 0.35 * profile.g_inv_ang, cutoff)
        for energy in (50, 70, 110):
            for angle in (0.05, 0.25):
                rows.append(
                    {
                        "max_order": cutoff,
                        "polar_nodes": order,
                        "azimuth_nodes": 2 * order,
                        "energy_eV": energy,
                        "half_angle_rad": angle,
                        "film": cone(initial, energy, optics.epsilon(energy), angle, order),
                        "vacuum": cone(initial, energy, 1, angle, order),
                    }
                )
    report = {
        "medium": "diamond(111)",
        "bonding_charge": True,
        "temperature_K": 293.15,
        "kinetic_keV": 500,
        "incident_k_over_g": 0.35,
        "thickness_nm": 100,
        "optical_sha256": optics.source_sha256,
        "all_band_cone_means": rows,
    }
    json.dump(report, sys.stdout, allow_nan=False, indent=2)
    print()


if __name__ == "__main__":
    main()
