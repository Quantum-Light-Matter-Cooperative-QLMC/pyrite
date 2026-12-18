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
from pyrite.montecarlo.channeling.bloch import TransverseStates, _hamiltonian
from pyrite.montecarlo.spectrum.transition_radiation import _outgoing_root


def centred_states(profile, gamma, k_inv_ang, cutoff):
    """Fold k in inverse angstroms while retaining the same physical rows.

    Wistisen & Di Piazza (2019), Eq. (18). Shift the entire contiguous
    plane-wave window by the reciprocal order removed from k. With no
    fold this reduces to the usual transverse_states solve.

    Validation: cr-submev-transition-current, cr-transverse-eigenproblem
    """
    g = profile.g_inv_ang
    shift = int(np.ceil(k_inv_ang / g - 0.5))
    folded = k_inv_ang - shift * g
    orders = np.arange(-cutoff, cutoff + 1) + shift
    energies, vectors = np.linalg.eigh(_hamiltonian(profile, gamma, folded, orders))
    return TransverseStates(profile, gamma, folded, orders, energies, vectors, profile.extrema()[1])


def matched_mode(initial, final, energy, eps, theta, phi, thickness_nm):
    """Return [s,p] × [transverse,longitudinal] × outgoing order amplitudes.

    Wistisen & Di Piazza (2019) Eqs. (16),(18),(19) motivate Bloch transfer.
    Use a spinless fixed-speed forward envelope with quadratic x,y dispersion.
    Schulz et al. (2018) Eq. (14) gives the reciprocal contraction. Divide by
    charge, longitudinal speed, thickness and incident field. Incident wave
    in the centre row, py=0. A straight track in vacuum cancels between film and free legs.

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
    g = initial.profile.g_inv_ang
    if initial.orders.shape != final.orders.shape:
        raise ValueError("require equal basis sizes")
    transfer = initial.k_inv_ang - final.k_inv_ang + (initial.orders - final.orders) * g
    if not np.all(np.abs(transfer * HBARC_EV_ANG - qx) <= 1e-9):
        raise ValueError("require matching physical momenta across the zone boundary")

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

    # Incident centre row at z=0. Final plane waves are specified at z=d.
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
    centre = len(initial.orders) // 2
    k = initial.k_inv_ang + initial.orders[centre] * initial.profile.g_inv_ang
    powers = np.zeros(3)
    for theta, weight in zip(angles, weights, strict=True):
        for phi in azimuths:
            q = energy * np.sin(theta) * np.cos(phi) / HBARC_EV_ANG
            final = centred_states(initial.profile, initial.gamma, k - q, centre)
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


def incident_grid(nodes):
    """Plane-normal wavevectors and masses within six sigma at 500 keV.

    Gaussian tilt as in cr-initial-occupation (Azadegan Eq. 17 projection).
    The integral of a constant tends to its value times erf(6/sqrt(2)).

    Validation: cr-initial-occupation, cr-submev-transition-current
    """
    gamma, beta = longitudinal_kinematics(500_000)
    sigma = 0.002 * gamma * beta * M_E_EV / HBARC_EV_ANG
    x, w = np.polynomial.legendre.leggauss(nodes)
    weights = 6 * w * np.exp(-0.5 * (6 * x) ** 2) / np.sqrt(2 * np.pi)
    return 6 * sigma * x, weights


def beam_average(profile, cutoff, nodes, order, eps, half_angle=0.25):
    """Average powers at 70 eV over a 2 mrad rms Gaussian plane-normal tilt.

    Azadegan (2013), Eq. (17), incident plane-wave projection. Integrate
    incoherent entry probabilities, keeping all bands coherent within each
    wave. Keep the mass within six sigma without renormalizing. In the
    zero divergence limit this gives that mass times the on-axis cone.

    Validation: cr-initial-occupation, cr-submev-transition-current
    """
    gamma, _ = longitudinal_kinematics(500_000)
    incident, weights = incident_grid(nodes)
    sums = dict.fromkeys(("transverse", "longitudinal", "cross", "total"), 0.0)
    for k, weight in zip(incident, weights, strict=True):
        initial = centred_states(profile, gamma, k, cutoff)
        row = cone(initial, 70, eps, half_angle, order)
        for key in sums:
            sums[key] += float(weight) * row[key]
    return {"incident_mass": float(weights.sum()), **sums}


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
    beam_rows = []
    for cutoff, nodes, order in (
        (12, 32, 4),
        (12, 64, 4),
        (12, 128, 4),
        (12, 256, 4),
        (12, 256, 6),
        (20, 256, 6),
    ):
        for angle in (0.05, 0.25):
            beam_rows.append(
                {
                    "max_order": cutoff,
                    "incident_nodes": nodes,
                    "polar_nodes": order,
                    "azimuth_nodes": 2 * order,
                    "half_angle_rad": angle,
                    "film": beam_average(profile, cutoff, nodes, order, optics.epsilon(70), angle),
                    "vacuum": beam_average(profile, cutoff, nodes, order, 1, angle),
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
        "aligned_gaussian_beam": {
            "energy_eV": 70,
            "plane_normal_rms_rad": 0.002,
            "sigma_limit": 6,
            "all_band_cone_means": beam_rows,
        },
    }
    json.dump(report, sys.stdout, allow_nan=False, indent=2)
    print()


if __name__ == "__main__":
    main()
