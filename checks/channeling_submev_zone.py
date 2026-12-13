"""Resolve the collisionless bound-pair entry integral at 500 keV in diamond(111).

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_zone

Validation: cr-transverse-eigenproblem, cr-initial-occupation,
cr-dipole-matrix-element, cr-submev-slab-overlap
"""

from __future__ import annotations

import json
import sys
from functools import partial

import numpy as np
from scipy.optimize import brentq

from checks.channeling_submev_slab import integrate
from checks.channeling_submev_width import response
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics, transverse_states


def bound_edge(solve, brackets):
    """Find the single upper-level crossing on the positive half-zone in k/g."""
    nodes = np.linspace(0, 0.5, brackets + 1)

    def excess(u):
        states = solve(u)
        return states.energies_eV[1] - states.barrier_eV

    values = np.array([excess(u) for u in nodes])
    if not values[0] > 0 > values[-1] or np.any(np.diff(values) >= 0):
        raise ValueError("expected a decreasing upper band crossing the barrier on the half-zone")
    index = np.flatnonzero(values <= 0)[0]
    return brentq(excess, nodes[index - 1], nodes[index], xtol=1e-13)


def pair_sample(solve, u, sigma_u):
    """Return upper population density, gap and squared transverse speed / c²."""
    states = solve(u)
    if not states.bound[1]:
        return 0.0, 0.0, 0.0
    # Azadegan (2013), Eq. 17, with incoherent Gaussian entry weights for
    # every incident momentum kx/g=u+m represented in this Bloch basis.
    entry = np.exp(-0.5 * ((u + states.orders) / sigma_u) ** 2)
    entry /= np.sqrt(2 * np.pi) * sigma_u
    population = entry @ abs(states.coefficients[:, 1]) ** 2
    delta = states.energies_eV[1] - states.energies_eV[0]
    speed = delta * abs(states.dipole_ang(0, 1)) / HBARC_EV_ANG
    return population, delta, speed**2


def summarize(solve, optics, beta, sigma_u, nodes, measure, thickness_nm):
    """Integrate the upper-band entry and its frozen reciprocal-film response."""
    population, gap, speed_sq = np.array([pair_sample(solve, u, sigma_u) for u in nodes]).T
    pair = gap > 0
    occupied = population[pair] * measure[pair]
    weights = occupied * speed_sq[pair]
    gaps = gap[pair]
    cones = []
    for theta in (0.05, 0.25):
        rows = integrate(optics, gaps, beta, thickness_nm, theta, 1, 6)
        film = weights @ rows["film_mean"]
        vacuum = weights @ rows["vacuum_mean"]
        cones.append(
            {
                "half_angle_rad": theta,
                "film_weighted": float(film),
                "vacuum_weighted": float(vacuum),
                "film_over_vacuum": float(film / vacuum),
            }
        )
    return {
        "zone_fraction": float(measure[pair].sum()),
        "upper_entry": float(occupied.sum()),
        "mean_squared_transverse_speed_over_c2": float(weights.sum()),
        "current_weighted_gap_eV": float(weights @ gaps / weights.sum()),
        "cones": cones,
    }


def split_zone(solve, optics, beta, sigma_u, brackets, order, thickness_nm=100):
    edge = bound_edge(solve, brackets)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    width = 0.5 - edge
    # Time reversal makes the two halves equal for zero mean tilt. Fold the
    # positive half back into a full-zone integral with twice the measure.
    nodes = edge + 0.5 * width * (nodes + 1)
    return {
        "brackets": brackets,
        "quadrature_order": order,
        "barrier_crossing_k_over_g": edge,
        **summarize(solve, optics, beta, sigma_u, nodes, width * weights, thickness_nm),
    }


def uniform_zone(solve, optics, beta, sigma_u, cells, thickness_nm=100):
    nodes = (np.arange(cells) - (cells - 1) // 2) / cells
    return {
        "bloch_cells": cells,
        **summarize(solve, optics, beta, sigma_u, nodes, np.full(cells, 1 / cells), thickness_nm),
    }


def states_at(profile, gamma, max_order, u):
    return transverse_states(profile, gamma, profile.g_inv_ang * u, max_order)


def main():
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    optics = response("diamond")
    energy_keV = 500
    gamma, beta = longitudinal_kinematics(energy_keV * 1000)
    divergence = 0.002
    sigma_u = gamma * beta * M_E_EV / HBARC_EV_ANG * divergence / profile.g_inv_ang
    solve = partial(states_at, profile, gamma, 12)
    solve_high = partial(states_at, profile, gamma, 24)
    report = {
        "medium": "diamond(111)",
        "kinetic_keV": energy_keV,
        "temperature_K": 293.15,
        "divergence_rad": divergence,
        "incidence_rad": 0.0,
        "thickness_nm": 100,
        "photon_band_eV": optics.bands_eV[0],
        "optical_sha256": optics.source_sha256,
        "split_zone": [
            {"max_order": cutoff, **split_zone(basis, optics, beta, sigma_u, brackets, order)}
            for cutoff, basis, brackets, order in (
                (12, solve, 32, 8),
                (12, solve, 128, 8),
                (12, solve, 128, 16),
                (24, solve_high, 128, 16),
            )
        ],
        "uniform_zone": [
            {"max_order": 12, **uniform_zone(solve, optics, beta, sigma_u, cells)}
            for cells in (16, 32, 64, 128, 256)
        ],
    }
    json.dump(report, sys.stdout, allow_nan=False, indent=2)
    print()


if __name__ == "__main__":
    main()
