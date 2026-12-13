"""Diamond(111) 500 keV finite-film diagnostic for #585.

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_slab

The transverse probe has no absolute normalization. The straight-charge TR
background is computed separately in photons per electron. No admission.

Validation: cr-submev-slab-overlap, optical-planar-tr
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from checks.channeling_submev_width import diamond_variants, response
from pyrite._util.hashing import file_sha256
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.channeling import longitudinal_kinematics
from pyrite.montecarlo.spectrum.transition_radiation import (
    _outgoing_root,
    planar_transition_radiation,
)


def _mean_phase(x):
    """Average exp(i*x*t) on 0 <= t <= 1, including the matched limit."""
    y = 1j * x
    return np.expm1(y) / np.where(y == 0, 1, y) + (y == 0)


def overlap(energy_eV, eps, mu, beta: float, gap_eV, thickness_nm: float):
    """Dimensionless azimuth-mean squared mode overlap of a transverse current.

    Schulz et al. arXiv:1803.01772 Eqs. (14),(19). Vacuum on both
    sides, homogeneous reciprocal nonmagnetic film, exp(-i omega t).
    A constant-magnitude x current from z=0 to d has Fourier phase
    (E-gap)z/(beta*hbar*c). mu is the external forward direction cosine.
    Normalize by d squared for unit incident electric field per polarization.
    The d -> 0 limit is (1+mu**2)/2. No absolute photon normalization.

    Validation: cr-submev-slab-overlap
    """
    energy = np.asarray(energy_eV, dtype=float)
    gap = np.asarray(gap_eV, dtype=float)
    eps = np.asarray(eps, dtype=complex)
    mu = np.asarray(mu, dtype=float)
    if not 0 < beta < 1 or not 0 <= thickness_nm < np.inf:
        raise ValueError("invalid electron speed or thickness")
    if any(not np.all(np.isfinite(x) & (x > 0)) for x in (energy, gap, mu)) or np.any(mu > 1):
        raise ValueError("positive finite energies, gaps and 0 < mu <= 1 required")
    if not np.all(np.isfinite(eps) & (eps.imag >= 0)):
        raise ValueError("passive finite permittivity required")
    # External vacuum has kz/k0 = mu. Use the outgoing root in the slab.
    normal = _outgoing_root(eps - (1 - mu**2))
    if np.any(normal == 0) or np.any(eps == 0):
        raise ValueError("singular optical admittance")
    scale = thickness_nm * 10 / HBARC_EV_ANG
    q = scale * energy * normal
    s = scale * (energy - gap) / beta
    # Reference each wave at its launching surface to avoid growing exponentials.
    direct = np.exp(1j * s) * _mean_phase(q - s)
    reflected = np.exp(1j * q) * _mean_phase(q + s)
    round_trip = np.exp(2j * q)
    power = 0.0
    for factor, r in reciprocal_factors(eps, mu, normal, round_trip):
        power = power + abs(factor * (direct + r * reflected)) ** 2
    return 0.5 * power


def reciprocal_factors(eps, mu, normal, round_trip):
    """Tangential entry and reflection factors from cr-submev-slab-overlap."""
    for vacuum, film, projection in ((mu, normal, 1.0), (1 / mu, eps / normal, mu)):
        r = (film - vacuum) / (film + vacuum)
        transmitted = (1 - r) / (1 - r**2 * round_trip)
        yield projection * transmitted, r


def integrate(optics, gaps, beta, thickness_nm, half_angle_rad, subdivisions, angles):
    """Integrate over external solid angle and the full single optical band.

    Gauss-Legendre in direction cosine, trapezoids within each measured
    interval. Uniform photon-energy average for the dimensionless probe.
    TR integrates photons/eV/sr with no probe normalization.
    """
    if not 0 < half_angle_rad < np.pi / 2 or subdivisions < 1 or angles < 1:
        raise ValueError("require forward aperture and positive quadrature orders")
    ((knots, _),) = optics.segments
    energy = np.r_[
        np.linspace(knots[:-1], knots[1:], subdivisions, endpoint=False).T.ravel(), knots[-1]
    ]
    eps = optics.epsilon(energy)[:, None]
    nodes, weights = np.polynomial.legendre.leggauss(angles)
    half_span = np.sin(half_angle_rad / 2) ** 2
    mu = 1 - (1 - nodes) * half_span
    direction = np.stack((np.sqrt(1 - mu**2), np.zeros_like(mu), mu), axis=1)
    tr = planar_transition_radiation(
        energy[:, None], direction, [0, 0, beta], [(eps, thickness_nm * 10)]
    )
    photons = 2 * np.pi * half_span * np.trapezoid(tr @ weights, energy)

    def average(dielectric):
        power = overlap(energy[:, None, None], dielectric, mu[:, None], beta, gaps, thickness_nm)
        spectrum = (weights @ power) / 2
        return np.trapezoid(spectrum, energy, axis=0) / (energy[-1] - energy[0])

    film = average(eps[:, :, None])
    vacuum = average(1.0)
    return {
        "subdivisions": subdivisions,
        "angular_nodes": angles,
        "film_mean": film.tolist(),
        "vacuum_mean": vacuum.tolist(),
        "film_over_vacuum": (film / vacuum).tolist(),
        "tr_photons_per_electron": float(photons),
    }


def main():
    optics = response("diamond")
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/validation/check-records/channeling-submev/planar-width.json"
    )
    record = json.loads(path.read_text())
    row = next(r for r in record["cases"] if r["crystal"] == "diamond" and r["kinetic_keV"] == 500)
    if row["fixture_sha256"] != optics.source_sha256 or record["plane"] != [1, 1, 1]:
        raise ValueError("width record does not match diamond(111) optical inputs")
    grid = row["bonding_charge"][-1]
    phases = grid["line"]["phase_diagnostics"]
    gaps = np.array([p["gap_eV"] for p in phases])
    _, beta = longitudinal_kinematics(500_000.0)
    variants = diamond_variants(optics)
    report = {
        "source_width_sha256": file_sha256(path),
        "optical_sha256": optics.source_sha256,
        "medium": "diamond(111)",
        "kinetic_keV": 500,
        "photon_band_eV": optics.bands_eV[0],
        "n_cells": grid["n_cells"],
        "max_order": grid["max_order"],
        "blocks": [p["block"] for p in phases],
        "gap_eV": gaps.tolist(),
        "cases": [
            {
                "thickness_nm": d,
                "half_angle_rad": theta,
                "sensitivity": {
                    label: integrate(variant, gaps, beta, d, theta, 4, 12)
                    for label, variant in variants.items()
                },
                "quadrature": [
                    integrate(optics, gaps, beta, d, theta, m, n)
                    for m, n in ((1, 6), (2, 6), (2, 12), (4, 12))
                ],
            }
            for d in (10, 50, 100)
            for theta in (0.05, 0.25)
        ],
    }
    json.dump(report, sys.stdout, allow_nan=False, indent=2)
    print()


if __name__ == "__main__":
    main()
