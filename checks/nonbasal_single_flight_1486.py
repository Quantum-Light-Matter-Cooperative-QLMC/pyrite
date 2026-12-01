"""Fixed-orientation, single-electron non-basal CXR yield comparison (#1486).

Run: pixi run --locked python checks/nonbasal_single_flight_1486.py

Validation: cxr-nonbasal-single-flight-yield
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
from fiber_nonbasal_cxr_1480 import b_effective, straight_flight
from scipy.optimize import brentq

from pyrite.materials.catalog import load_material_catalog
from pyrite.materials.crystal import ALPHA_FS, CRYSTALS, HBARC_EV_ANG, M_E_EV, U_g, chi_g
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import _setup

KINETIC_KEV = 100.0
LENGTH_ANG = 100_000.0
FAMILIES = ((1, 0, 2), (1, 1, 2), (1, 0, 1))
RTOL = 5e-4


def orbit(hkl):
    """Six rotations about the hexagonal c axis at fixed positive l."""
    h, k, ell = hkl
    return [
        (h, k, ell),
        (-k, h + k, ell),
        (-h - k, h, ell),
        (-h, -k, ell),
        (k, -h - k, ell),
        (h + k, -h, ell),
    ]


def reciprocal(hkl, lattice):
    """Analytic reciprocal vector for a1 along x and a2 at 120 degrees."""
    h, k, ell = hkl
    a, c = lattice["a"], lattice["c"]
    return 2 * np.pi * np.array([h / a, (h + 2 * k) / (np.sqrt(3) * a), ell / c])


def total_energy(p):
    return np.sqrt(M_E_EV**2 + p @ p)


def current(a, b):
    return (a + b) / (total_energy(a) + total_energy(b))


def reference(crystal, hkl, n, B):
    """Vacuum root and three integrated yields from SI (S8), (S14)–(S17)."""
    g = reciprocal(hkl, CRYSTALS[crystal]["lattice"])
    initial = M_E_EV + 1e3 * KINETIC_KEV
    p = np.array([0.0, 0.0, np.sqrt(initial**2 - M_E_EV**2)])
    lattice_transfer = HBARC_EV_ANG * g
    scattered = p - lattice_transfer
    energy = brentq(lambda e: total_energy(scattered - e * n) + e - initial, 0, 1e4)
    k = energy * n / HBARC_EV_ANG
    q = k + g
    photon_first = p - energy * n
    final = scattered - energy * n
    sigma = np.array([0.0, 1.0, 0.0])
    polarizations = np.stack((sigma, np.cross(n, sigma)))
    dressed = (k @ k * polarizations - np.outer(polarizations @ q, q)) / (q @ q - k @ k)
    # U_g stores the positive screened nuclear coupling. The electron's
    # potential energy is its negative. A common Fourier conjugation has no
    # effect on any of these polarization-summed intensities.
    pxr = chi_g(crystal, hkl, energy, B, use_henke=True) * (dressed @ current(p, final))
    cb = (
        -U_g(crystal, hkl, energy, B)
        * polarizations
        @ (
            current(scattered, final) / (initial - total_energy(scattered))
            + current(p, photon_first) / (total_energy(final) - total_energy(photon_first))
        )
    )
    slope = 1 - final @ n / total_energy(final)
    flight_ct = LENGTH_ANG * initial / p[2]
    weight = ALPHA_FS * energy * flight_ct / (2 * np.pi * HBARC_EV_ANG * slope)
    yields = weight * np.sum(np.abs([pxr + cb, pxr, cb]) ** 2, axis=1)
    return energy, yields


def compare(crystal, n, family, B):
    members = orbit(family)
    roots, weights = zip(*(reference(crystal, hkl, n, B) for hkl in members), strict=True)
    reference_total = np.sum(weights, axis=0)
    grid = np.arange(min(roots) - 50, max(roots) + 50, 0.05)
    with (
        patch.object(_setup, "refractive_index", side_effect=lambda _, e, *args: np.ones_like(e)),
        patch.object(_setup, "_elemental_log_mu_table", side_effect=transparent_table),
    ):
        spectrum = mc_cxr_spectrum(
            straight_flight(KINETIC_KEV, LENGTH_ANG),
            grid,
            crystal,
            members,
            n_hat=n,
            B_ang2=B,
            surface_hkl=(0, 0, 1),
            components=True,
            line_quadrature="bin-mean",
        )
    production = np.sum(spectrum, axis=1) * (grid[1] - grid[0])
    error = production / reference_total - 1
    print(f"{crystal} {family}: root {min(roots):.3f}–{max(roots):.3f} eV")
    print(f"  reference {reference_total}, production {production}, residual {error}")
    np.testing.assert_allclose(production, reference_total, rtol=RTOL, atol=0)


def transparent_table(composition, energy):
    """Represent zero absorption by the smallest positive normal FP64 value."""
    return np.full((len(composition), len(energy)), np.log(np.finfo(float).tiny))


def main():
    theta = np.deg2rad(119.0)
    n = np.array([np.sin(theta), 0.0, np.cos(theta)])
    for crystal in ("hopg", "hbn"):
        B33 = load_material_catalog().crystal(crystal).B_ang2
        for family in FAMILIES:
            compare(crystal, n, family, b_effective(crystal, family, B33))


if __name__ == "__main__":
    main()
