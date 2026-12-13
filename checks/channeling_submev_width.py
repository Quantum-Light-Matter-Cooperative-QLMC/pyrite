"""Diagnostic planar 1→0 scattering widths for #585.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run --locked python
checks/channeling_submev_width.py. Forward phase matches only. No depth propagation, occupation weighting,
capture, medium emission rates or admission decision. The scattering kernels
are extrapolated below their validated regime.

Validation: cr-line-shape, cr-doppler-line-energy, optical-material-response
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

from pyrite._util.hashing import file_sha256
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HC_EV_ANG
from pyrite.materials.optical import OpticalResponse
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    electronic_kernel,
    emission_lines,
    line_energy_eV,
    longitudinal_kinematics,
    tds_kernel,
)


def response(crystal: str) -> OpticalResponse:
    """Load the central values only. See fixtures/submev/README.md for provenance."""
    path = Path(__file__).parent / "fixtures" / "submev"
    if crystal == "diamond":
        path /= "diamond.txt"
        digest = "a6fc499c1ad9a330217a4e43b477c69cf1f145b678d2b45b013ba4aef1172e05"
        metadata = dict(
            source="https://doi.org/10.25835/jwwhwqrl",
            dataset_id="Allayarov-2026-diamond-EUV",
            license="CC-BY-4.0",
            sample_state="measured diamond at Elettra",
            reference="Allayarov et al. (2026), Towards extreme-ultraviolet meta-optics in diamond, dataset",
            source_units="eV, dimensionless n,k",
            uncertainty="Tabulated n,k errors retained in fixture, not propagated",
        )
    elif crystal == "silicon":
        path /= "silicon.txt"
        digest = "69d26c55c1056c91f5b6e6039bbaff441e2ac5dd509fca70ebeb1b13c1620553"
        metadata = dict(
            source="https://github.com/polyanskiy/refractiveindex.info-database/blob/c5c2f188e848453def5970e347399d653df2ffc2/database/data/main/Si/nk/Franta-300K.yml",
            dataset_id="Franta-300K-Si-wavelength-le-0.125um",
            license="CC0-1.0",
            sample_state="fitted float-zone crystalline silicon",
            reference="Franta et al. (2017), doi:10.1016/j.apsusc.2017.02.021",
            source_units="vacuum wavelength um, dimensionless n,k",
            temperature_K=300.0,
        )
    else:
        raise ValueError(f"No optical fixture for {crystal}")
    if file_sha256(path) != digest:
        raise ValueError(f"Optical fixture checksum mismatch for {crystal}")
    if crystal == "diamond":
        energy, n, k = np.loadtxt(path, usecols=(0, 2, 5), unpack=True)
    else:
        wavelength, n, k = np.loadtxt(path, unpack=True)[:, ::-1]
        energy = HC_EV_ANG / (1e4 * wavelength)
    return OpticalResponse(
        medium=crystal, segments=((energy, (n + 1j * k) ** 2),), source_sha256=digest, **metadata
    )


def phase_matches(optics: OpticalResponse, gap_eV: float, beta: float) -> list[float]:
    """Return forward phase-matched energies in eV inside optical data only.

    Gevorgian and Vardanyan, arXiv:1102.5281 Eq. (6), first harmonic, fixed
    longitudinal speed beta*c, negligible recoil. In a lossy scalar medium
    use only the real phase of the passive wave. Vacuum gives gap/(1-beta).
    A phase match need not be an observable peak.

    Validation: cr-submev-phase-matching
    """
    if not np.isfinite(gap_eV) or gap_eV <= 0 or not 0 <= beta < 1:
        raise ValueError("require a finite positive gap and 0 <= beta < 1")
    matches = []
    for energies, eps in optics.segments:
        if beta == 0:
            if energies[0] <= gap_eV <= energies[-1]:
                matches.append(float(gap_eV))
            continue
        found = []
        # Bound Re sqrt(eps) by the corners of each passive rectangle.
        # The required phase index (1-gap/E)/beta increases with E.
        low = np.minimum(eps.real[:-1], eps.real[1:]) + 1j * np.minimum(eps.imag[:-1], eps.imag[1:])
        high = np.maximum(eps.real[:-1], eps.real[1:]) + 1j * np.maximum(
            eps.imag[:-1], eps.imag[1:]
        )
        required = 1 - gap_eV / energies
        possible = (required[:-1] <= beta * np.sqrt(high).real + 1e-12) & (
            required[1:] >= beta * np.sqrt(low).real - 1e-12
        )
        for j in np.flatnonzero(possible):
            lo, hi = energies[j : j + 2]
            a, b = eps[j : j + 2]
            # Local coordinate t in [0,1]. Eliminate k from n²-k²=Re eps
            # and 2nk=Im eps. Check the unsquared phase to reject aliases.
            energy = Polynomial([lo, hi - lo])
            dielectric = Polynomial([a, b - a])
            u2 = (energy - gap_eV) ** 2
            v2 = (beta * energy) ** 2
            real_part = u2 - v2 * Polynomial(dielectric.coef.real)
            if a.imag == b.imag == 0:
                candidates = [gap_eV, *(lo + (hi - lo) * real_part.roots().real)]
            else:
                equation = 4 * u2 * real_part - (v2 * Polynomial(dielectric.coef.imag)) ** 2
                candidates = lo + (hi - lo) * equation.roots().real
            for value in (lo, hi, *candidates):
                if lo <= value <= hi:
                    n = np.sqrt(a + (b - a) * ((value - lo) / (hi - lo))).real
                    if abs(value * (1 - beta * n) - gap_eV) <= 1e-11 * value:
                        found.append(float(value))
        # A repeated root can split at order sqrt(machine epsilon).
        distinct = []
        for value in sorted(found):
            if not distinct or value - distinct[-1] > 1e-7 * value:
                distinct.append(value)
        matches.extend(distinct)
    return matches


def screen(
    profile, optics: OpticalResponse, kinetic_keV: int, max_order: int, n_cells: int
) -> dict:
    """Average over only the Bloch blocks carrying the bound 1→0 transition."""
    energy = kinetic_keV * 1000.0
    grid = {"max_order": max_order, "n_cells": n_cells}
    kernel = tds_kernel(profile, energy, **grid) + electronic_kernel(profile, energy, **grid)
    solver = DensityMatrixSolver(profile, energy, kernel, margin_eV=0.0)
    lines = emission_lines(solver, include_capture=False)
    pair = (lines.upper == 1) & (lines.lower == 0)
    gap = lines.delta_eV[pair]
    row = {**grid, "pair_blocks": int(gap.size)}
    if not gap.size:
        return {**row, "line": None}
    width = 2 * lines.hwhm_eV[pair]
    photons = line_energy_eV(gap, energy)
    ((lo, hi),) = optics.bands_eV
    covered = (photons >= lo) & (photons <= hi)
    _, beta = longitudinal_kinematics(energy)
    phases = []
    for block, delta in zip(lines.block[pair], gap, strict=True):
        roots = phase_matches(optics, float(delta), beta)
        phases.append(
            {
                "block": int(block),
                "gap_eV": float(delta),
                "forward_phase_matches_eV": roots,
                "extinction_k": [float(np.sqrt(optics.epsilon(root)).imag) for root in roots],
                "at_band_boundary": [root == lo or root == hi for root in roots],
            }
        )
    return {
        **row,
        "line": {
            "gap_eV": float(gap.mean()),
            "vacuum_forward_eV": float(photons.mean()),
            "vacuum_range_eV": [float(photons.min()), float(photons.max())],
            "blocks_in_optical_band": int(covered.sum()),
            "phase_diagnostics": phases,
            "transverse_fwhm_eV": float(width.mean()),
            "mean_fwhm_over_gap": float(np.mean(width / gap)),
        },
    }


def diamond_sensitivity(optics: OpticalResponse, row: dict, kinetic_keV: int) -> dict:
    """Move all knots to one reported error-bar side per coordinate.

    These four stress tests do not assume independent errors or establish
    a confidence interval. Reuse the central run's exact transverse gaps.
    """
    if row["line"] is None:
        return {}
    phases = row["line"]["phase_diagnostics"]
    _, beta = longitudinal_kinematics(kinetic_keV * 1000.0)
    scenarios = {}
    for label, variant in diamond_variants(optics).items():
        scenarios[label] = [phase_matches(variant, block["gap_eV"], beta) for block in phases]
    return scenarios


def diamond_variants(optics: OpticalResponse) -> dict[str, OpticalResponse]:
    """Shift one measured index component to each side of its error bars."""
    if optics.medium != "diamond":
        raise ValueError("diamond measurement required")
    data = np.loadtxt(Path(__file__).parent / "fixtures/submev/diamond.txt")
    energy, _, n, n_up, n_down, k, k_up, k_down = data.T
    scenarios = {}
    for label, index in (
        ("n_up", n + n_up + 1j * k),
        ("n_down", n - n_down + 1j * k),
        ("k_up", n + 1j * (k + k_up)),
        ("k_down", n + 1j * (k - k_down)),
    ):
        scenarios[label] = replace(
            optics, segments=((energy, index**2),), dataset_id=f"{optics.dataset_id}-{label}"
        )
    return scenarios


def main() -> None:
    rows = []
    for crystal in ("silicon", "diamond"):
        optics = response(crystal)
        profile = planar_profile(crystal, (1, 1, 1), 293.15, bonding_charge=True)
        independent = planar_profile(crystal, (1, 1, 1), 293.15, bonding_charge=False)
        for kev in (30, 50, 100, 200, 300, 500, 750, 1000):
            rows.append(
                {
                    "crystal": crystal,
                    "optical_band_eV": optics.bands_eV[0],
                    "fixture_sha256": optics.source_sha256,
                    "kinetic_keV": kev,
                    "independent_atom": screen(independent, optics, kev, 12, 8),
                    "bonding_charge": [
                        screen(profile, optics, kev, order, cells)
                        for order, cells in ((8, 4), (8, 8), (12, 8), (12, 16))
                    ],
                }
            )
            if crystal == "diamond":
                rows[-1]["finest_phase_sensitivity_eV"] = diamond_sensitivity(
                    optics, rows[-1]["bonding_charge"][-1], kev
                )
    json.dump(
        {"plane": [1, 1, 1], "temperature_K": 293.15, "cases": rows},
        sys.stdout,
        indent=2,
        allow_nan=False,
    )
    print()


if __name__ == "__main__":
    main()
