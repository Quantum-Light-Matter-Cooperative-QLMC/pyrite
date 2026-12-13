"""Diagnostic planar 1→0 scattering widths for #585.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pixi run --locked python
checks/channeling_submev_width.py. No depth propagation, occupation weighting,
capture, optical correction or admission decision. The scattering kernels
are extrapolated below their validated regime.

Validation: cr-line-shape, cr-doppler-line-energy, optical-material-response
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from pyrite._util.hashing import file_sha256
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HC_EV_ANG
from pyrite.materials.optical import OpticalResponse
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    electronic_kernel,
    emission_lines,
    line_energy_eV,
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
    return {
        **row,
        "line": {
            "gap_eV": float(gap.mean()),
            "vacuum_forward_eV": float(photons.mean()),
            "vacuum_range_eV": [float(photons.min()), float(photons.max())],
            "blocks_in_optical_band": int(covered.sum()),
            "transverse_fwhm_eV": float(width.mean()),
            "mean_fwhm_over_gap": float(np.mean(width / gap)),
        },
    }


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
    json.dump(
        {"plane": [1, 1, 1], "temperature_K": 293.15, "cases": rows},
        sys.stdout,
        indent=2,
        allow_nan=False,
    )
    print()


if __name__ == "__main__":
    main()
