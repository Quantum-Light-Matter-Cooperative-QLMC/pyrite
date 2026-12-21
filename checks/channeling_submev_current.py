"""Depth-dependent transverse-current diagnostic for 500 keV diamond(111).

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_current

Validation: cr-submev-current-correlation
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np

from checks.channeling_submev_slab import _mean_phase, overlap, reciprocal_factors
from checks.channeling_submev_width import response
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.channeling import (
    DensityMatrixSolver,
    electronic_kernel,
    emission_lines,
    tds_kernel,
)
from pyrite.montecarlo.spectrum.transition_radiation import _outgoing_root


def correlation(group, gaps_eV, populations, step_ang):
    """Return C[i,j]=<J†(z_j) J(z_i)> divided by entrance mean square.

    Quantum regression in cr-line-shape for one secular bound 1→0
    LineGroup. Fixed speed, cr-dipole-rate amplitudes converted to relative
    transverse velocity. Populations are per block at entrance then at
    uniformly spaced midpoints. Collisionless limit is a mixture of phases.

    Validation: cr-submev-current-correlation
    """

    # At fixed beta the catalogue amplitude scales as gap**(3/2) * x_fi.
    # Remove sqrt(gap) to obtain velocity up to a common complex factor.
    current = group.amplitude / np.sqrt(gaps_eV)
    norm = populations[0] @ abs(current) ** 2
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("no positive entrance current")
    n = len(populations) - 1
    i, j = np.triu_indices(n)
    lag = np.arange(n) * step_ang
    modes = np.exp(lag[:, None] * group.eigenvalues)
    seed = (populations[1:] * current) @ group.left.T
    weights = seed * (current.conj() @ group.right)
    values = (weights @ modes.T)[i, j - i] / norm
    result = np.empty((n, n), complex)
    result[i, j] = values
    result[j, i] = values.conj()
    np.fill_diagonal(result, populations[1:] @ abs(current) ** 2 / norm)
    return result


def weighted_overlap(energy_eV, eps, mu, beta, thickness_nm, matrix):
    """Dimensionless azimuth-mean film response for a sampled correlation.

    Schulz et al. Eqs. (14),(19), cr-submev-slab-overlap geometry.
    External direction cosine mu. Discretize the source correlation on
    equal depth cells and integrate optical and transit phases within cells.
    Single coherent phase converges to the prescribed-current overlap.

    Validation: cr-submev-current-correlation
    """
    count = matrix.shape[0]
    scale = thickness_nm * 10 / HBARC_EV_ANG
    normal = _outgoing_root(np.asarray(eps, complex) - (1 - mu**2))
    q = scale * energy_eV * normal
    s = np.asarray(scale * energy_eV / beta)
    # Integrate each travelling wave from the end with larger modulus.
    # b_i includes exp(+i E z / hbar v); C carries the transition phase.
    start = np.arange(count) / count
    end = start + 1 / count
    direct = (
        np.exp(1j * (s[..., None] * end + q[..., None] * (1 - end)))
        * _mean_phase((q - s) / count)[..., None]
    )
    reflected = (
        np.exp(1j * (q[..., None] + (q + s)[..., None] * start))
        * _mean_phase((q + s) / count)[..., None]
    )
    power = 0.0
    for factor, r in reciprocal_factors(eps, mu, normal, np.exp(2j * q)):
        b = (direct + r[..., None] * reflected) * factor[..., None] / count
        power = power + np.sum((b @ matrix) * b.conj(), axis=-1).real
    return power / 2


def setup(n_cells=16, scattering=True):
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    grid = dict(n_cells=n_cells, max_order=12)
    kernel = tds_kernel(profile, 500_000, **grid) + electronic_kernel(profile, 500_000, **grid)
    if not scattering:
        kernel = replace(
            kernel,
            momentum_kernel=0 * kernel.momentum_kernel,
            diagonal_coefficients=0 * kernel.diagonal_coefficients,
        )
    solver = DensityMatrixSolver(profile, 500_000, kernel, margin_eV=0.0)
    lines = emission_lines(solver, include_capture=False)
    pair = np.flatnonzero((lines.upper == 1) & (lines.lower == 0))
    if not pair.size:
        raise ValueError("no bound 1→0 group")
    group = lines.groups[lines.group[pair[0]]]
    if not np.array_equal(group.lines, pair) or any(len(lines.members[i][1]) != 1 for i in pair):
        raise ValueError("expected an isolated 1→0 group")
    return solver, group, lines.block[pair], lines.delta_eV[pair]


def history(solver, blocks, divergence_rad, thickness_nm, count, substeps):
    """Sample entry, cell midpoints, exit without renormalizing lost weight."""
    rho, free, outside = solver.entry_state(divergence_rad=divergence_rad)
    flux = float(free.sum()) + outside
    step = thickness_nm * 10 / count
    populations = [rho[blocks, 1, 1].real]
    entry_bound = solver.bound_population(rho)
    for interval in range(count + 1):
        distance = step / 2 if interval in (0, count) else step
        result = solver.propagate(distance, step / substeps, initial=(rho, flux))
        rho, flux = result.final_density, result.total_flux[-1]
        populations.append(rho[blocks, 1, 1].real)
    return (
        np.array(populations),
        float(entry_bound),
        float(result.bound_population[-1]),
        float(flux),
    )


def calculate(context, divergence_rad, thickness_nm, count, substeps):
    solver, group, blocks, gaps = context
    pop, entry, exit_bound, flux = history(
        solver, blocks, divergence_rad, thickness_nm, count, substeps
    )
    c = correlation(group, gaps, pop[:-1], thickness_nm * 10 / count)
    eig_min = float(np.linalg.eigvalsh(c)[0])
    if eig_min < -1e-10 or not np.isfinite(c).all():
        raise ValueError(f"invalid current correlation: {eig_min}")
    weights = pop[0] * abs(group.amplitude) ** 2 / gaps
    return (
        c,
        weights / weights.sum(),
        {
            "depth_cells": count,
            "steps_per_cell": substeps,
            "entry_bound": entry,
            "exit_bound": exit_bound,
            "exit_flux": flux,
            "upper_entry": float(pop[0].sum()),
            "upper_exit": float(pop[-1].sum()),
            "mean_current_square_relative": float(c.trace().real / count),
            "minimum_eigenvalue": eig_min,
        },
    )


def compare(optics, beta, gaps, weights, matrix, thickness_nm, angle, angles, subdivisions):
    """Uniform band and cone averages as in cr-submev-slab-overlap."""
    ((knots, _),) = optics.segments
    energy = np.r_[
        np.linspace(knots[:-1], knots[1:], subdivisions, endpoint=False).T.ravel(), knots[-1]
    ]
    nodes, w = np.polynomial.legendre.leggauss(angles)
    mu = 1 - (1 - nodes) * np.sin(angle / 2) ** 2

    def average(eps):
        pieces = []
        for start in range(0, len(energy), 64):
            sel = slice(start, start + 64)
            e = energy[sel, None]
            dielectric = eps[sel, None]
            evolving = weighted_overlap(e, dielectric, mu, beta, thickness_nm, matrix)
            frozen = (
                overlap(e[..., None], dielectric[..., None], mu[:, None], beta, gaps, thickness_nm)
                @ weights
            )
            pieces.append(np.stack((evolving @ w, frozen @ w), axis=1))
        return np.trapezoid(np.concatenate(pieces), energy, axis=0) / (2 * np.ptp(energy))

    film, frozen = average(optics.epsilon(energy))
    vacuum, frozen_vacuum = average(np.ones_like(energy))
    return {
        "half_angle_rad": angle,
        "angles": angles,
        "subdivisions": subdivisions,
        "film": float(film),
        "vacuum": float(vacuum),
        "film_over_vacuum": float(film / vacuum),
        "frozen_film": float(frozen),
        "frozen_vacuum": float(frozen_vacuum),
        "film_over_frozen_film": float(film / frozen),
    }


def main():
    optics = response("diamond")
    rows = []
    for cells in (16, 32, 64):
        context = setup(cells)
        solver, _, blocks, gaps = context
        for d in (10, 50, 100) if cells == 16 else (100,):
            for depth, steps in (
                ((64, 4), (128, 2), (128, 4), (256, 2)) if cells == 16 else ((256, 2),)
            ):
                matrix, weights, row = calculate(context, 0.002, d, depth, steps)
                quadrature = [(6, 1)]
                if depth == 256 and cells == 16 and d == 100:
                    quadrature += [(12, 1), (12, 2)]
                rows.append(
                    {
                        "bloch_cells": cells,
                        "blocks": blocks.tolist(),
                        "entry_current_weights": weights.tolist(),
                        "gap_eV": gaps.tolist(),
                        "thickness_nm": d,
                        **row,
                        "cones": [
                            compare(optics, solver.beta0, gaps, weights, matrix, d, theta, n, m)
                            for n, m in quadrature
                            for theta in (0.05, 0.25)
                        ],
                    }
                )
    json.dump(
        {
            "optical_sha256": optics.source_sha256,
            "photon_band_eV": optics.bands_eV[0],
            "medium": "diamond(111)",
            "kinetic_keV": 500,
            "temperature_K": 293.15,
            "divergence_rad": 0.002,
            "incidence_rad": 0.0,
            "max_order": 12,
            "margin_eV": 0.0,
            "cases": rows,
        },
        sys.stdout,
        allow_nan=False,
        indent=2,
    )
    print()


if __name__ == "__main__":
    main()
