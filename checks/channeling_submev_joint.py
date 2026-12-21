"""Joint thermal kicks in the matched 500 keV diamond film (#585).

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_joint

Validation: cr-submev-joint-transfer
"""

import json
import sys
from dataclasses import replace

import numpy as np

from checks.channeling_submev_scattering import _evolve, _screen, _segments, propagate
from checks.channeling_submev_width import response
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.channeling import tds_kernel
from pyrite.montecarlo.channeling.operators import (
    _geometric_edges,
    _panels,
    _site_densities,
    _tds_momentum,
    _transverse_covariances,
)


def transfer_bins(profile, kernel, spacing, count):
    """Integrate both signs of q_y in each nearest grid bin, in inverse Å.

    Use the Einstein gain of cr-lindblad-jump-operators before the cosine
    transform of cr-planar-exit-out-of-plane. Require even y scattering.
    Truncate at count * spacing, so halving spacing and doubling count
    preserves transfer support. Summing recovers the truncated x marginal.

    Validation: cr-submev-joint-transfer
    """
    cov = _transverse_covariances(profile, None)
    if spacing <= 0 or count < 1 or any(xy != 0 for _, xy, _ in cov.values()):
        raise ValueError("require positive grid and even y covariance")
    h = kernel.max_order
    sites = _site_densities(profile, 2 * h)
    edges = _geometric_edges(0.05, count * spacing)
    bins = []
    for j in range(count + 1):
        lo = max(0, j - 0.5) * spacing
        hi = min(count, j + 0.5) * spacing
        panels = np.unique(np.clip(edges, lo, hi))
        bins.append(
            _tds_momentum(
                profile.g_inv_ang,
                kernel.n_cells,
                h,
                sites,
                cov,
                kernel.hbar_v_eV_ang,
                2 * h,
                _panels(panels),
            )
        )
    return bins


def joint_generator(kernel, bins, grid, width):
    """Common screen generator in inverse Å for a padded periodic y grid.

    Fourier transform the signed gain as in cr-planar-exit-out-of-plane.
    Loss uses the zero-frequency diagonal for every frequency. At eta=0
    this reduces to the marginal screen of cr-submev-scattering-overlap.

    Validation: cr-submev-joint-transfer
    """
    if width < 2 * len(bins) - 1:
        raise ValueError("y grid must resolve all signed transfers")
    gain = np.stack([replace(kernel, momentum_kernel=b).cell_kernel(grid).real for b in bins])
    diagonal = np.diag(gain.sum(axis=0)[0])
    cosine = np.cos(2 * np.pi * np.outer(np.fft.fftfreq(width), np.arange(len(bins))))
    return np.tensordot(cosine, gain, axes=1) - (diagonal[:, None] + diagonal) / 2


def joint_power(
    profile,
    kernel,
    bins,
    spacing,
    window,
    cutoff,
    padding,
    steps,
    eps,
    theta,
    *,
    forward=True,
    y_padding=None,
):
    """Resolve power and electron trace by final y bin for a 100 nm film.

    Apply the common Einstein phase between matched segments (Schulz
    et al. Eq. 14, forward vertex of cr-submev-forward-recoil). The 70 eV
    p mode has q_y=0, so the sectors share each y kick. Start at p_y=0.
    In the quadratic limit the common y phase drops out of each block.

    Validation: cr-submev-joint-transfer
    """
    if y_padding is None:
        y_padding = len(bins) - 1
    if min(window, padding, y_padding) < 0 or spacing <= 0 or steps < 1:
        raise ValueError("invalid propagation grid")
    cells = kernel.n_cells
    y = np.arange(-window, window + 1)
    incident = cells * window
    py = np.repeat(y, cells)[:, None] * spacing * HBARC_EV_ANG
    legs = _segments(
        profile,
        np.tile(np.fft.fftfreq(cells), len(y)),
        0.35 * profile.g_inv_ang,
        cutoff,
        70,
        eps,
        theta,
        1000 / HBARC_EV_ANG,
        steps,
        recoil_py_eV=py if forward else None,
        incident=incident,
    )
    generator = joint_generator(kernel, bins, 2 * (cutoff + padding) + 1, len(y) + 2 * y_padding)
    half = np.exp(generator * (500 / steps))
    outputs = _evolve(
        cutoff,
        steps,
        *legs,
        _screen(cutoff, half),
        _screen(cutoff, half**2),
        True,
        incident=incident,
    )
    return tuple(a.reshape(len(y), -1).sum(axis=1) for a in outputs)


def rows(profile, eps):
    for h, m, pad, spacing, qmax, ymax, steps, ypad in (
        (5, 8, 6, 8, 32, 48, 32, 1),
        (5, 8, 6, 8, 32, 96, 32, 1),
        (5, 8, 6, 4, 32, 96, 32, 1),
        (5, 8, 6, 4, 64, 96, 32, 1),
        (5, 8, 6, 4, 64, 96, 32, 2),
        (5, 8, 12, 4, 64, 96, 32, 1),
        (5, 12, 6, 4, 64, 96, 32, 1),
        (5, 12, 6, 4, 64, 96, 64, 1),
        (5, 12, 10, 4, 64, 96, 64, 1),
        (9, 12, 10, 4, 64, 96, 64, 1),
    ):
        kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=h)
        bins = transfer_bins(profile, kernel, spacing, qmax // spacing)
        marginal = replace(kernel, momentum_kernel=sum(bins))
        for theta in (0.05, 0.25):
            fixed, trace = propagate(
                profile,
                marginal,
                0.35 * profile.g_inv_ang,
                m,
                70,
                eps,
                theta,
                100,
                steps,
                padding=pad,
                recoil_py_eV=0,
            )
            power, before = joint_power(
                profile,
                kernel,
                bins,
                spacing,
                ymax // spacing,
                m,
                pad,
                steps,
                eps,
                theta,
                y_padding=ypad * (qmax // spacing),
            )
            yield dict(
                x_transfer_order=h,
                x_electron_order=m,
                x_padding=pad,
                y_spacing_inv_ang=spacing,
                y_transfer_inv_ang=qmax,
                y_window_inv_ang=ymax,
                y_padding_bins=ypad * (qmax // spacing),
                steps=steps,
                theta_rad=theta,
                fixed_power=fixed,
                fixed_trace_loss=1 - trace,
                joint_power=power.sum(),
                joint_trace_loss=1 - before.sum(),
                fractional_shift=power.sum() / fixed - 1,
                power_above_48_inv_ang=power[
                    np.abs(np.arange(-ymax, ymax + 1, spacing)) > 48
                ].sum(),
            )


if __name__ == "__main__":
    diamond = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    optics = response("diamond")
    json.dump(
        dict(
            medium="diamond(111)",
            temperature_K=293.15,
            bonding_charge=True,
            kinetic_keV=500,
            thickness_nm=100,
            energy_eV=70,
            phi_rad=0,
            polarization="p",
            optical_sha256=optics.source_sha256,
            incident_k_over_g=0.35,
            cells=3,
            rows=list(rows(diamond, optics.epsilon(70))),
        ),
        sys.stdout,
        allow_nan=False,
        indent=2,
    )
    print()
