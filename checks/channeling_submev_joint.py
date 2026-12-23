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


def partition_bins(bins, inner_order, inner_bin):
    """Split finite Einstein gain (inverse Å) by orthogonal prediction.

    For each PSD residue block K of cr-lindblad-jump-operators, project
    onto the span of inner rows in a Gram factor. The predicted covariance
    K[:,I] K[I,I]^+ K[I,:] retains all cross correlations. Its Schur
    complement vanishes on I for resolved rank. Independent orders give a hard split.
    Use each channel's own loss as in cr-submev-joint-transfer.

    Validation: cr-submev-transfer-partition
    """
    h = bins[0].shape[-1] // 2
    if not 0 <= inner_order <= h or not 0 <= inner_bin < len(bins):
        raise ValueError("inner window must lie inside the transfer grid")
    inner = slice(h - inner_order, h + inner_order + 1)
    predicted, residual = [], []
    for j, block in enumerate(bins):
        if j > inner_bin:
            part = np.zeros_like(block)
        else:
            values, vectors = np.linalg.eigh(block[:, inner, inner])
            tol = values.shape[-1] * np.finfo(float).eps * values[:, -1:]
            scale = np.zeros_like(values)
            np.divide(1, np.sqrt(values.clip(min=0)), out=scale, where=values > tol)
            factor = block[:, :, inner] @ (vectors * scale[:, None, :])
            part = factor @ factor.conj().swapaxes(-1, -2)
        predicted.append(part)
        residual.append(block - part)
    return predicted, residual


def joint_generator(kernel, bins, grid, width, *, complex_gain=False):
    """Common screen generator in inverse Å for a padded periodic y grid.

    Fourier transform the signed gain as in cr-planar-exit-out-of-plane.
    Preserve complex spatial gain for angular amplitudes. The original
    projected comparison averages with the conjugate screen.
    Loss uses the zero-frequency diagonal for every frequency. At eta=0
    this reduces to the marginal screen of cr-submev-scattering-overlap.

    Validation: cr-submev-joint-transfer, cr-submev-angular-amplitudes
    """
    if width < 2 * len(bins) - 1:
        raise ValueError("y grid must resolve all signed transfers")
    gain = np.stack([replace(kernel, momentum_kernel=b).cell_kernel(grid) for b in bins])
    if not complex_gain:
        gain = gain.real
    diagonal = np.diag(gain.sum(axis=0)[0]).real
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
    complex_gain=False,
):
    """Resolve power and electron trace by final y bin for a 100 nm film.

    Apply the common Einstein phase between matched segments (Schulz
    et al. Eq. 14, forward vertex of cr-submev-forward-recoil). The 70 eV
    p mode has q_y=0, so the sectors share each y kick. Start at p_y=0.
    In the quadratic limit the common y phase drops out of each block.

    Validation: cr-submev-joint-transfer, cr-submev-angular-amplitudes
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
    generator = joint_generator(
        kernel, bins, 2 * (cutoff + padding) + 1, len(y) + 2 * y_padding, complex_gain=complex_gain
    )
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


def partition_rows(profile, eps):
    """Compare hard truncation, prediction and the full finite screen."""
    for h, m, steps in ((11, 16, 32), (13, 16, 32), (13, 18, 64)):
        kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=h)
        # Place the upper edge of bin 8 exactly at 64 inverse Å.
        spacing = 64 / 8.5
        bins = transfer_bins(profile, kernel, spacing, 13)
        predicted, residual = partition_bins(bins, 9, 8)
        hard = np.zeros_like(bins)
        inner = slice(h - 9, h + 10)
        hard[:9, :, inner, inner] = np.asarray(bins[:9])[:, :, inner, inner]
        for name, channel in (("hard", hard), ("predicted", predicted), ("full", bins)):
            for theta in (0.05, 0.25):
                power, trace = joint_power(
                    profile, kernel, channel, spacing, 16, m, 15, steps, eps, theta
                )
                yield dict(
                    x_transfer_order=h,
                    x_electron_order=m,
                    steps=steps,
                    theta_rad=theta,
                    channel=name,
                    mean_depth=1000 * np.trace(channel, axis1=-2, axis2=-1).real.sum(),
                    power=power.sum(),
                    trace_loss=1 - trace.sum(),
                    min_residual_eigenvalue_inv_ang=np.linalg.eigvalsh(residual).min(),
                )


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--partition"]):
        raise SystemExit("usage: python -m checks.channeling_submev_joint [--partition]")
    produce = partition_rows if sys.argv[1:] == ["--partition"] else rows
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
            rows=list(produce(diamond, optics.epsilon(70))),
        ),
        sys.stdout,
        allow_nan=False,
        indent=2,
    )
    print()
