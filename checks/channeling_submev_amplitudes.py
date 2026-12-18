"""Diamond film with finite-angle free-carbon amplitudes (#585).

Validation: cr-submev-angular-amplitudes
"""

import json
from dataclasses import replace
from io import BytesIO

import numpy as np

from checks.channeling_submev_joint import joint_power
from checks.channeling_submev_width import response
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics, tds_kernel
from pyrite.montecarlo.channeling.operators import (
    _geometric_edges,
    _panels,
    _site_densities,
    _transverse_covariances,
)
from pyrite.xsgen._run import run_program
from pyrite.xsgen.elsepa.deck import ElsepaDeck
from pyrite.xsgen.elsepa.parse import parse_dcs
from pyrite.xsgen.sources import resolve_source, source_digest
from pyrite.xsgen.toolchain import build


def angular_gain(x, y, k, variance, panel, *, scalar=False):
    """Return gain per site per transverse momentum area [Å^4].

    ELSEPA DPWA panel (mu, F, G) in Å, normal incidence, x orders on
    last axis and common positive y in Å^-1, beam k in Å^-1. Trace out
    spin per event or use a positive scalar of equal differential cross
    section. Include forward solid angle and centered Einstein covariance
    (isotropic variance in Å²), before site harmonics and quadrature.
    Zero variance gives zero. See cr-submev-transfer-tail.

    Validation: cr-submev-angular-amplitudes
    """
    radius = np.hypot(x, y)
    if k <= 0 or variance < 0 or np.any(radius >= k):
        raise ValueError("require forward propagating orders and nonnegative variance")
    cosine = np.sqrt(1 - (radius / k) ** 2)
    mu = (radius / k) ** 2 / (2 * (1 + cosine))
    grid, direct, flip = panel
    f = np.interp(mu, grid, direct)
    g = np.interp(mu, grid, flip)
    if scalar:
        amplitudes = np.hypot(abs(f), abs(g))[..., None]
    else:
        unit = np.divide(g, radius, out=np.zeros_like(g), where=radius > 0)
        amplitudes = np.stack([f, -y * unit, x * unit], axis=-1)
    amplitudes = amplitudes / (k * np.sqrt(cosine)[..., None])
    gram = amplitudes @ amplitudes.conj().swapaxes(-2, -1)
    transfer = np.stack(np.broadcast_arrays(x, y, 2 * k * mu), axis=-1)
    diff = transfer[..., :, None, :] - transfer[..., None, :, :]
    coherent = np.exp(-2 * variance * k**2 * mu)
    return gram * (
        np.exp(-0.5 * variance * np.sum(diff**2, axis=-1))
        - coherent[..., :, None] * coherent[..., None, :]
    )


def carbon_panel():
    """Read the last (only) energy. Factorization would suppress amplitudes."""
    source = resolve_source("elsepa")
    deck = replace(ElsepaDeck.free_atom(6, (500000,)), high_energy_factorization=0)
    name = deck.output_names[0]
    run = run_program(
        build(source, "elscata"),
        data_dirs=source.data_dirs,
        stdin_text=deck.render(),
        outputs=(name, "scatamp.dat"),
    )
    dcs = parse_dcs(run.outputs[name])
    _, mu, fr, fi, gr, gi = np.loadtxt(BytesIO(run.outputs["scatamp.dat"])).T
    f, g = fr + 1j * fi, gr + 1j * gi
    # Both Fortran tables round each component to six significant digits.
    ratio = (abs(f) ** 2 + abs(g) ** 2) / dcs.dcs_cm2_sr
    if not np.array_equal(mu, dcs.mu) or not np.allclose(ratio, 1, rtol=2e-5, atol=0):
        raise ValueError("ELSEPA amplitude and cross-section panels disagree")
    return (mu, f * 1e8, g * 1e8), dict(
        deck=deck.render(),
        elsepa_digest=source_digest(source),
        max_relative_dcs_error=float(abs(ratio - 1).max()),
    )


def angular_bins(profile, kernel, panel, spacing, count, order, *, scalar):
    """Integrate both y signs per bin and apply static site harmonics.

    Use cr-submev-joint-transfer bins trimmed to the common signed range.
    The spin trace is even in y.
    The result in inverse Å vanishes with the nuclear density.

    Validation: cr-submev-angular-amplitudes
    """
    h = kernel.max_order
    variance, xy, yy = _transverse_covariances(profile)["C"]
    if xy != 0 or variance != yy:
        raise ValueError("require isotropic carbon")
    gamma, beta = longitudinal_kinematics(500000)
    k = gamma * beta * M_E_EV / HBARC_EV_ANG
    density = _site_densities(profile, 2 * h)["C"]
    i = np.arange(2 * h + 1)
    sites = density[2 * h + i[:, None] - i]
    half = profile.g_inv_ang / (2 * kernel.n_cells)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = kernel.wavevectors()[None, :, :] + half * nodes[:, None, None]
    edges = _geometric_edges(0.05, count * spacing)
    for j in range(count + 1):
        lo, hi = max(0, j - 0.5) * spacing, min(count, j + 0.5) * spacing
        ys, ws = _panels(np.unique(np.clip(edges, lo, hi)), order)
        block = np.zeros_like(kernel.momentum_kernel)
        for y, w in zip(ys, ws, strict=True):
            gain = angular_gain(x, y, k, variance, panel, scalar=scalar)
            block += 2 * w * half * np.einsum("a,arij->rij", weights, gain)
        # Unsigned residues put the final positive bin of each nonzero
        # residue beyond the negative limit. Keep a symmetric principal block.
        block[1:, -1, :] = 0
        block[1:, :, -1] = 0
        yield sites * block


def record():
    """Compare equal-diagonal screens on the same finite forward aperture."""
    panel, data = carbon_panel()
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    optics = response("diamond")
    spacing = 128 / 17
    rows = []
    for h, order in ((13, 8), (13, 16), (17, 8)):
        kernel = tds_kernel(profile, 500000, n_cells=3, max_order=h)
        for scalar in (True, False):
            bins = list(angular_bins(profile, kernel, panel, spacing, h, order, scalar=scalar))
            modes = []
            for theta in (0.05, 0.25):
                power, trace = joint_power(
                    profile,
                    kernel,
                    bins,
                    spacing,
                    20,
                    20,
                    19,
                    16,
                    optics.epsilon(70),
                    theta,
                    y_padding=17,
                    complex_gain=True,
                )
                modes.append(dict(theta_rad=theta, power=power.sum(), trace_loss=1 - trace.sum()))
            rows.append(
                dict(
                    transfer_order=h,
                    quadrature=order,
                    scalar=scalar,
                    mean_depth=1000 * np.trace(bins, axis1=-2, axis2=-1).real.sum(),
                    min_eigenvalue_inv_ang=np.linalg.eigvalsh(bins).min(),
                    modes=modes,
                )
            )
    return dict(
        **data,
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
        x_electron_order=20,
        x_padding=19,
        y_spacing_inv_ang=spacing,
        y_window_bins=20,
        y_padding_bins=17,
        steps=16,
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(record(), indent=2, allow_nan=False))
