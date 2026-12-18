"""Planar thermal scattering in the matched diamond diagnostic (#585).

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pixi run --locked python -m checks.channeling_submev_scattering

Validation: cr-submev-scattering-overlap
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np

from checks.channeling_submev_match import centred_states, incident_grid, matched_mode
from checks.channeling_submev_slab import _mean_phase, reciprocal_factors
from checks.channeling_submev_width import response
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics, tds_kernel
from pyrite.montecarlo.channeling.bloch import _hamiltonian
from pyrite.montecarlo.spectrum.transition_radiation import _outgoing_root


def _adjoint(a):
    return a.conj().swapaxes(-1, -2)


def scattering_step(kernel, cutoff, step_ang, *, padding=0):
    """Common thin-screen channel on the electron and photon histories.

    The phase covariance in cr-lindblad-jump-operators gives the Gaussian
    phase-difference characteristic function. Use only the retained TDS
    covariance, symmetrized under momentum reversal, for both gain and loss.
    Zero thickness gives the identity. No energy loss or y resolution.

    Validation: cr-submev-scattering-overlap
    """
    if padding < 0:
        raise ValueError("require nonnegative padding")
    # Use only the retained columns of the wider unitary transform.
    # Its adjoint projects both sectors back without renormalization.
    covariance = kernel.cell_kernel(2 * (cutoff + padding) + 1).real
    diagonal = np.diag(covariance[0])
    factor = np.exp(step_ang * (covariance - (diagonal[:, None] + diagonal) / 2))
    return _screen(cutoff, factor)


def _screen(cutoff, factor):
    """Apply a common spatial multiplier, optionally Fourier transforming y too.

    The first axis of a 4D factor is conjugate to the signed y bin.
    Append zeros before the transform and project after inversion.
    A unit multiplier leaves every retained block unchanged.

    Validation: cr-submev-scattering-overlap, cr-submev-joint-transfer
    """
    size = 2 * cutoff + 1
    cells, grid, _ = factor.shape[-3:]
    multiplier = factor.reshape(-1, cells, 1, 1, grid, grid)
    # Order residues in FFT order, with negative frequencies above N/2.
    residues = np.fft.fftfreq(cells)
    wave = residues[:, None] + np.arange(-cutoff, cutoff + 1)
    basis = np.exp(2j * np.pi * np.arange(grid)[:, None] * wave[:, None, :] / grid) / np.sqrt(grid)

    def apply(rho):
        # Common carrier and photon shift are external to these periodic grids.
        blocks = rho.reshape(-1, cells, 2, size, 2, size).transpose(0, 1, 2, 4, 3, 5)
        u = basis[:, None, None]
        spatial = np.fft.fft(u @ blocks @ _adjoint(u), axis=1)
        if factor.ndim == 4:
            spatial = np.fft.fft(spatial, n=len(factor), axis=0)
            spatial = np.fft.ifft(spatial * multiplier, axis=0)[: len(blocks)]
        else:
            spatial *= multiplier
        mixed = np.fft.ifft(spatial, axis=1)
        result = _adjoint(u) @ mixed @ u
        return result.transpose(0, 1, 2, 4, 3, 5).reshape(rho.shape)

    return apply


def forward_orders(px, py, energy, qx):
    """Return two longitudinal offsets, x current and charge per unit normal current.

    Use the positive free mass shell of cr-recoil-line-energy and photon
    subtraction of Wistisen & Di Piazza Eq. (18). Momenta times c and
    photon energy in eV, density multiplied by c. Subtract the same
    on-axis 500 keV momentum from both branches. Difference of squares
    gives the symmetric vertex for a common potential and fixed py.
    In the soft limit the x weight tends to px/pz.

    Validation: cr-submev-forward-recoil
    """
    total = M_E_EV + 500_000
    p2 = total**2 - M_E_EV**2
    p = np.sqrt(p2)
    if not 0 < energy < 500_000 or not abs(qx) <= energy:
        raise ValueError("require physical photon energy and transverse momentum")
    loss_i = px**2 + py**2
    loss_f = (px - qx) ** 2 + py**2 + energy * (2 * total - energy)
    if not (np.all(loss_i < p2) and np.all(loss_f < p2)):
        raise ValueError("require propagating forward orders in both sectors")
    zi = np.sqrt(p2 - loss_i)
    zf = np.sqrt(p2 - loss_f)
    return (
        -loss_i / (p + zi),
        -loss_f / (p + zf),
        (2 * px - qx) / (zi + zf),
        (2 * total - energy) / (zi + zf),
    )


def _segments(
    profile,
    residues,
    k,
    cutoff,
    energy,
    eps,
    theta,
    length,
    steps,
    *,
    recoil_py_eV=None,
    incident=0,
    matrices=False,
):
    """Exact coherent p-mode transfer per cell and exterior leg coefficients.

    Schulz et al. Eq. (14), matched current of cr-submev-transition-current.
    Hold the two electron Hamiltonians fixed between screens. The incident
    sector carries the photon carrier in the quadratic model. There, with
    one cell and no scattering the
    sum of the two legs and the source block equals matched_mode at phi=0.

    For recoil use positive longitudinal momenta and unit normal flux
    with common potential -U/beta. A free vacuum track still cancels.

    Validation: cr-submev-scattering-overlap, cr-submev-forward-recoil
    """
    gamma, beta = longitudinal_kinematics(500_000)
    mu, sine = np.cos(theta), np.sin(theta)
    normal = _outgoing_root(eps - sine**2)
    if normal == 0 or eps == 0:
        raise ValueError("singular optical admittance")
    optical = energy * length * normal
    path = np.exp(1j * optical)
    _, (factor, r) = reciprocal_factors(eps, mu, normal, path**2)
    transmission = factor * path * (1 + r)
    reflection = factor * (1 + r * path**2) - mu
    qx = energy * sine
    g = profile.g_inv_ang
    centres = k + residues * g
    px = HBARC_EV_ANG * (centres[:, None] + g * np.arange(-cutoff, cutoff + 1))
    if recoil_py_eV is None:
        vx = (px - qx / 2) / (gamma * M_E_EV * beta)
        free = length * (energy / beta - qx * vx)
    else:
        zi, zf, vx, _ = forward_orders(px, recoil_py_eV, energy, qx)
        free = length * (zi - zf)
    vacuum = length * energy * mu
    if np.any(free <= vacuum):
        raise ValueError("free leg outside subluminal forward regime")
    forward = (vx - sine / mu) / (1j * (free - vacuum))
    backward = (vx + sine / mu) / (1j * (free + vacuum))
    left = transmission * forward[incident, cutoff]
    right = -mu * forward - reflection * backward

    def quadratic(shift, carrier):
        states = [centred_states(profile, gamma, u - shift, cutoff) for u in centres]
        vectors = np.stack([s.coefficients for s in states])
        phases = length * (carrier - np.stack([s.energies_eV for s in states])) / beta
        return vectors, phases

    def sector(vectors, phases):
        step = np.exp(1j * phases / steps)
        return vectors, phases, step, (vectors * step[:, None, :]) @ _adjoint(vectors)

    if recoil_py_eV is None:
        ci, pi, ei, ui = sector(*quadratic(0, energy))
        cf, pf, ef, uf = sector(*quadratic(qx / HBARC_EV_ANG, 0))
    else:
        # Only the Toeplitz potential is shared. Replace the entire
        # quadratic kinetic diagonal with the forward free dispersion.
        orders = np.arange(-cutoff, cutoff + 1)
        potential = _hamiltonian(profile, gamma, 0, orders)
        np.fill_diagonal(potential, profile.potential_eV[0])

        def forward_sector(offset):
            generator = offset[:, :, None] * np.eye(len(orders)) - potential / beta
            values, vectors = np.linalg.eigh(generator)
            return sector(vectors, length * values)

        ci, pi, ei, ui = forward_sector(zi)
        cf, pf, ef, uf = forward_sector(zf)
    phase = pi[:, None, :] - pf[:, :, None]
    scale = factor / steps
    direct = _adjoint(cf) @ ((vx - sine / normal)[:, :, None] * ci)
    direct *= scale * ei[:, None, :] * _mean_phase((optical - phase) / steps)
    reflected = _adjoint(cf) @ ((vx + sine / normal)[:, :, None] * ci)
    reflected *= scale * r * ef[:, :, None] * _mean_phase((optical + phase) / steps)
    down = cf @ direct @ _adjoint(ci)
    up = cf @ reflected @ _adjoint(ci)
    size = vx.shape[1]
    transfer = np.zeros((len(residues), 2 * size, 2 * size), complex)
    transfer[:, :size, :size] = ui
    transfer[:, size:, size:] = uf

    def matrix(index):
        transfer[:, size:, :size] = (
            np.exp(1j * optical * (1 - (index + 1) / steps)) * down
            + np.exp(1j * optical * (1 + index / steps)) * up
        )
        return transfer

    if matrices:
        return left, matrix, right

    def advance(rho, index):
        step = matrix(index)
        return step @ rho @ _adjoint(step)

    return left, advance, right


def propagate(
    profile,
    kernel,
    k_inv_ang,
    cutoff,
    energy,
    eps,
    theta,
    thickness_nm,
    steps,
    *,
    padding=0,
    resolved=False,
    recoil_py_eV=None,
):
    """Return dimensionless p-mode power and electron trace for a 500 keV wave.

    Schulz et al. Eq. (14) with the common stochastic phase of
    cr-lindblad-jump-operators. Carry the second moment of the incoming
    electron and accumulated emission together, including the exterior
    paths. Markov TDS, photon in xz (phi=0), fixed speed by default.
    Zero covariance recovers the coherent matched film, independently
    of depth subdivision. Optional padding discards out-of-window
    orders after each screen. With resolved=True keep the residue and
    order axes of both outputs. Setting recoil_py_eV switches to the
    forward mass shell at fixed y momentum times c. The same marginal
    x kicks at the incident rates act on both histories, with no y diffusion.

    Validation: cr-submev-scattering-overlap, cr-submev-forward-recoil
    """
    if not (
        steps > 0 and thickness_nm > 0 and energy > 0 and 0 <= theta < np.pi / 2 and eps.imag >= 0
    ):
        raise ValueError(
            "require positive steps, thickness and energy, passive film and forward mode"
        )
    cells = kernel.n_cells
    if cells % 2 == 0 or not np.isclose(kernel.period_ang, profile.period_ang):
        raise ValueError("require odd supercell count and matching period")
    depth = thickness_nm * 10
    left, advance, right = _segments(
        profile,
        np.fft.fftfreq(cells),
        k_inv_ang,
        cutoff,
        energy,
        eps,
        theta,
        depth / HBARC_EV_ANG,
        steps,
        recoil_py_eV=recoil_py_eV,
    )
    half = scattering_step(kernel, cutoff, depth / (2 * steps), padding=padding)
    full = scattering_step(kernel, cutoff, depth / steps, padding=padding)
    return _evolve(cutoff, steps, left, advance, right, half, full, resolved)


def _evolve(cutoff, steps, left, advance, right, half, full, resolved, *, incident=0):
    """Strang split the common screens and matched current as in propagate.

    Validation: cr-submev-scattering-overlap
    """
    cells = len(right)
    size = 2 * cutoff + 1
    initial = np.zeros(2 * size, complex)
    initial[cutoff], initial[size + cutoff] = 1, left
    rho = np.zeros((cells, 2 * size, 2 * size), complex)
    rho[incident] = np.outer(initial, initial.conj())
    rho = half(rho)
    for j in range(steps):
        rho = advance(rho, j)
        rho = half(rho) if j == steps - 1 else full(rho)
    diagonal = np.diagonal(rho, axis1=1, axis2=2).real
    before = diagonal[:, :size]
    cross = np.diagonal(rho[:, :size, size:], axis1=1, axis2=2)
    power = diagonal[:, size:] + abs(right) ** 2 * before + 2 * (right * cross).real
    if resolved:
        return power, before
    return float(power.sum()), float(before.sum())


def compare(profile, kernel, cutoff, steps, nodes, eps, theta):
    """Compare a single ray with and without retained TDS, at 70 eV."""
    gamma, _ = longitudinal_kinematics(500_000)
    if nodes:
        incident, weights = incident_grid(nodes)
    else:
        incident, weights = [0.35 * profile.g_inv_ang], [1.0]
    zero = replace(
        kernel,
        momentum_kernel=np.zeros_like(kernel.momentum_kernel),
        diagonal_coefficients=np.zeros_like(kernel.diagonal_coefficients),
    )
    scattered = coherent = check = 0.0
    max_trace_error = 0.0
    for k, weight in zip(incident, weights, strict=True):
        initial = centred_states(profile, gamma, k, cutoff)
        final = centred_states(profile, gamma, k - 70 * np.sin(theta) / HBARC_EV_ANG, cutoff)
        mode = matched_mode(initial, final, 70, eps, theta, 0, 100)
        coherent += weight * np.sum(abs(mode[1].sum(axis=0)) ** 2)
        power, trace = propagate(profile, kernel, k, cutoff, 70, eps, theta, 100, steps)
        scattered += weight * power
        max_trace_error = max(max_trace_error, abs(trace - 1))
        free, _ = propagate(profile, zero, k, cutoff, 70, eps, theta, 100, 2)
        check += weight * free
    return {
        "electron_cutoff": cutoff,
        "transfer_cutoff": kernel.max_order,
        "cells": kernel.n_cells,
        "steps": steps,
        "incident_nodes": nodes,
        "theta_rad": theta,
        "coherent": float(coherent),
        "zero_scattering": float(check),
        "with_tds": float(scattered),
        "fractional_change": float(scattered / coherent - 1),
        "max_trace_error": float(max_trace_error),
    }


def phase_errors(px, energy, theta, depth_ang):
    """Free mass shell of cr-recoil-line-energy, model equation, py=0.

    Compare the quadratic electron phase and the fixed-speed free-leg
    difference in _segments with forward longitudinal momenta (times c,
    all energies in eV). All errors in radians vanish at zero depth.

    Validation: cr-recoil-line-energy, cr-submev-scattering-overlap
    """
    gamma, beta = longitudinal_kinematics(500_000)
    total = gamma * M_E_EV
    p = total * beta
    q = energy * np.sin(theta)
    final2 = (total - energy) ** 2 - M_E_EV**2 - (px - q) ** 2
    if np.any(abs(px) >= p) or np.any(final2 <= 0) or total - energy <= M_E_EV:
        raise ValueError("require propagating forward orders")
    initial = np.sqrt(p**2 - px**2)
    final = np.sqrt(final2)
    length = depth_ang / HBARC_EV_ANG
    electron = length * (p - initial - px**2 / (2 * p))
    free = energy / beta - q * (px - q / 2) / p
    # Keep the carrier and mass fixed to isolate transverse curvature.
    shifted = np.sqrt(p**2 - (px - q) ** 2)
    curvature = length * (initial - shifted + q * (px - q / 2) / p)
    return electron, curvature, length * (initial - final - free)


def boundary_rows(profile, eps):
    """Change one of transfer support, propagation window and screen padding at a time."""
    g = profile.g_inv_ang
    k = 0.35 * g
    gamma, _ = longitudinal_kinematics(500_000)
    cells = 7
    for h, m, pad in (
        (13, 24, 0),
        (13, 24, 18),
        (17, 24, 0),
        (17, 24, 18),
        (17, 24, 36),
        (13, 36, 18),
        (17, 36, 0),
        (17, 36, 18),
    ):
        kernel = tds_kernel(profile, 500_000, n_cells=cells, max_order=h)
        orders = np.fft.fftfreq(cells)[:, None] + np.arange(-m, m + 1)
        px = HBARC_EV_ANG * (k + g * orders)
        for theta in (0.05, 0.25):
            power, before = propagate(
                profile, kernel, k, m, 70, eps, theta, 100, 128, padding=pad, resolved=True
            )
            initial = centred_states(profile, gamma, k, m)
            final = centred_states(profile, gamma, k - 70 * np.sin(theta) / HBARC_EV_ANG, m)
            mode = matched_mode(initial, final, 70, eps, theta, 0, 100)
            coherent = np.sum(abs(mode[1].sum(axis=0)) ** 2)
            electron, curvature, mismatch = phase_errors(px, 70, theta, 1000)
            yield {
                "electron_cutoff": m,
                "transfer_cutoff": h,
                "padding": pad,
                "theta_rad": theta,
                "coherent": float(coherent),
                "power": float(power.sum()),
                "trace_loss": float(1 - before.sum()),
                "power_outside_24": float(power[:, abs(np.arange(-m, m + 1)) > 24].sum()),
                "max_abs_px_c_eV": float(abs(px).max()),
                "max_electron_error_rad": float(electron.max()),
                "max_abs_curvature_rad": float(abs(curvature).max()),
                "power_above_0p1_rad_mismatch": float(power[abs(mismatch) > 0.1].sum()),
                "max_abs_mismatch_error_rad": float(abs(mismatch).max()),
                "electron_fraction_above_one_rad": float(before[electron > 1].sum()),
                "power_above_one_rad": float(power[electron > 1].sum()),
            }


def recoil_rows(profile, eps):
    """Pair each projected thermal calculation with its own coherent reference."""
    k = 0.35 * profile.g_inv_ang
    for h, m, steps in ((13, 24, 128), (17, 24, 128), (17, 24, 256), (17, 36, 128)):
        kernel = tds_kernel(profile, 500_000, n_cells=7, max_order=h)
        zero = replace(
            kernel,
            momentum_kernel=np.zeros_like(kernel.momentum_kernel),
            diagonal_coefficients=np.zeros_like(kernel.diagonal_coefficients),
        )
        for theta in (0.05, 0.25):
            for py in (None, 0, 50_000):
                if py == 50_000 and (m != 24 or h != 17 or steps != 128):
                    continue
                args = (k, m, 70, eps, theta, 100)
                coherent, _ = propagate(profile, zero, *args, 1, recoil_py_eV=py)
                power, trace = propagate(profile, kernel, *args, steps, padding=18, recoil_py_eV=py)
                yield {
                    "electron_cutoff": m,
                    "transfer_cutoff": h,
                    "steps": steps,
                    "theta_rad": theta,
                    "model": "quadratic" if py is None else "forward",
                    "fixed_py_c_eV": py,
                    "coherent": coherent,
                    "power": power,
                    "fractional_change": power / coherent - 1,
                    "trace_loss": 1 - trace,
                }


def single_kick(profile, k_inv_ang, cutoff, eps, theta, dx, dy, steps):
    """Dimensionless p power for a single kick at each depth j/steps.

    Schulz et al. Eq. (14) with cr-submev-forward-recoil, 500 keV,
    100 nm and 70 eV. Apply the same phase ramp (dx, dy in inverse Å)
    to both sectors by translating their basis centres. Positive z
    roots only. Zero shift recovers the unbroken film at every depth.

    Validation: cr-submev-single-kick
    """
    prefix, path = _kick_paths(profile, k_inv_ang, cutoff, eps, theta, steps)
    amplitudes = _exit_amplitudes(prefix, path, k_inv_ang + dx, dy)
    return np.array([np.sum(abs(row) ** 2) for row in amplitudes])


def _kick_paths(profile, k_inv_ang, cutoff, eps, theta, steps):
    """Unbroken incident histories and matched path constructor.

    Validation: cr-submev-single-kick
    """
    if steps < 1 or not 0 <= theta < np.pi / 2 or eps.imag < 0:
        raise ValueError("require positive steps, forward photon and passive film")

    def path(x, y):
        return _segments(
            profile,
            np.zeros(1),
            x,
            cutoff,
            70,
            eps,
            theta,
            1000 / HBARC_EV_ANG,
            steps,
            recoil_py_eV=y * HBARC_EV_ANG,
            matrices=True,
        )

    left, before, _ = path(k_inv_ang, 0)
    size = 2 * cutoff + 1
    prefix = np.zeros((steps + 1, 2 * size), complex)
    prefix[0, cutoff], prefix[0, size + cutoff] = 1, left
    for j in range(steps):
        prefix[j + 1] = before(j)[0] @ prefix[j]

    return prefix, path


def _exit_amplitudes(prefix, path, dx, dy):
    """Matched projection for cr-submev-single-kick at each depth.

    Validation: cr-submev-single-kick
    """
    steps = len(prefix) - 1
    size = prefix.shape[1] // 2
    _, after, right = path(dx, dy)
    # Propagate the exit projection back to each kick plane. This is
    # composition of linear maps, with no complex conjugation.
    suffix = np.hstack((np.diag(right[0]), np.eye(size)))
    amplitudes = np.empty((steps + 1, size), complex)
    for j in range(steps, -1, -1):
        amplitudes[j] = suffix @ prefix[j]
        if j:
            suffix = suffix @ after(j - 1)[0]
    return amplitudes


def density_jump(density, cutoff):
    """Principal root of projected nuclear density divided by its mean.

    Nonnegative-index Fourier coefficients (including zero) in inverse cubic Å.
    GKSL local-rate ansatz, uniform density gives identity.

    Validation: cr-submev-local-kick
    """
    from scipy.linalg import toeplitz

    size = 2 * cutoff + 1
    if len(density) < size or density[0].real <= 0:
        raise ValueError("require positive mean and all density harmonics")
    values, vectors = np.linalg.eigh(toeplitz(density[:size] / density[0]))
    if values.min() < -1e-12:
        raise ValueError("negative projected density")
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.conj().T


def local_response(profile, k_inv_ang, cutoff, eps, theta, steps):
    """Return fractional power variation callback(dx, dy) and mean rate ratio.

    Lindblad dissipator on both matched amplitudes (Schulz et al. Eq. 14),
    with a shared density_jump and carrier shifts in inverse Å. Same film
    as single_kick. Average uniformly in depth per unit uniform optical
    depth. Uniform density recovers the single-kick ratio minus one.

    Validation: cr-submev-local-kick
    """
    prefix, path = _kick_paths(profile, k_inv_ang, cutoff, eps, theta, steps)
    if eps == 1 and not np.any(profile.potential_eV):
        raise ValueError("require nonzero baseline power")
    jump = density_jump(profile.nuclear_density, cutoff)

    def apply(states):
        blocks = states.reshape(steps + 1, 2, -1)
        return (blocks @ jump.T).reshape(states.shape)

    kicked = apply(prefix)
    rates = np.sum(abs(kicked[:, : 2 * cutoff + 1]) ** 2, axis=1)
    base = _exit_amplitudes(prefix, path, k_inv_ang, 0)
    loss = _exit_amplitudes(apply(kicked), path, k_inv_ang, 0)
    interference = np.sum((base.conj() * loss).real, axis=1)
    norm = np.trapezoid(np.sum(abs(base) ** 2, axis=1))
    if norm == 0:
        raise ValueError("require nonzero baseline power")

    def variation(dx, dy):
        gain = _exit_amplitudes(kicked, path, k_inv_ang + dx, dy)
        return np.trapezoid(np.sum(abs(gain) ** 2, axis=1) - interference) / norm

    return variation, np.trapezoid(rates) / steps


def kick_rows(profile, eps):
    """Sample both x signs and an out-of-plane shift beyond the joint window."""
    for cutoff, steps in ((12, 128), (12, 256), (24, 256), (24, 512)):
        for theta in (0.05, 0.25):
            for dx, dy in ((0, 0), (-40, 0), (40, 0), (0, 80), (40, 80), (-40, 80)):
                power = single_kick(
                    profile, 0.35 * profile.g_inv_ang, cutoff, eps, theta, dx, dy, steps
                )
                yield dict(
                    electron_cutoff=cutoff,
                    steps=steps,
                    theta_rad=theta,
                    dx_inv_ang=dx,
                    dy_inv_ang=dy,
                    entrance=power[0],
                    centre=power[steps // 2],
                    exit=power[-1],
                    uniform_depth_mean=np.trapezoid(power) / steps,
                )


def main():
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    optics = response("diamond")
    eps = optics.epsilon(70)
    if sys.argv[1:] not in ([], ["--boundary"], ["--recoil"], ["--kick"]):
        raise SystemExit(
            "usage: python -m checks.channeling_submev_scattering [--boundary | --recoil | --kick]"
        )
    if sys.argv[1:]:
        rows, settings = {
            "--kick": (kick_rows, {}),
            "--recoil": (recoil_rows, {"cells": 7, "padding": 18}),
            "--boundary": (boundary_rows, {"cells": 7, "steps": 128}),
        }[sys.argv[1]]
        json.dump(
            {
                "medium": "diamond(111)",
                "temperature_K": 293.15,
                "bonding_charge": True,
                "kinetic_keV": 500,
                "thickness_nm": 100,
                "energy_eV": 70,
                "phi_rad": 0,
                "polarization": "p",
                "optical_sha256": optics.source_sha256,
                "incident_k_over_g": 0.35,
                **settings,
                "rows": list(rows(profile, eps)),
            },
            sys.stdout,
            allow_nan=False,
            indent=2,
        )
        print()
        return
    rows = []
    for cells, h, m, steps in (
        (7, 9, 12, 32),
        (7, 9, 12, 64),
        (7, 9, 12, 128),
        (7, 9, 12, 256),
        (3, 9, 12, 128),
        (13, 9, 12, 128),
        (7, 9, 18, 128),
        (7, 5, 18, 128),
        (7, 13, 18, 128),
        (7, 13, 24, 128),
        (7, 17, 24, 128),
        (7, 17, 24, 256),
    ):
        kernel = tds_kernel(profile, 500_000, n_cells=cells, max_order=h)
        for theta in (0.05, 0.25):
            rows.append(compare(profile, kernel, m, steps, 0, eps, theta))
    beam = []
    for cells, h, m, steps, nodes in (
        (3, 5, 8, 16, 64),
        (3, 5, 8, 16, 128),
        (3, 5, 8, 16, 256),
        (3, 5, 8, 32, 128),
        (5, 5, 8, 32, 128),
        (5, 5, 10, 32, 128),
        (5, 8, 10, 32, 128),
        (5, 8, 10, 64, 128),
    ):
        kernel = tds_kernel(profile, 500_000, n_cells=cells, max_order=h)
        beam.append(compare(profile, kernel, m, steps, nodes, eps, 0.25))
    report = {
        "medium": "diamond(111)",
        "temperature_K": 293.15,
        "bonding_charge": True,
        "thickness_nm": 100,
        "kinetic_keV": 500,
        "energy_eV": 70,
        "phi_rad": 0,
        "polarization": "p",
        "optical_sha256": optics.source_sha256,
        "single_wave": {"incident_k_over_g": 0.35, "rows": rows},
        "aligned_gaussian_beam": {"plane_normal_rms_rad": 0.002, "sigma_limit": 6, "rows": beam},
    }
    json.dump(report, sys.stdout, allow_nan=False, indent=2)
    print()


if __name__ == "__main__":
    main()
