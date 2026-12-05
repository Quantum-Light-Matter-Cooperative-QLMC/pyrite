"""Private catalog, depth, and detector assembly for planar channeling."""

from typing import Any

import numpy as np

from ..._util.kernel_backend import kernel_backend
from ...materials.attenuation import _mu_total_inv_ang, _resolve_composition, _stack_tau
from ...materials.crystal import M_E_EV
from . import _native_emission
from .dipole import _denominator, boosted_dipole_pattern, dipole_stokes


def _cluster_rows(pairs, order, cluster_tol_eV):
    """Group adjacent unresolved transitions sharing a final state."""
    native = _native_emission.cluster_rows(pairs, order, cluster_tol_eV)
    if native is not None:
        return native
    clusters: list[list[int]] = []
    for j in order:
        if clusters:
            last = pairs[clusters[-1][-1]]
            item = pairs[j]
            if last["block"] == item["block"] and last["lower"] == item["lower"]:
                tol = (
                    0.5 * (last["hwhm"] + item["hwhm"])
                    if cluster_tol_eV is None
                    else float(cluster_tol_eV)
                )
                if item["delta"] - last["delta"] <= tol:
                    clusters[-1].append(j)
                    continue
        clusters.append([j])
    rows: list[dict[str, Any]] = []
    for cluster in clusters:
        items = [pairs[j] for j in cluster]
        weight = np.array([item["rate"] for item in items])
        strongest = items[int(np.argmax(weight))]

        def mean(key, items=items, weight=weight):
            return float(np.dot(weight, [item[key] for item in items]) / weight.sum())

        rows.append(
            {
                "block": strongest["block"],
                "kind": strongest["kind"],
                "upper": strongest["upper"],
                "lower": strongest["lower"],
                "amp": strongest["amp"],
                "delta": mean("delta"),
                "hwhm": mean("hwhm"),
                "max_hwhm": max(item["hwhm"] for item in items),
                "exponent": mean("exponent"),
                "strength": float(weight.sum()),
                "members": (
                    np.array([item["lower"] for item in items]),
                    np.array([item["upper"] for item in items]),
                    np.array([item["amp"] for item in items], dtype=complex),
                ),
            }
        )

    return rows


def _direction_nodes(aperture_rad: float, n_aperture: int):
    """Offsets ``(r, chi, weight)`` over a cone of half angle ``aperture_rad``."""
    if aperture_rad <= 0.0:
        return np.zeros(1), np.zeros(1), np.ones(1)
    x, w = np.polynomial.legendre.leggauss(n_aperture)
    radius = 0.5 * aperture_rad * (x + 1.0)
    radial = 0.5 * aperture_rad * w * np.sin(radius)
    n_chi = 2 * n_aperture
    chi = 2.0 * np.pi * (np.arange(n_chi) + 0.5) / n_chi
    r_grid, chi_grid = np.meshgrid(radius, chi, indexing="ij")
    weight = np.repeat(radial[:, None], n_chi, axis=1) * (2.0 * np.pi / n_chi)
    return r_grid.ravel(), chi_grid.ravel(), (weight / weight.sum()).ravel()


def _reference_directions(
    flat,
    theta,
    phi,
    normal,
    aperture,
    divergence,
    lines,
    history,
    line_yield,
    energies,
    sigma_gamma_rel,
    absorption,
    layers,
):
    gamma = lines.gamma
    radius, chi, ap_weight = aperture
    psi, psi_weight = divergence
    for d, (t0, p0) in enumerate(zip(theta.ravel(), phi.ravel(), strict=True)):
        n0 = np.array([np.sin(t0) * np.cos(p0), np.sin(t0) * np.sin(p0), np.cos(t0)])
        t1 = np.array([np.cos(t0) * np.cos(p0), np.cos(t0) * np.sin(p0), -np.sin(t0)])
        t2 = np.array([-np.sin(p0), np.cos(p0), 0.0])
        for r, c, wa in zip(radius, chi, ap_weight, strict=True):
            n = np.cos(r) * n0 + np.sin(r) * (np.cos(c) * t1 + np.sin(c) * t2)
            normal_cosine = float(n @ normal)
            if absorption and abs(normal_cosine) < 1e-12:
                continue
            for s, wp in zip(psi, psi_weight, strict=True):
                ye = n[1] * np.cos(s) - n[2] * np.sin(s)
                ze = n[1] * np.sin(s) + n[2] * np.cos(s)
                theta_e = float(np.arctan2(np.hypot(n[0], ye), ze))
                phi_e = float(np.arctan2(ye, n[0]))
                if absorption:
                    centre = lines.delta_eV / float(_denominator(gamma, theta_e))
                    e_grid = np.broadcast_to(centre[:, None], (lines.size, history.z_ang.size))
                    tau = _stack_tau(
                        layers, history.z_ang[None, :] * normal[2], normal_cosine, e_grid
                    )
                    attenuated = np.exp(-np.asarray(tau, dtype=float))
                    yields = history.integrate(history.rates * attenuated.T)
                else:
                    yields = line_yield
                weight = wa * wp * float(boosted_dipole_pattern(theta_e, phi_e, gamma))
                bound_part, capture_part, free_part = lines.kind_spectra(
                    energies, yields, theta_e, sigma_gamma_rel
                )
                total = weight * (bound_part + capture_part + free_part)
                stokes = dipole_stokes(theta_e, phi_e, gamma)
                flat[0][d] += total
                flat[1][d] += weight * capture_part
                flat[2][d] += total * stokes[0]
                flat[3][d] += total * stokes[1]
                flat[4][d] += weight * free_part


def detector_spectra(
    solver,
    lines,
    history,
    line_yield,
    energies,
    theta,
    phi,
    normal,
    *,
    thickness_ang,
    absorption,
    layers,
    energy_spread_eV,
    aperture_rad,
    divergence_y_rad,
    n_aperture,
    n_divergence,
):
    """Integrate line and Stokes spectra over the cone and beam divergence."""
    shape = theta.shape
    spectrum = np.zeros(shape + (energies.size,))
    capture = np.zeros_like(spectrum)
    free_free = np.zeros_like(spectrum)
    q_sum = np.zeros_like(spectrum)
    u_sum = np.zeros_like(spectrum)
    if lines.size and np.any(line_yield > 0.0):
        if absorption and layers is None:
            layers = [
                (
                    0.0,
                    float(thickness_ang) * normal[2],
                    _resolve_composition(solver.profile.crystal),
                )
            ]
        gamma = lines.gamma
        sigma_gamma_rel = float(energy_spread_eV) / M_E_EV / gamma
        radius, chi, ap_weight = _direction_nodes(float(aperture_rad), n_aperture)
        if divergence_y_rad > 0.0:
            nodes, psi_weight = np.polynomial.hermite_e.hermegauss(n_divergence)
            psi = divergence_y_rad * nodes
            psi_weight = psi_weight / psi_weight.sum()
        else:
            psi, psi_weight = np.zeros(1), np.ones(1)
        aperture = radius, chi, ap_weight
        divergence = psi, psi_weight
        flat = [a.reshape(-1, energies.size) for a in (spectrum, capture, q_sum, u_sum, free_free)]
        if not _native_directions(
            flat,
            theta,
            phi,
            normal,
            aperture,
            divergence,
            lines,
            history,
            line_yield,
            energies,
            sigma_gamma_rel,
            absorption,
            layers,
        ):
            _reference_directions(
                flat,
                theta,
                phi,
                normal,
                aperture,
                divergence,
                lines,
                history,
                line_yield,
                energies,
                sigma_gamma_rel,
                absorption,
                layers,
            )
    with np.errstate(divide="ignore", invalid="ignore"):
        stokes_out = np.stack([q_sum / spectrum, u_sum / spectrum], axis=-1)
    return spectrum, capture, free_free, stokes_out


def segment_advance(solver, segment, step, stopping_eV_per_ang):
    """Prepare one constant-depth advance shared by equally spaced samples.

    Legacy propagation flushed flux at every step. Its free-flux reduction
    summed each step's array before adding the next step. Keep that order
    while recording only the sampled endpoint. Stopping can also flush and
    reproject inside a step, so retain its original propagation schedule.
    """
    if stopping_eV_per_ang:

        def advance_stopping(rho, entry):
            result = solver.propagate(
                segment,
                step,
                initial=(rho, entry),
                stopping_eV_per_ang=stopping_eV_per_ang,
            )
            return result.final_density, result.total_flux[-1], float(result.bound_population[-1])

        return advance_stopping

    if segment <= 0.0 or step <= 0.0:
        raise ValueError("thickness_ang and dz_ang must be positive")
    steps = max(1, int(round(segment / step)))
    solver.restore_entry_basis()
    ops = solver._operators(restricted=True)
    advance, can_batch = solver._depth_steps(ops, np, "cpu", None)
    dz = segment / steps
    half = ops.restrict(solver._propagators(dz, solver.hbar_v0))
    evolve = _native_segment(solver, half, dz, steps) if can_batch else None

    def advance_endpoint(rho, entry):
        restricted = ops.restrict(rho)
        free_total = overflow_total = 0.0
        if evolve is None:
            for _ in range(steps):
                restricted, free_step, overflow_step = advance(half, restricted, dz, solver._scale)
                free_total += float((0.0 + free_step).sum())
                overflow_total += float(0.0 + overflow_step)
        else:
            restricted, free, overflow = evolve(restricted)
            for free_step, overflow_step in zip(free, overflow, strict=True):
                free_total += float(free_step.sum())
                overflow_total += float(overflow_step)
        final = ops.expand(restricted)
        return final, (entry + free_total + overflow_total) + 0.0, solver.bound_population(final)

    return advance_endpoint


def _native_segment(solver, half, dz, steps):
    from numba import get_num_threads

    from pyrite import _native

    # _depth_steps populated the basis-local stepper with these same operators.
    stepper = solver.basis.operators["restricted_native_stepper"]
    threads = get_num_threads()

    def advance(rho):
        return _native.quantum_planar_segment(
            stepper,
            half,
            rho,
            dz,
            solver._scale,
            steps,
            threads=threads,
        )

    return advance


def _native_directions(
    flat,
    theta,
    phi,
    normal,
    aperture,
    divergence,
    lines,
    history,
    line_yield,
    energies,
    sigma_gamma_rel,
    absorption,
    layers,
):
    if kernel_backend() != "rust" or energies.ndim != 1:
        return False
    # Preserve the legacy per-ray layer handling for custom iterables and
    # the empty stack. The standard stack can evaluate EPDL on all rays.
    if absorption and (
        not isinstance(layers, (list, tuple))
        or not layers
        or any(
            not isinstance(layer, (list, tuple))
            or len(layer) != 3
            or not all(
                isinstance(bound, (float, int, np.floating, np.integer)) and np.isfinite(bound)
                for bound in layer[:2]
            )
            or not isinstance(layer[2], (list, tuple))
            for layer in layers
        )
    ):
        return False
    from numba import get_num_threads

    from pyrite import _native

    rays, active = _ray_parameters(theta, phi, normal, aperture, divergence, lines, absorption)
    if rays is None:
        # Preserve the reference exception and its ordering for singular
        # polarization frames.
        return False
    attenuation = None
    if absorption:
        centre = lines.delta_eV[None, :] / rays[..., 0][active, None]
        bounds = []
        mu = np.zeros(rays.shape[:2] + (len(layers), lines.size))
        if centre.size:
            for i, (top, bottom, composition) in enumerate(layers):
                bounds.extend((float(top), float(bottom)))
                mu[:, :, i, :][active] = _mu_total_inv_ang(composition, centre)
        else:
            # Every ray was grazing. The reference never reads the stack.
            return True
        intervals = np.diff(history.z_ang)
        if history.interval_weight is not None:
            intervals = intervals * history.interval_weight
        attenuation = (
            history.z_ang * normal[2],
            intervals,
            np.ascontiguousarray(history.rates.T).ravel(),
            np.asarray(bounds),
            mu.ravel(),
        )
    bins = _native.quantum_planar_spectrum(
        np.ascontiguousarray(energies),
        rays.ravel(),
        rays.shape[1],
        lines._native_pack[1],
        np.ascontiguousarray(line_yield),
        sigma_gamma_rel,
        attenuation,
        threads=get_num_threads(),
    )
    for i, part in enumerate(flat):
        part[:] = bins[:, :, i]
    return True


def _ray_parameters(theta, phi, normal, aperture, divergence, lines, absorption):
    """Build the aperture/divergence product grid in reference quadrature order."""
    radius, chi, ap_weight = aperture
    psi, psi_weight = divergence
    t, p = theta.ravel(), phi.ravel()
    st, ct, sp, cp = np.sin(t), np.cos(t), np.sin(p), np.cos(p)
    n0 = np.stack((st * cp, st * sp, ct), axis=-1)
    t1 = np.stack((ct * cp, ct * sp, -st), axis=-1)
    t2 = np.stack((-sp, cp, np.zeros_like(p)), axis=-1)
    r, c = radius[:, None], chi[:, None]
    n = np.cos(r) * n0[:, None] + np.sin(r) * (np.cos(c) * t1[:, None] + np.sin(c) * t2[:, None])
    cosine = n @ normal
    x, y, z = (n[..., i, None] for i in range(3))
    cs, ss = np.cos(psi), np.sin(psi)
    ye, ze = y * cs - z * ss, y * ss + z * cs
    t_e = np.arctan2(np.hypot(x, ye), ze)
    p_e = np.arctan2(ye, x)
    cosine = np.broadcast_to(cosine[..., None], t_e.shape)
    active = ~(np.abs(cosine) < 1e-12) if absorption else np.ones(t_e.shape, dtype=bool)
    t_active, p_active = t_e[active], p_e[active]
    gamma = lines.gamma
    try:
        stokes = dipole_stokes(t_active, p_active, gamma)
    except ValueError:
        return None, None
    denom = _denominator(gamma, t_active)
    measure = np.broadcast_to(ap_weight[:, None] * psi_weight, t_e.shape)
    rays = np.zeros(t_e.shape + (6,))
    rays[..., 2] = cosine
    rays[active] = np.column_stack(
        (
            denom,
            np.cos(t_active) / (gamma**2 * lines.beta * denom),
            cosine[active],
            measure[active] * boosted_dipole_pattern(t_active, p_active, gamma),
            stokes,
        )
    )
    return rays.reshape(t.size, radius.size * psi.size, 6), active.reshape(
        t.size, radius.size * psi.size
    )
