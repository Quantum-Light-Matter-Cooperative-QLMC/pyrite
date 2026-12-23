"""Single-scattering transfer budget for the diamond film (#585).

pixi run --locked python -m checks.channeling_submev_tail

Validation: cr-submev-transfer-tail
"""

import json

import numpy as np

from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics
from pyrite.montecarlo.channeling.operators import (
    _Q_MAX_INV_ANG,
    _geometric_edges,
    _panels,
    _potential,
    _site_densities,
    _transfer_bins,
    _transverse_covariances,
)
from pyrite.xsgen.elsepa.deck import ElsepaDeck
from pyrite.xsgen.elsepa.generate import run_panels
from pyrite.xsgen.sources import resolve_source, source_digest
from pyrite.xsgen.toolchain import build


def aperture(radius, x_minus, x_plus, y_max):
    """Azimuth fraction inside the signed rectangle for a uniform ring.

    Intersect the x and y angular intervals in each quadrant. A ring
    inside all three positive distances has unit weight.

    Validation: cr-submev-transfer-tail
    """
    upper = np.arcsin(y_max / np.maximum(y_max, radius))
    return (
        sum(np.maximum(0, upper - np.arccos(x / np.maximum(x, radius))) for x in (x_minus, x_plus))
        / np.pi
    )


def integrate(k, beta, variance, column, x_minus, x_plus, y_max, dcs, order):
    """Dimensionless normal-incidence depths for independent carbon sites.

    cr-lindblad-jump-operators, zero harmonic, isotropic Einstein variance
    [Å²], column [Å⁻²]. Use Q dQ = k² dΩ/(2π) after azimuth averaging
    (k, Q and rectangle edges in Å⁻¹). Spin average the electrostatic
    Dirac projector overlap on shell. ELSEPA 2020
    already includes spin, with (mu, Å²/sr) input. Zero variance gives
    zero diffuse depth. The projected scalar comparison has no back leg.

    Validation: cr-submev-transfer-tail
    """
    mu_grid, values = dcs
    if mu_grid[0] != 0 or mu_grid[-1] != 1 or np.any(np.diff(mu_grid) <= 0):
        raise ValueError("require a full increasing ELSEPA panel")
    if min(x_minus, x_plus, y_max) <= 0 or 2 * k >= _Q_MAX_INV_ANG:
        raise ValueError("invalid window or beam outside the projected comparison range")
    sides = np.array([x_minus, x_plus, y_max, np.hypot(x_minus, y_max), np.hypot(x_plus, y_max)])
    # Convert each forward aperture breakpoint to full momentum transfer.
    r = sides[sides < k]
    breaks = r * np.sqrt(2 / (1 + np.sqrt(1 - (r / k) ** 2)))
    edges = np.unique(
        np.concatenate(
            (
                2 * k * np.sqrt(mu_grid),
                [np.sqrt(2) * k],
                breaks,
                sides[sides < _Q_MAX_INV_ANG],
                _geometric_edges(0.05, _Q_MAX_INV_ANG, 1.15),
            )
        )
    )
    q, weight = _panels(edges, order)
    measure = column * weight * q * (-np.expm1(-variance * q**2))
    scalar = measure * (_potential("C", q) / (HBARC_EV_ANG * beta)) ** 2 / (2 * np.pi)
    flat = aperture(q, x_minus, x_plus, y_max)
    shell = q < 2 * k
    mu = (q[shell] / (2 * k)) ** 2
    forward = mu < 0.5
    keep = aperture(q[shell] * np.sqrt(1 - mu), x_minus, x_plus, y_max)

    def split(depth):
        return dict(
            retained=np.sum((depth * keep)[forward]),
            missed=np.sum((depth * (1 - keep))[forward]),
            backward=np.sum(depth[~forward]),
            transport_total=np.sum(2 * mu * depth),
            transport_retained=np.sum((2 * mu * depth * keep)[forward]),
        )

    # Compare native linear panels with a power law between positive nodes.
    linear = np.interp(mu, mu_grid, values)
    power = linear.copy()
    positive = mu > mu_grid[1]
    power[positive] = np.exp(
        np.interp(np.log(mu[positive]), np.log(mu_grid[1:]), np.log(values[1:]))
    )
    solid = measure[shell] * (2 * np.pi / k**2)
    return dict(
        projected=dict(retained=np.sum(scalar * flat), missed=np.sum(scalar * (1 - flat))),
        spin_born=split(scalar[shell] * (1 - beta**2 * mu)),
        elsepa=split(solid * linear),
        elsepa_log=split(solid * power),
    )


def record(cases=((5, 32), (5, 64), (9, 64)), energies=(499930, 500000)):
    """Compare incident and post-photon energies at fixed column and window.

    Use the outer half-bin edges of cr-submev-joint-transfer. At one
    residue the two x limits coincide. No electronic stopping.

    Validation: cr-submev-transfer-tail
    """
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    variance, xy, yy = _transverse_covariances(profile)["C"]
    if xy != 0 or variance != yy:
        raise ValueError("require isotropic diamond")
    column = 1000 * _site_densities(profile, 0)["C"][0].real
    source = resolve_source("elsepa")
    deck = ElsepaDeck.free_atom(6, energies)
    rows = []
    for panel in run_panels(build(source, "elscata"), source, deck):
        gamma, beta = longitudinal_kinematics(panel.energy_ev)
        k = gamma * beta * M_E_EV / HBARC_EV_ANG
        dcs = panel.mu, panel.dcs_cm2_sr * 1e16
        for h, y in cases:
            bins = _transfer_bins(3, h)
            left, right = (np.array([-bins[0], bins[-1]]) + 0.5) * profile.g_inv_ang / 3
            rows.append(
                dict(
                    kinetic_eV=panel.energy_ev,
                    k_inv_ang=k,
                    x_order=h,
                    x_minus_inv_ang=left,
                    x_plus_inv_ang=right,
                    y_max_inv_ang=y,
                    elastic_total_cm2=panel.total_elastic_cm2,
                    panel_total_cm2=4 * np.pi * np.trapezoid(panel.dcs_cm2_sr, panel.mu),
                    **{
                        f"order_{n}": integrate(k, beta, variance, column, left, right, y, dcs, n)
                        for n in (8, 16)
                    },
                )
            )
    return dict(
        elsepa_digest=source_digest(source),
        deck=deck.render(),
        column_inv_ang2=column,
        variance_ang2=variance,
        projected_cutoff_inv_ang=_Q_MAX_INV_ANG,
        rows=rows,
    )


def weighted_kick(k, variance, column, sides, dcs, sectors, mean_power, order, *, variation=None):
    """First Poisson variation of the matched power for missed forward events.

    cr-submev-transfer-tail (normal incidence, isotropic independent displacements,
    log-log positive ELSEPA panel), cr-submev-single-kick (Schulz et al. Eq. 14).
    k and signed-side distances (negative x, positive x, y) in inverse Å,
    variance in Å², column in inverse Å², dcs=(mu, Å²/sr). Each sector gives
    (wave number, smallest and largest baseline x order), all in inverse Å.
    mean_power(dx, dy) averages over depth and is even in dy. Constant power
    gives zero relative change. Return admitted and excluded forward depths
    and admitted relative change separately for each x sign.

    Optional variation supplies the signed integrand directly.

    Validation: cr-submev-weighted-kick
    """
    x_minus, x_plus, y = sides
    grid, values = dcs
    if min(sides) <= 0 or not sectors or not all(-p < lo <= hi < p for p, lo, hi in sectors):
        raise ValueError("require positive window and propagating baseline orders")
    if grid[0] != 0 or grid[-1] != 1 or np.any(np.diff(grid) <= 0) or np.any(values <= 0):
        raise ValueError("require full positive ELSEPA panel")
    if variation is None:
        base = mean_power(0, 0)

        def variation(x, y):
            return mean_power(x, y) / base - 1

    def mu(r):
        return (r / k) ** 2 / (2 * (1 + np.sqrt(1 - (r / k) ** 2)))

    def depth(a, b):
        t, w = _panels([np.log(a), np.log(b)], order)
        u = np.exp(t)
        if a < grid[1]:
            raise ValueError("window below first positive ELSEPA node")
        cross = np.exp(np.interp(t, np.log(grid[1:]), np.log(values[1:])))
        # dOmega = 2 dmu dphi, double for the reflected y half.
        return u, 4 * column * w * u * cross * (-np.expm1(-4 * variance * k**2 * u))

    result = {}
    for label, sign, x in (("minus", -1, x_minus), ("plus", 1, x_plus)):
        phi, weights = _panels([0, np.arctan2(y, x), np.pi / 2], order)
        admitted = excluded = change = 0.0
        for angle, weight in zip(phi, weights, strict=True):
            c, s = sign * np.cos(angle), np.sin(angle)
            start = min(x / abs(c), y / s)
            if start >= k:
                continue
            # Squared transverse momentum is convex in baseline x order.
            stop = min(
                np.sqrt(p**2 - (b * s) ** 2) - b * c for p, lo, hi in sectors for b in (lo, hi)
            )
            split = mu(min(k, max(start, stop)))
            excluded += weight * depth(split, 0.5)[1].sum()
            if stop <= start:
                continue
            u, dt = depth(mu(start), split)
            radii = 2 * k * np.sqrt(u * (1 - u))
            delta = [variation(r * c, r * s) for r in radii]
            admitted += weight * dt.sum()
            change += weight * (dt @ delta)
        result[label] = dict(admitted=admitted, excluded=excluded, relative_change=change)
    return result


def power_record(*, local=False):
    """Weight the 500 keV single-kick probe by the uniform carbon column.

    Use the two cr-submev-forward-recoil shells at 70 eV. Zero thermal
    variance removes the entire diffuse contribution.

    Validation: cr-submev-weighted-kick
    """
    from checks.channeling_submev_scattering import local_response, single_kick
    from checks.channeling_submev_width import response

    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    optics = response("diamond")
    eps = optics.epsilon(70)
    variance, xy, yy = _transverse_covariances(profile)["C"]
    if xy != 0 or variance != yy:
        raise ValueError("require isotropic diamond")
    column = 1000 * _site_densities(profile, 0)["C"][0].real
    source = resolve_source("elsepa")
    deck = ElsepaDeck.free_atom(6, (500000,))
    (panel,) = run_panels(build(source, "elscata"), source, deck)
    dcs = panel.mu, panel.dcs_cm2_sr * 1e16
    g = profile.g_inv_ang
    bins = _transfer_bins(3, 9)
    sides = [(-bins[0] + 0.5) * g / 3, (bins[-1] + 0.5) * g / 3, 64]
    k, final = [np.sqrt(t * (t + 2 * M_E_EV)) / HBARC_EV_ANG for t in (500000, 499930)]
    rows = []
    # Hold the stricter cut fixed for one paired basis comparison.
    cases = (
        (6, 6, 64, 8),
        (6, 6, 64, 16),
        (6, 6, 128, 16),
        (6, 12, 128, 16),
        (12, 12, 128, 16),
        (12, 12, 128, 24),
    )
    if local:
        cases = (
            (6, 12, 128, 16),
            (9, 12, 128, 16),
            (12, 12, 64, 16),
            (12, 12, 128, 16),
            (12, 12, 128, 24),
        )
    for cutoff, domain, steps, order in cases:
        for theta in (0.05, 0.25):
            qx = 70 * np.sin(theta) / HBARC_EV_ANG
            lo, hi = (0.35 - domain) * g, (0.35 + domain) * g
            sectors = [(k, lo, hi), (final, lo - qx, hi - qx)]

            def mean_power(dx, dy, cutoff=cutoff, theta=theta, steps=steps):
                power = single_kick(profile, 0.35 * g, cutoff, eps, theta, dx, dy, steps)
                return np.trapezoid(power) / steps

            extra = {}
            variation = None
            if local:
                variation, rate = local_response(profile, 0.35 * g, cutoff, eps, theta, steps)
                extra = dict(mean_density_ratio=rate)
            rows.append(
                dict(
                    **extra,
                    electron_cutoff=cutoff,
                    domain_cutoff=domain,
                    steps=steps,
                    order=order,
                    theta_rad=theta,
                    **weighted_kick(
                        k,
                        variance,
                        column,
                        sides,
                        dcs,
                        sectors,
                        mean_power,
                        order,
                        variation=variation,
                    ),
                )
            )
    return dict(
        **({"jump": "principal root of projected relative nuclear density"} if local else {}),
        medium="diamond(111)",
        temperature_K=293.15,
        bonding_charge=True,
        thickness_nm=100,
        kinetic_keV=500,
        energy_eV=70,
        phi_rad=0,
        polarization="p",
        incident_k_over_g=0.35,
        optical_sha256=optics.source_sha256,
        elsepa_digest=source_digest(source),
        deck=deck.render(),
        column_inv_ang2=column,
        variance_ang2=variance,
        sides_inv_ang=sides,
        rows=rows,
    )


def window_record():
    """Compare finite screens with the same rectangles in the angular budget."""
    from checks.channeling_submev_joint import joint_power, transfer_bins
    from checks.channeling_submev_width import response
    from pyrite.montecarlo.channeling import tds_kernel

    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    optics = response("diamond")
    spacing = 128 / 17
    cases = [(h, n * spacing) for h in (13, 17) for n in (13, 17)]
    data = record(cases, (500000,))
    for row in data["rows"]:
        kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=row["x_order"])
        count = round(row["y_max_inv_ang"] / spacing)
        # Integrate separately: the terminal bin has half width.
        bins = transfer_bins(profile, kernel, spacing, count)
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
                32,
                optics.epsilon(70),
                theta,
                y_padding=17,
            )
            modes.append(dict(theta_rad=theta, power=power.sum(), trace_loss=1 - trace.sum()))
        row.update(
            y_bins=count,
            joint_depth=1000 * np.trace(bins, axis1=-2, axis2=-1).real.sum(),
            modes=modes,
        )
    return dict(
        **data,
        medium="diamond(111)",
        temperature_K=293.15,
        bonding_charge=True,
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
        steps=32,
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--windows"]:
        data = window_record()
    elif sys.argv[1:] in (["--power"], ["--local"]):
        data = power_record(local=sys.argv[1] == "--local")
    elif not sys.argv[1:]:
        data = record()
    else:
        raise SystemExit(
            "usage: python -m checks.channeling_submev_tail [--power | --local | --windows]"
        )
    print(json.dumps(data, indent=2, allow_nan=False))
