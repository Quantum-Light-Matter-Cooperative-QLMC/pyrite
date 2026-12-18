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


def record():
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
    deck = ElsepaDeck.free_atom(6, (499930, 500000))
    rows = []
    for panel in run_panels(build(source, "elscata"), source, deck):
        gamma, beta = longitudinal_kinematics(panel.energy_ev)
        k = gamma * beta * M_E_EV / HBARC_EV_ANG
        dcs = panel.mu, panel.dcs_cm2_sr * 1e16
        for h, y in ((5, 32), (5, 64), (9, 64)):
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


if __name__ == "__main__":
    print(json.dumps(record(), indent=2, allow_nan=False))
