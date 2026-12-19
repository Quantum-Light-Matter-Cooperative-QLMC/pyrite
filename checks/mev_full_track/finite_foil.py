"""Soft, paraxial radiation from fixed-energy elastic tracks in a foil (#440)."""

import argparse
import json

import numba
import numpy as np

from pyrite.materials.crystal import ALPHA_FS, HBARC_EV_ANG
from pyrite.montecarlo.transport.core_geometry import _rotate_direction_scalar
from pyrite.montecarlo.transport.scattering import _sample_cos_theta_elsepa, pack_elsepa_tables
from pyrite.xsgen.elsepa.high_energy import high_energy_panels

REST_EV = 510998.95
MATERIALS = {
    "W": (74, 19.3, 183.84, 1e9, (5, 25, 50, 100, 150)),
    "Au": (79, 19.32, 196.96657, 8e9, (3.8, 23)),
}
COMPONENTS = ("scattering", "interfaces", "cross", "total")


@numba.njit
def _score_ray(vertices, depths, angle, phase_rate, dielectric):
    """Return squared currents before the angular and logarithmic-energy weights.

    Validation: finite-foil-soft-radiation
    Feal & Vázquez Eqs. 5, 7, 14 and 33–34 in the soft forward limit.
    Vertices are (z in Å, gamma times the next segment's transverse slope).
    At zero thickness the two boundary currents cancel for a straight track.
    """
    result = np.empty((len(depths), 4))
    delta_x, delta_y = angle - vertices[0, 1:]
    vacuum = 1.0 + delta_x * delta_x + delta_y * delta_y
    medium = vacuum + dielectric
    entry_x = delta_x * (1.0 / medium - 1.0 / vacuum)
    entry_y = delta_y * (1.0 / medium - 1.0 / vacuum)
    phase = 0.0
    field_x = 0.0j
    field_y = 0.0j
    j = 0
    for i, depth in enumerate(depths):
        while j + 1 < len(vertices) and vertices[j + 1, 0] < depth:
            phase += phase_rate * (vertices[j + 1, 0] - vertices[j, 0]) * medium
            next_x, next_y = angle - vertices[j + 1, 1:]
            next_vacuum = 1.0 + next_x * next_x + next_y * next_y
            next_medium = next_vacuum + dielectric
            advance = complex(np.cos(phase), np.sin(phase))
            field_x += advance * (next_x / next_medium - delta_x / medium)
            field_y += advance * (next_y / next_medium - delta_y / medium)
            delta_x, delta_y = next_x, next_y
            vacuum, medium = next_vacuum, next_medium
            j += 1
        exit_phase = phase + phase_rate * (depth - vertices[j, 0]) * medium
        exit_wave = complex(np.cos(exit_phase), np.sin(exit_phase))
        boundary_x = entry_x + exit_wave * delta_x * (1.0 / vacuum - 1.0 / medium)
        boundary_y = entry_y + exit_wave * delta_y * (1.0 / vacuum - 1.0 / medium)
        scattering = abs(field_x) ** 2 + abs(field_y) ** 2
        interfaces = abs(boundary_x) ** 2 + abs(boundary_y) ** 2
        cross = 2.0 * (field_x * boundary_x.conjugate() + field_y * boundary_y.conjugate()).real
        total = abs(field_x + boundary_x) ** 2 + abs(field_y + boundary_y) ** 2
        result[i, :] = scattering, interfaces, cross, total
    return result


@numba.njit(parallel=True)
def _score_paths(vertices, offsets, depths, angles, angle_weights, phase_rates, dielectric):
    samples = np.zeros((len(angles), len(phase_rates), len(depths), 4))
    for history in numba.prange(len(angles)):
        path = vertices[offsets[history] : offsets[history + 1]]
        for energy_index in range(len(phase_rates)):
            for index, weight in enumerate(angle_weights[history]):
                if weight != 0.0:
                    samples[history, energy_index] += weight * _score_ray(
                        path,
                        depths,
                        angles[history, index],
                        phase_rates[energy_index],
                        dielectric[energy_index],
                    )
    return samples


def _elastic_paths(Z, number_density, energy_eV, max_depth, histories, seed):
    panels = high_energy_panels(Z, [3e8, energy_eV])
    log_e, log_rate, cdf, pdf, mu, guide = pack_elsepa_tables([[panels]], [[number_density]])[3:]
    mean_ang = 1e8 / np.exp(log_rate[-1])
    kinetic_keV = energy_eV / 1000
    gamma = 1.0 + energy_eV / REST_EV
    rng = np.random.default_rng(seed)
    vertices, offsets = [], [0]
    for _ in range(histories):
        z = 0.0
        ux, uy, uz = 0.0, 0.0, 1.0
        while z < max_depth:
            if uz <= 0:
                raise ValueError("forward-only foil pilot encountered a backward flight")
            vertices.append((z, gamma * ux / uz, gamma * uy / uz))
            z += rng.exponential(mean_ang) * uz
            if z < max_depth:
                cosine = _sample_cos_theta_elsepa(
                    kinetic_keV, rng.random(), log_e, cdf, pdf, mu, guide, 0, len(log_e)
                )
                ux, uy, uz = _rotate_direction_scalar(ux, uy, uz, cosine, 2 * np.pi * rng.random())
        offsets.append(len(vertices))
    return np.asarray(vertices), np.asarray(offsets), mean_ang


def _angular_samples(vertices, offsets, depth, samples, seed, radius):
    """Importance sample a fixed cone with a mixture centred along each path."""
    directions = np.empty((len(offsets) - 1, samples, 2))
    weights = np.empty(directions.shape[:2])
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        path = vertices[start:end]
        centre_idx = np.searchsorted(path[:, 0], np.linspace(0, depth, 9), side="right") - 1
        centres = path[centre_idx, 1:]
        component_centres = np.repeat(centres, 2, axis=0)
        scales = np.tile((1.0, 4.0), len(centres))
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        component, rad, az = rng.random((samples, 3)).T
        j = (component * len(scales)).astype(int)
        r = scales[j] * np.sqrt(rad / (1.0 - rad))
        u = component_centres[j] + r[:, None] * np.stack(
            (np.cos(2 * np.pi * az), np.sin(2 * np.pi * az)), axis=1
        )
        distance_sq = np.sum((u[:, None, :] - component_centres) ** 2, axis=2)
        density = np.mean(scales**2 / (np.pi * (scales**2 + distance_sq) ** 2), axis=1)
        directions[i] = u
        weights[i] = np.where(
            np.sum(u**2, axis=1) <= radius**2, ALPHA_FS / (np.pi**2 * samples * density), 0.0
        )
    return directions, weights


def _mean_and_se(values):
    return {
        "mean": values.mean(axis=0).tolist(),
        "se": (values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])).tolist(),
    }


def run(material, histories, angles, nodes, seed, radius, e146=False):
    Z, density, mass, kinetic, thickness_um = MATERIALS[material]
    if e146:
        if material != "Au":
            raise ValueError("E146 requires the 8 GeV Au beam")
        thickness_um = (3.0, 3.8, 4.6, 22.54, 23, 23.46, 196, 200, 204)
    depths = 1e4 * np.asarray(thickness_um)
    material_density = density * 6.02214076e23 / mass
    gamma = 1.0 + kinetic / REST_EV
    plasma_eV = 28.816 * np.sqrt(density * Z / mass)
    limits_eV = (1e5, 1e6) if material == "W" else (2e5, 2e6)
    if e146:
        limits_eV = (1e4, 4e7)
    lower, upper = np.log(limits_eV)
    x, w = np.polynomial.legendre.leggauss(nodes)
    w *= (upper - lower) / 2
    energy_eV = np.exp((upper + lower) / 2 + (upper - lower) / 2 * x)
    vertices, offsets, mfp = _elastic_paths(
        Z, material_density, kinetic, depths[-1], histories, seed
    )
    angular_nodes, angular_weights = _angular_samples(
        vertices, offsets, depths[-1], angles, seed + 1, radius
    )
    phase = energy_eV / (2 * gamma**2 * HBARC_EV_ANG)
    samples = _score_paths(
        vertices,
        offsets,
        depths,
        angular_nodes,
        angular_weights,
        phase,
        (gamma * plasma_eV / energy_eV) ** 2,
    )
    band = np.einsum("e,hedc->hdc", w, samples)
    doubling = {}
    if material == "W":
        doubling["100_um_minus_twice_50_um"] = _mean_and_se(band[:, 3] - 2 * band[:, 2])
        doubling["150_um_minus_1p5_times_100_um"] = _mean_and_se(band[:, 4] - 1.5 * band[:, 3])
    return dict(
        material=material,
        kinetic_eV=kinetic,
        plasma_eV=plasma_eV,
        thickness_um=thickness_um,
        mean_free_path_ang=mfp,
        histories=histories,
        total_flights=len(vertices),
        seed=seed,
        angular_nodes=angles,
        angular_radius_over_inverse_gamma=radius,
        max_trajectory_slope=float(np.linalg.norm(vertices[:, 1:], axis=1).max() / gamma),
        energy_limits_eV=limits_eV,
        energy_eV=energy_eV.tolist(),
        components=COMPONENTS,
        per_log_eV=_mean_and_se(samples),
        band=_mean_and_se(band),
        paired_thickness=doubling,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=MATERIALS, default="W")
    parser.add_argument("--e146", action="store_true", help="extended Au depths and energy band")
    parser.add_argument("--histories", type=int, default=256)
    parser.add_argument("--angles", type=int, default=192)
    parser.add_argument("--nodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=440)
    parser.add_argument("--radius", type=float, default=80)
    args = parser.parse_args()
    if args.histories < 2 or min(args.angles, args.nodes, args.radius) <= 0:
        parser.error("need at least two histories and positive quadrature sizes and radius")
    print(json.dumps(run(**vars(args)), allow_nan=False))
