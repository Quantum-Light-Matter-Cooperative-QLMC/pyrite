"""Electron-relative D quadrature with exact DDCS rings and interpolated survival.

For one segment with tangent v, the uncollided cone yield at photon energy E is

    D(E) = int_cone sigma(E, theta) S(Omega, E) dOmega,

with theta measured from v and S the segment-mean narrow-beam survival along
Omega. sigma is sharply forward peaked at high energy, while S is smooth in
direction. The accepted solid angle is split into the full-ring and cut-ring
theta regions of the C route. Within each region, the arc-mean survival
S_bar(theta, E) is interpolated through ``order`` Gauss nodes. Cut rings use
the cosine coordinate that regularizes their tangency edges. sigma is integrated
exactly against each Lagrange basis function using the linear DDCS knot basis:

    D(E) ~= sum_m G_m(E) S_bar(theta_m, E),
    G_m(E) = int sin(theta) Delta_phi(theta) sigma(E, theta) l_m(theta) dtheta.

Arc means use Gauss-Legendre azimuth nodes on cut rings and uniform nodes on
full rings. The survival interpolant converges with ``order``. With S = 1 the
basis sums to one, so the result reproduces the C integral.

Validation: forward-cone-relative-escape
"""

import math

import numpy as np

from ._source_cone import _ring_azimuth, _ring_nodes, _ring_regions

_MAX_TILE_CELLS = 1 << 20
# Three possible face pairs cut one rectangular-slab row into at most four pieces.
_MAX_PIECES = 4


def _box_escape_pieces(segments, r0, r1, directions):
    """Linear escape pieces for one direction per row of a homogeneous box.

    Per-row counterpart of ``segment_escape_paths`` for a single uniform layer.
    It cuts where the nearest exit face switches and extrapolates the
    one-sided endpoint paths from 1/4 and 3/4 samples, as the production
    routine does.

    Validation: forward-cone-relative-escape
    """
    from pyrite.montecarlo.geometry import first_prism_exit
    from pyrite.montecarlo.spectrum.segment_escape import _cut_at_zero

    thickness = float(segments["thickness_ang"])
    width = segments.get("crystal_width_ang")
    height = segments.get("crystal_height_ang")
    n_rows = r0.shape[0]
    cuts = [np.zeros(n_rows), np.ones(n_rows)]
    if width is not None and height is not None:
        bounds = ((-width / 2.0, width / 2.0), (-height / 2.0, height / 2.0), (0.0, thickness))
        distances = []
        with np.errstate(divide="ignore", invalid="ignore"):
            for axis, (lower, upper) in enumerate(bounds):
                component = directions[:, axis]
                face = np.where(component > 0.0, upper, lower)
                live = np.abs(component) > 1.0e-12
                safe = np.where(live, component, 1.0)
                distances.append(
                    (
                        np.where(live, (face - r0[:, axis]) / safe, np.inf),
                        np.where(live, (face - r1[:, axis]) / safe, np.inf),
                    )
                )
            for i, (d0, d1) in enumerate(distances):
                for other0, other1 in distances[i + 1 :]:
                    cuts.append(_cut_at_zero(d0 - other0, d1 - other1, np))
    ordered = np.sort(np.stack(cuts, axis=1), axis=1)
    owner, part = np.nonzero(ordered[:, 1:] - ordered[:, :-1] > 1.0e-12)
    left = ordered[owner, part, None]
    span = ordered[owner, part + 1, None] - left
    delta = r1[owner] - r0[owner]

    def path(position):
        distance, _ = first_prism_exit(
            r0[owner] + position * delta,
            directions[owner],
            z_min_ang=0.0,
            z_max_ang=thickness,
            width_ang=width,
            height_ang=height,
        )
        return np.maximum(distance, 0.0)

    quarter = path(left + 0.25 * span)
    three_quarter = path(left + 0.75 * span)
    start = np.maximum(1.5 * quarter - 0.5 * three_quarter, 0.0)
    end = np.maximum(1.5 * three_quarter - 0.5 * quarter, 0.0)
    return owner, span[:, 0], start, end


def _lagrange(nodes, x):
    """Lagrange basis on ``nodes`` at ``x``; shape ``x.shape + (nodes.size,)``.

    Validation: forward-cone-relative-escape
    """
    x = np.asarray(x)[..., None]
    out = np.ones(x.shape[:-1] + (nodes.size,))
    for m, node in enumerate(nodes):
        for j, other in enumerate(nodes):
            if j != m:
                out[..., m] *= (x[..., 0] - other) / (node - other)
    return out


def _region_coordinate(t, start, stop, partial):
    """Map theta to [-1, 1]: linear on full rings, cosine-regularized on cut rings.

    Validation: forward-cone-relative-escape
    """
    width = stop - start
    unit = np.clip((t - start) / np.where(width > 0.0, width, 1.0), 0.0, 1.0)
    if partial:
        return 2.0 * np.arccos(1.0 - 2.0 * unit) / math.pi - 1.0
    return 2.0 * unit - 1.0


def _survival_nodes(tilt_cos, half_angle, order):
    """Coarse survival directions per row as ``(region, theta, phi, weight)``.

    ``phi`` is measured from the plane containing the tangent and cone axis.
    The weights average over each accepted arc.

    Validation: forward-cone-relative-escape
    """
    x, w = np.polynomial.legendre.leggauss(order)
    tilt_cos2, regions = _ring_regions(tilt_cos, half_angle)
    tilt_sin = np.sqrt((1.0 - tilt_cos2) * (1.0 + tilt_cos2))
    nodes = []
    for region, (start, stop, partial) in enumerate(regions):
        width = stop - start
        if partial:
            theta = start + width * (0.5 - 0.5 * np.cos((x + 1) * (math.pi / 2)))
            arc = _ring_azimuth(tilt_cos2, tilt_sin, theta, math.cos(half_angle))
            phi = 0.5 * arc[:, :, None] * x[None, None, :]
            weight = np.broadcast_to(0.5 * w, phi.shape)
        else:
            theta = start + width * (0.5 * (x + 1))
            uniform = 2.0 * math.pi * (np.arange(2 * order) + 0.5) / (2 * order)
            phi = np.broadcast_to(uniform, theta.shape + uniform.shape)
            weight = np.full(phi.shape, 1.0 / (2 * order))
        nodes.append((region, theta, phi, weight))
    return nodes


def _directions(tangent, axis, theta, phi):
    """Lab directions at electron-relative ``(theta, phi)``; phi = 0 faces the axis.

    Validation: forward-cone-relative-escape
    """
    cos_tilt = tangent @ axis
    across = axis - cos_tilt[:, None] * tangent
    norm = np.linalg.norm(across, axis=1)
    fallback = np.where(np.abs(tangent[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    fallback = fallback - np.sum(fallback * tangent, axis=1)[:, None] * tangent
    across = np.where(norm[:, None] > 1e-12, across, fallback)
    e1 = across / np.linalg.norm(across, axis=1)[:, None]
    e2 = np.cross(tangent, e1)
    shape = (tangent.shape[0],) + (1,) * (phi.ndim - 1)
    st, ct = np.sin(theta)[..., None], np.cos(theta)[..., None]
    return (
        ct[..., None] * tangent.reshape(shape + (3,))
        + st[..., None] * np.cos(phi)[..., None] * e1.reshape(shape + (3,))
        + st[..., None] * np.sin(phi)[..., None] * e2.reshape(shape + (3,))
    )


def _arc_geometry(segments, rows, axis, half_angle, order):
    """Escape pieces at the coarse survival directions of each row and region.

    Validation: forward-cone-relative-escape
    """
    tangent = np.asarray(segments["v_hat"], dtype=np.float64)[rows]
    r_mid = np.asarray(segments["r_mid"], dtype=np.float64)[rows]
    half = 0.5 * np.asarray(segments["L_ang"], dtype=np.float64)[rows][:, None]
    geometry = []
    for region, theta, phi, weight in _survival_nodes(tangent @ axis, half_angle, order):
        direction = _directions(tangent, axis, theta, phi).reshape(-1, 3)
        owner_row = np.repeat(np.arange(rows.size), phi.shape[1] * phi.shape[2])
        pieces = _box_escape_pieces(
            segments,
            (r_mid - half * tangent)[owner_row],
            (r_mid + half * tangent)[owner_row],
            direction,
        )
        geometry.append((region, pieces, weight))
    return geometry


def _arc_survival(geometry, n_rows, order, mu):
    """Arc-mean survival ``(rows, regions*order, energies)`` at the coarse nodes.

    Validation: forward-cone-relative-escape
    """
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission

    out = np.zeros((n_rows, 3 * order, mu.size))
    for region, (owner, fraction, start, end), weight in geometry:
        survival = fraction[:, None] * mean_transmission(start[:, None] * mu, end[:, None] * mu)
        per_direction = np.zeros((weight.size, mu.size))
        np.add.at(per_direction, owner, survival)
        averaged = np.einsum(
            "rmpe,rmp->rme", per_direction.reshape(weight.shape + (mu.size,)), weight
        )
        out[:, region * order : (region + 1) * order] = averaged
    return out


def _basis_weights(knots, tilt_cos, half_angle, angular_order, order):
    """Knot weights ``(rows, regions*order, knots)`` of each survival basis function.

    Validation: forward-cone-relative-escape
    """
    _, regions = _ring_regions(tilt_cos, half_angle)
    unit = np.polynomial.legendre.leggauss(order)[0]
    out = np.zeros((np.size(tilt_cos), 3 * order, knots.size))
    for region, t, measure, alpha in _ring_nodes(knots, tilt_cos, half_angle, angular_order):
        start, stop, partial = regions[region]
        basis = _lagrange(unit, _region_coordinate(t, start, stop, partial))
        weighted = measure[..., None] * basis
        cols = slice(region * order, (region + 1) * order)
        out[:, cols, :-1] += np.swapaxes((1.0 - alpha)[..., None] * weighted, 1, 2)
        out[:, cols, 1:] += np.swapaxes(alpha[..., None] * weighted, 1, 2)
    return out


def score_escape_relative(
    segments, composition, tables, cutoff_eV, axis, half_angle, rules, outputs, controls
):
    """Score D on the CPU in the electron frame with interpolated survival.

    Validation: forward-cone-relative-escape
    """
    from pyrite.materials.attenuation import (
        _finite_mu_or_raise,
        _mu_total_inv_ang,
        _normalize_composition,
    )
    from pyrite.montecarlo.spectrum._brem_block_setup import prepare_brem_rows
    from pyrite.montecarlo.spectrum.brem_bremslib import (
        _integrated_bremslib_segment_state,
        dielectric_scoring_factor,
        evaluate_bremslib,
        stage_bremslib_elements,
    )
    from pyrite.montecarlo.spectrum.brem_events import (
        _check_transport_partition,
        _scoring_plasma_eV,
    )

    angular_order, survival_order, photon_tile, chunk = controls
    if survival_order < 1:
        raise ValueError("survival order must be positive")
    _check_transport_partition(segments, cutoff_eV, tables)
    comp = _normalize_composition(None, None, composition)
    plasma = _scoring_plasma_eV(segments, {"composition": comp})
    ids, rows, length, energy = prepare_brem_rows(segments, segments["Ne"], xp=np, real=np.float64)
    tangent = np.asarray(segments["v_hat"], dtype=np.float64)
    staged, _ = stage_bremslib_elements(comp, tables, energy, strict=bool(plasma), array_module=np)
    n_basis = 3 * survival_order
    pieces = _MAX_PIECES * 3 * survival_order * 2 * survival_order
    largest = max(int(np.prod(table.scaled_ddcs_mb_sr.shape[1:])) for table in staged.values())
    # Each basis state gathers the incident-row DDCS tables in turn, as C does.
    row_tile = max(1, min(chunk, _MAX_TILE_CELLS // max(largest, pieces * photon_tile)))
    for start in range(0, rows.size, row_tile):
        tile = slice(start, start + row_tile)
        source = rows[tile]
        tilt_cos = tangent[source] @ axis
        weights = {
            element: _basis_weights(
                staged[element].theta_rad, tilt_cos, half_angle, angular_order, survival_order
            )
            for element, _ in comp
        }
        geometry = _arc_geometry(segments, source, axis, half_angle, survival_order)
        # Ring regions absent from the whole tile carry no weight.
        states = {
            element: [
                (m, _integrated_bremslib_segment_state(staged[element], energy[tile], basis))
                for m in range(n_basis)
                if np.any(basis := weights[element][:, m])
            ]
            for element, _ in comp
        }
        for col, energies, quadrature in rules:
            for first in range(0, energies.size, photon_tile):
                sl = slice(first, first + photon_tile)
                nodes = energies[sl]
                mu = _finite_mu_or_raise(_mu_total_inv_ang(comp, nodes), nodes, "D relative cone")
                survival = _arc_survival(geometry, source.size, survival_order, mu)
                yield_ = np.zeros((source.size, nodes.size))
                for element, density in comp:
                    table = staged[element]
                    # Number density [1/angstrom^3] times row length [angstrom] -> [1/cm^2].
                    column_density = density * length[tile] * 1e16
                    for m, state in states[element]:
                        cells = evaluate_bremslib(table, state, nodes)
                        if plasma:
                            cells *= dielectric_scoring_factor(
                                state.incident_energy_keV, nodes, plasma, array_module=np
                            )
                        yield_ += column_density[:, None] * cells * survival[:, m]
                np.add.at(outputs["escape_photons"][:, col], ids[source], yield_ @ quadrature[sl])
                np.add.at(
                    outputs["escape_energy_eV"][:, col],
                    ids[source],
                    yield_ @ (nodes * quadrature[sl]),
                )
