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
from collections.abc import Callable
from functools import cache

import numpy as np

from .._gpu_phases import phase
from ._escape_cone import _photon_tiles
from ._source_cone import _ring_azimuth, _ring_nodes, _ring_regions

_MAX_TILE_CELLS = 1 << 20
# Three possible face pairs cut one rectangular-slab row into at most four pieces.
_MAX_PIECES = 4
_PRIMARY_PACKET_KERNELS: dict[int, Callable[..., object]] = {}

_PRIMARY_PACKET_BODY = """
const long long entry = i / n_spans;
const long long span = i % n_spans;
const long long col = spans[3 * span];
const long long lo = spans[3 * span + 1];
const long long hi = spans[3 * span + 2];
double count = 0.0;
double energy = 0.0;
for (long long k = bounds[entry]; k < bounds[entry + 1]; ++k) {
    const long long row = gather[k];
    if (clipped && endpoint[row] == col) {
        continue;
    }
    double row_count = 0.0;
    double row_energy = 0.0;
    for (long long photon = lo; photon < hi; ++photon) {
        const double value = yield[row * n_photons + photon];
        row_count = fma(value, count_q[photon], row_count);
        row_energy = fma(value, energy_q[photon], row_energy);
    }
    count += row_count;
    energy += row_energy;
}
const long long cell = primary[entry] * n_cols + col;
tally[cell] += count;
tally[n_primaries * n_cols + cell] += energy;
"""


def _reduce_relative_packet(xp, tally, yield_, quadrature, spans, layout, endpoint, clipped):
    """Update both moments on device with one thread per active primary and bin span."""
    key = id(xp)
    if key not in _PRIMARY_PACKET_KERNELS:
        _PRIMARY_PACKET_KERNELS[key] = xp.ElementwiseKernel(
            "raw float64 yield, raw float64 count_q, raw float64 energy_q, "
            "raw int64 spans, raw int64 primary, raw int64 gather, raw int64 bounds, "
            "raw int64 endpoint, bool clipped, int64 n_photons, int64 n_spans, "
            "int64 n_primaries, int64 n_cols",
            "raw float64 tally",
            _PRIMARY_PACKET_BODY,
            "pyrite_relative_escape_primary_packet",
        )
    primary, gather, bounds = layout
    n_spans = spans.shape[0]
    _PRIMARY_PACKET_KERNELS[key](
        yield_,
        *quadrature,
        spans,
        primary,
        gather,
        bounds,
        endpoint,
        clipped,
        yield_.shape[1],
        n_spans,
        *tally.shape[1:],
        tally,
        size=primary.size * n_spans,
    )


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
    """Coarse survival directions for rows with a nonempty ring region.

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
        live = np.flatnonzero(width[:, 0] > 0.0)
        if not live.size:
            continue
        start, width = start[live], width[live]
        if partial:
            theta = start + width * (0.5 - 0.5 * np.cos((x + 1) * (math.pi / 2)))
            arc = _ring_azimuth(tilt_cos2[live], tilt_sin[live], theta, math.cos(half_angle))
            phi = 0.5 * arc[:, :, None] * x[None, None, :]
            weight = np.broadcast_to(0.5 * w, phi.shape)
        else:
            theta = start + width * (0.5 * (x + 1))
            uniform = 2.0 * math.pi * (np.arange(2 * order) + 0.5) / (2 * order)
            phi = np.broadcast_to(uniform, theta.shape + uniform.shape)
            weight = np.full(phi.shape, 1.0 / (2 * order))
        nodes.append((region, live, theta, phi, weight))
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
    for region, live, theta, phi, weight in _survival_nodes(tangent @ axis, half_angle, order):
        direction = _directions(tangent[live], axis, theta, phi).reshape(-1, 3)
        owner_row = np.repeat(live, phi.shape[1] * phi.shape[2])
        pieces = _box_escape_pieces(
            segments,
            (r_mid - half * tangent)[owner_row],
            (r_mid + half * tangent)[owner_row],
            direction,
        )
        geometry.append((region, live, pieces, weight))
    return geometry


def _stage_arc_geometry(xp, geometry):
    """Pad ordered exit pieces to the longest direction in each region."""
    staged = []
    for _, live, (owner, fraction, start, end), weight in geometry:
        # Owners are grouped in ascending order, with at most four pieces each.
        counts = np.bincount(owner, minlength=weight.size)
        slot = np.arange(owner.size) - (np.cumsum(counts) - counts)[owner]
        padded = np.zeros((3, counts.max(), weight.size))
        padded[:, slot, owner] = (fraction, start, end)
        staged.append((xp.asarray(live), xp.asarray(padded), xp.asarray(weight)))
    return staged


@cache
def _cuda_piece_transmission():
    """Fuse optical depths and the FP64 segment-mean transmission per piece."""
    import cupy

    # Match mean_transmission's cutoff and operation order, including its series.
    return cupy.ElementwiseKernel(
        "float64 fraction, float64 start, float64 end, float64 mu",
        "float64 survival",
        """
        const double tau_start = start * mu;
        const double tau_end = end * mu;
        const double lo = isnan(tau_start) || tau_start < tau_end ? tau_start : tau_end;
        const double d = fabs(tau_end - tau_start);
        const double ratio = d > 1.0e-4 ? -expm1(-d) / d : 1.0 - 0.5 * d + d * d / 6.0;
        survival = fraction * (exp(-lo) * ratio);
        """,
        "pyrite_relative_escape_piece_transmission",
        options=("--fmad=false",),
    )


@cache
def _cuda_arc_survival():
    """Contract pieces and azimuth at once, directly into the active region."""
    import cupy

    return cupy.ElementwiseKernel(
        "raw int64 live, raw float64 pieces, raw float64 weights, raw float64 mu, "
        "int64 n_directions, int64 n_phi, int64 n_pieces, int64 n_energy, "
        "int64 order, int64 n_regions, int64 region, bool row_mu",
        "raw float64 out",
        """
        const long long energy = i % n_energy;
        const long long polar = i / n_energy;
        const long long row = live[polar / order];
        const double coeff = mu[(row_mu ? row * n_energy : 0) + energy];
        double average = 0.0;
        for (long long phi = 0; phi < n_phi; ++phi) {
            const long long ray = polar * n_phi + phi;
            double survival = 0.0;
            for (long long piece = 0; piece < n_pieces; ++piece) {
                const long long cell = piece * n_directions + ray;
                const double fraction = pieces[cell];
                if (fraction == 0.0) continue;
                const long long plane = n_pieces * n_directions;
                const double a = pieces[plane + cell] * coeff;
                const double b = pieces[2 * plane + cell] * coeff;
                const double lo = a < b ? a : b;
                const double d = fabs(b - a);
                const double ratio =
                    d > 1.0e-4 ? -expm1(-d) / d : 1.0 - 0.5 * d + d * d / 6.0;
                survival += fraction * (exp(-lo) * ratio);
            }
            average += survival * weights[ray];
        }
        out[((row * n_regions + region) * order + polar % order) * n_energy + energy]
            = average;
        """,
        "pyrite_relative_escape_arc",
        options=("--fmad=false",),
    )


def _packed_arc_survival(xp, geometry, n_rows, order, mu):
    n_energy = mu.shape[-1]
    out = xp.zeros((n_rows, len(geometry) * order, n_energy), dtype=xp.float64)
    kernel = _cuda_arc_survival()
    for region, (live, pieces, weight) in enumerate(geometry):
        kernel(
            live,
            pieces,
            weight,
            mu,
            weight.size,
            weight.shape[-1],
            pieces.shape[1],
            n_energy,
            order,
            len(geometry),
            region,
            mu.ndim == 2,
            out,
            size=live.size * order * n_energy,
        )
    return out


def _arc_survival(xp, geometry, n_rows, order, mu):
    """Arc-mean survival ``(rows, active_regions*order, energies)`` at the coarse nodes.

    ``mu`` [1/angstrom] is shared ``(energies,)`` or per row ``(rows, energies)``.

    Validation: forward-cone-relative-escape
    """
    from pyrite._backend import BACKEND
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission

    n_energy = mu.shape[-1]
    out = xp.zeros((n_rows, len(geometry) * order, n_energy), dtype=xp.float64)
    fused = _cuda_piece_transmission() if xp is not np and BACKEND.name == "cuda" else None
    for region, (live, pieces, weight) in enumerate(geometry):
        fraction, start, end = pieces
        coefficient = mu
        if mu.ndim == 2:
            # Each direction's pieces see the coefficients of its owning row.
            per_row = mu[live].reshape((weight.shape[0],) + (1,) * (weight.ndim - 1) + (n_energy,))
            coefficient = xp.broadcast_to(per_row, weight.shape + (n_energy,))
            coefficient = coefficient.reshape(weight.size, n_energy)
        if fused is None:
            survival = fraction[..., None] * mean_transmission(
                start[..., None] * coefficient, end[..., None] * coefficient, xp=xp
            )
        else:
            survival = fused(fraction[..., None], start[..., None], end[..., None], coefficient)
        # Preserve reproducible per-direction summation without atomic scatter.
        per_direction = survival.sum(axis=0).reshape(weight.shape + (n_energy,))
        averaged = xp.einsum("rmpe,rmp->rme", per_direction, weight)
        out[live, region * order : (region + 1) * order] = averaged
    return out


def _basis_weights(knots, tilt_cos, half_angle, angular_order, order):
    """Knot weights ``(rows, regions*order, knots)`` of each survival basis function.

    Validation: forward-cone-relative-escape
    """
    _, regions = _ring_regions(tilt_cos, half_angle)
    unit = np.polynomial.legendre.leggauss(order)[0]
    out = np.zeros((np.size(tilt_cos), 3 * order, knots.size))
    for region, t, measure, alpha in _ring_nodes(knots, tilt_cos, half_angle, angular_order):
        # Panels outside the accepted arc have zero width. Keep the two knot
        # updates separate so adjacent panels contribute in the original order.
        row, panel = np.nonzero(measure)
        if not row.size:
            continue
        start, stop, partial = regions[region]
        x = _region_coordinate(t[row, panel], start[row, 0], stop[row, 0], partial)
        weighted = measure[row, panel, None] * _lagrange(unit, x)
        fraction = alpha[row, panel, None]
        cols = slice(region * order, (region + 1) * order)
        out[row, cols, panel] += (1.0 - fraction) * weighted
        out[row, cols, panel + 1] += fraction * weighted
    return out


def _relative_photon_packets(xp, comp, rules, photon_tile):
    """Pack adjacent bins into a shared photon tile and upload the rule once."""
    tiles = _photon_tiles(comp, rules, photon_tile)
    if not tiles:
        return np.empty(0), []
    columns = np.concatenate([np.full(tile[0].size, col) for col, tile in tiles])
    energies, *weights = (
        np.concatenate(parts) for parts in zip(*(tile for _, tile in tiles), strict=True)
    )
    with phase("brems.cone_relative_d.photon_upload"):
        fields = tuple(xp.asarray(field) for field in (energies, *weights))
    packets = []
    for start in range(0, columns.size, photon_tile):
        stop = min(start + photon_tile, columns.size)
        bins = columns[start:stop]
        boundaries = np.r_[0, np.flatnonzero(np.diff(bins)) + 1, bins.size]
        spans = tuple(
            (bins[left], slice(left, right))
            for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)
        )
        if xp is not np:
            spans = xp.asarray([(col, sl.start, sl.stop) for col, sl in spans], dtype=xp.int64)
        packets.append((spans, tuple(field[start:stop] for field in fields)))
    return energies[::photon_tile], packets


def _relative_yield(xp, comp, staged, states, survival, nodes, plasma):
    """Column-density-weighted D yield ``(rows, energies)`` at shared or per-row nodes."""
    from pyrite._backend import BACKEND
    from pyrite.montecarlo.spectrum.brem_bremslib import _evaluate, dielectric_scoring_factor

    from ._relative_ddcs import weighted_relative_ddcs

    n_rows, n_basis, n_energy = survival.shape
    cuda = xp is not np and BACKEND.name == "cuda"
    grid = nodes[None, :] if nodes.ndim == 1 else nodes
    if cuda and nodes.ndim == 2:
        grid = xp.repeat(nodes, n_basis, axis=0)
    yield_ = xp.zeros((n_rows, n_energy), dtype=xp.float64)
    for element, _ in comp:
        column_density, state = states[element]
        if cuda:
            weighted = weighted_relative_ddcs(staged[element], state, grid, survival, plasma)
        else:
            cells = _evaluate(staged[element], state, grid, n_basis=n_basis)
            if plasma:
                factor = dielectric_scoring_factor(
                    state.incident_energy_keV[::n_basis], grid, plasma, array_module=xp
                )
                cells *= factor[:, None, :]
            weighted = cells * survival
        yield_ += column_density[:, None] * xp.sum(weighted, axis=1)
    return yield_


def _relative_endpoint(
    xp, tally, comp, staged, states, geometry, ids, clip, controls, arc_survival
):
    """Add each row's clipped endpoint bin with per-row attenuation and survival.

    Validation: forward-cone-row-endpoint
    """
    from pyrite.materials.attenuation import _finite_mu_or_raise, _mu_total_inv_ang

    from ._endpoint_rule import add_endpoint_moments

    plasma, order, photon_tile = controls
    count = xp.zeros(ids.size, dtype=xp.float64)
    energy = xp.zeros_like(count)
    for start in range(0, clip.nodes_eV.shape[1], photon_tile):
        tile = slice(start, start + photon_tile)
        grid, q = clip.nodes_eV[:, tile], clip.weights_eV[:, tile]
        with phase("brems.cone_relative_d.photon_upload"):
            flat = grid.ravel()
            mu = _finite_mu_or_raise(_mu_total_inv_ang(comp, flat), flat, "D endpoint bin")
            mu, nodes, q = (xp.asarray(a) for a in (mu.reshape(grid.shape), grid, q))
        with phase("brems.cone_relative_d.survival"):
            survival = arc_survival(xp, geometry, ids.size, order, mu)
        with phase("brems.cone_relative_d.score"):
            yield_ = _relative_yield(xp, comp, staged, states, survival, nodes, plasma)
            count += xp.sum(yield_ * q, axis=1)
            energy += xp.sum(yield_ * (nodes * q), axis=1)
    add_endpoint_moments(xp, tally, ids, clip, (count, energy), "brems.cone_relative_d")


def _accumulate_relative_tile(
    xp, tally, comp, staged, states, geometry, ids, tiles, plasma, order, clip, arc_survival
):
    from ._endpoint_rule import shared_bin_mask

    n_primaries = tally.shape[1]
    if xp is not np:
        gather = np.argsort(ids, kind="stable")
        primary, starts = np.unique(ids[gather], return_index=True)
        layout = tuple(
            xp.asarray(values, dtype=xp.int64)
            for values in (primary, gather, np.r_[starts, ids.size])
        )
        endpoint = layout[0] if clip is None else xp.asarray(clip.columns, dtype=xp.int64)

    for spans, (nodes, mu, count_q, energy_q) in tiles:
        with phase("brems.cone_relative_d.survival"):
            survival = arc_survival(xp, geometry, ids.size, order, mu)
        with phase("brems.cone_relative_d.score"):
            yield_ = _relative_yield(xp, comp, staged, states, survival, nodes, plasma)
        with phase("brems.cone_relative_d.primary_reduce"):
            if xp is not np:
                _reduce_relative_packet(
                    xp,
                    tally,
                    yield_,
                    (count_q, energy_q),
                    spans,
                    layout,
                    endpoint,
                    clip is not None,
                )
                continue
            for col, sl in spans:
                mask = shared_bin_mask(xp, clip, col)
                for moment, quadrature in enumerate((count_q, energy_q)):
                    values = yield_[:, sl] @ quadrature[sl]
                    if mask is not None:
                        values = values * mask
                    tally[moment, :, col] += np.bincount(ids, weights=values, minlength=n_primaries)


def _tile_angular_rule(segments, staged, source, tilt_cos, axis, half_angle, controls):
    angular_order, survival_order, slab_mu_upper = controls
    if slab_mu_upper is not None:
        from ._escape_slab import SLAB_ORDER, _downstream_depths, _slab_basis, slab_arc_geometry

        depths = _downstream_depths(segments, source, axis, half_angle, slab_mu_upper)
        if depths is not None:
            weights = {
                element: _slab_basis(table.table.theta_rad, tilt_cos, half_angle, angular_order)
                for element, table in staged.items()
            }
            return SLAB_ORDER, weights, slab_arc_geometry(depths, half_angle)
    weights = {
        element: _basis_weights(
            table.table.theta_rad, tilt_cos, half_angle, angular_order, survival_order
        )
        for element, table in staged.items()
    }
    return (
        survival_order,
        weights,
        _arc_geometry(segments, source, axis, half_angle, survival_order),
    )


def _relative_tiles(
    xp,
    tally,
    segments,
    comp,
    staged,
    rows,
    ids,
    length,
    energy,
    geometry,
    controls,
    *,
    arc_survival=_arc_survival,
    slab_mu_upper=None,
):
    from pyrite.montecarlo.spectrum.brem_bremslib import _integrated_bremslib_segment_state

    from ._endpoint_rule import row_endpoint_rule

    axis, half_angle = geometry
    angular_order, survival_order, row_tile, photon_tiles, plasma, endpoint = controls
    first_photons, packets = photon_tiles
    tangent = np.asarray(segments["v_hat"], dtype=np.float64)
    for start in range(0, rows.size, row_tile):
        tile = slice(start, start + row_tile)
        source = rows[tile]
        endpoint_eV = 1e3 * energy[tile]
        # A shared packet whose first node exceeds every row endpoint has
        # zero BremsLib yield. Retain equality, and handle clipped bins below.
        active_packets = np.searchsorted(first_photons, endpoint_eV.max(), side="right")
        clip = None if endpoint is None else row_endpoint_rule(endpoint[0], endpoint_eV)
        if clip is not None and not np.any(clip.columns >= 0):
            clip = None
        if not active_packets and clip is None:
            continue
        with phase("brems.cone_relative_d.row_setup"):
            order, weights, arcs = _tile_angular_rule(
                segments,
                staged,
                source,
                tangent[source] @ axis,
                axis,
                half_angle,
                (angular_order, survival_order, slab_mu_upper),
            )
            if not arcs:
                continue
            active_columns = np.concatenate(
                [region * order + np.arange(order) for region, *_ in arcs]
            )
        with phase("brems.cone_relative_d.row_upload"):
            arc_pieces = _stage_arc_geometry(xp, arcs)
            row_energy = xp.asarray(energy[tile])
            row_length = xp.asarray(length[tile])
            states = {
                element: (
                    density * row_length * 1e16,
                    _integrated_bremslib_segment_state(
                        staged[element], row_energy, xp.asarray(weights[element][:, active_columns])
                    ),
                )
                for element, density in comp
            }
        _accumulate_relative_tile(
            xp,
            tally,
            comp,
            staged,
            states,
            arc_pieces,
            ids[source],
            packets[:active_packets],
            plasma,
            order,
            clip,
            arc_survival,
        )
        if clip is not None:
            _relative_endpoint(
                xp,
                tally,
                comp,
                staged,
                states,
                arc_pieces,
                ids[source],
                clip,
                (plasma, order, endpoint[1]),
                arc_survival,
            )


def score_escape_relative(
    segments,
    composition,
    tables,
    cutoff_eV,
    axis,
    half_angle,
    rules,
    outputs,
    controls,
    *,
    endpoint=None,
    escape_route="legacy",
    energy_bounds_eV=None,
):
    """Score D in bounded FP64 row and photon tiles in the electron frame.

    Validation: forward-cone-relative-escape
    """
    from pyrite._backend import BACKEND, _to_cpu, xp
    from pyrite.materials.attenuation import _normalize_composition
    from pyrite.montecarlo.spectrum._brem_block_setup import prepare_brem_rows
    from pyrite.montecarlo.spectrum.brem_bremslib import stage_bremslib_elements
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
    n, cols = outputs["escape_photons"].shape
    ids, rows, length, energy = prepare_brem_rows(segments, n, xp=np, real=np.float64)
    packed = escape_route != "legacy" and BACKEND.name == "cuda"
    budget_order = survival_order
    slab_mu_upper = None
    if escape_route == "slab":
        from ._escape_slab import SLAB_ORDER, _max_slab_mu

        slab_mu_upper = _max_slab_mu(comp, energy_bounds_eV)
        budget_order = max(survival_order, SLAB_ORDER)
    # Budget both the fallback and the downstream-only route.
    pieces = _MAX_PIECES * 3 * budget_order * 2 * budget_order
    # High survival orders take a smaller photon tile so one row still fits.
    photon_tile = min(photon_tile, max(1, _MAX_TILE_CELLS // pieces))
    max_photons = min(photon_tile, max(1, sum(energies.size for _, energies, _ in rules)))
    # Bound both table gathers and the angular contraction inputs and outputs.
    table_cells = max(
        max(
            table.scaled_ddcs_mb_sr.shape[1] * table.theta_rad.size,
            3 * budget_order * table.theta_rad.size,
            3 * budget_order * table.scaled_ddcs_mb_sr.shape[1],
        )
        for table in tables.values()
    )
    cells_per_row = max(table_cells, pieces * max_photons)
    if cells_per_row > _MAX_TILE_CELLS:
        raise ValueError("D relative survival and photon tiles exceed the cell budget for one row")
    tile_budget = 4 * _MAX_TILE_CELLS if packed else _MAX_TILE_CELLS
    row_tile = min(chunk, tile_budget // cells_per_row)
    try:
        staged, _ = stage_bremslib_elements(
            comp, tables, energy, strict=bool(plasma), array_module=xp
        )
        photon_tiles = _relative_photon_packets(xp, comp, rules, photon_tile)
        tally = xp.zeros((2, n, cols), dtype=xp.float64)
        _relative_tiles(
            xp,
            tally,
            segments,
            comp,
            staged,
            rows,
            ids,
            length,
            energy,
            (axis, half_angle),
            (
                angular_order,
                survival_order,
                row_tile,
                photon_tiles,
                plasma,
                None if endpoint is None else (endpoint, photon_tile),
            ),
            arc_survival=_packed_arc_survival if packed else _arc_survival,
            slab_mu_upper=slab_mu_upper,
        )
        with phase("brems.cone_relative_d.score_readback"):
            counts, energy_sums = _to_cpu(tally)
    except Exception as error:
        if not BACKEND.is_oom_error(error):
            raise
        raise RuntimeError(
            f"D electron-relative FP64 {BACKEND.name} out of memory with {n} primaries, "
            f"{cols} bins, survival order {survival_order}, photon tile {photon_tile}, "
            f"row tile {row_tile}"
        ) from error
    outputs["escape_photons"][:] = counts
    outputs["escape_energy_eV"][:] = energy_sums
