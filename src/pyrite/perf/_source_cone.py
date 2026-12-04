"""FP64 electron-relative quadrature for the continuous C source benchmark.

Validation: forward-cone-relative-source
"""

import math

import numpy as np

from .._gpu_phases import phase


def _ring_azimuth(tilt_cos, tilt_sin, theta, cone_cos):
    """Accepted azimuth width in radians for an electron-relative ring.

    Validation: forward-cone-relative-source
    """
    offset = cone_cos - tilt_cos * np.cos(theta)
    span = tilt_sin * np.sin(theta)
    ratio = np.divide(
        offset,
        span,
        out=np.where(offset <= 0.0, -np.inf, np.inf),
        where=span > 0.0,
    )
    return 2.0 * np.arccos(np.clip(ratio, -1.0, 1.0))


def _ring_regions(tilt_cos, half_angle):
    """Return per-row ``(start, stop, partial)`` theta regions of the accepted rings.

    Rings below ``|tilt - half_angle|`` (forward) or above the backward tangency
    lie wholly inside the cone; rings between the two tangencies are cut.

    Validation: forward-cone-relative-source
    """
    tilt_cos = np.clip(np.asarray(tilt_cos, dtype=np.float64)[:, None], -1.0, 1.0)
    tilt = np.arccos(tilt_cos)
    near = np.abs(tilt - half_angle)
    far = math.pi - np.abs(math.pi - tilt - half_angle)
    full_stop = np.where(tilt < half_angle, near, 0.0)
    full_start = np.where(tilt + half_angle > math.pi, far, math.pi)
    return tilt_cos, (
        (0.0 * tilt, full_stop, False),
        (near, far, True),
        (full_start, 0.0 * tilt + math.pi, False),
    )


def _ring_nodes(knots, tilt_cos, half_angle, angular_order):
    """Yield ``(region, theta, measure, alpha)`` over knot panels of the accepted rings.

    For electron polar angle theta and tilt beta, the lab-frame cone condition
    is cos(beta) cos(theta) + sin(beta) sin(theta) cos(phi) >= cos(half_angle).
    ``measure`` is the accepted azimuth measure times sin(theta) dtheta and the
    Gauss weight. Panels split at both cone tangencies and every DDCS angular
    knot. A cosine change of variable regularizes the square-root behavior at
    the edges of partial rings. ``alpha`` is the position within each panel.

    Validation: forward-cone-relative-source
    """
    tilt_cos, regions = _ring_regions(tilt_cos, half_angle)
    tilt_sin = np.sqrt((1.0 - tilt_cos) * (1.0 + tilt_cos))
    edges = np.broadcast_to(knots, (tilt_cos.size, knots.size))
    left, right = edges[:, :-1], edges[:, 1:]
    x, w = np.polynomial.legendre.leggauss(angular_order)
    for region, (start, stop, partial) in enumerate(regions):
        a = np.clip(start, left, right)
        width = np.clip(stop, left, right) - a
        for xi, wi in zip(x, w, strict=True):
            if partial:
                phase = (xi + 1) * (math.pi / 2)
                t = a + width * (0.5 - 0.5 * math.cos(phase))
                jacobian = width * (math.pi / 4 * math.sin(phase))
                azimuth = _ring_azimuth(tilt_cos, tilt_sin, t, math.cos(half_angle))
            else:
                t = a + width * (0.5 * (xi + 1))
                jacobian = 0.5 * width
                azimuth = 2 * math.pi
            alpha = (t - left) / (right - left)
            yield region, t, wi * jacobian * np.sin(t) * azimuth, alpha


def _ring_basis_weights(knots, tilt_cos, half_angle, angular_order):
    """Integrate the piecewise-linear angular basis over the accepted ring arcs.

    Validation: forward-cone-relative-source
    """
    out = np.zeros((np.size(tilt_cos), knots.size))
    for _region, _t, measure, alpha in _ring_nodes(knots, tilt_cos, half_angle, angular_order):
        out[:, :-1] += (1.0 - alpha) * measure
        out[:, 1:] += alpha * measure
    return out


def _source_endpoint_moments(xp, table, state, clip, plasma, photon_tile):
    """Per-row C count and energy moments over each row's clipped endpoint bin.

    Validation: forward-cone-row-endpoint
    """
    from pyrite.montecarlo.spectrum.brem_bremslib import _evaluate, dielectric_scoring_factor

    count = xp.zeros(clip.columns.size, dtype=xp.float64)
    energy = xp.zeros_like(count)
    for start in range(0, clip.nodes_eV.shape[1], photon_tile):
        tile = slice(start, start + photon_tile)
        with phase("brems.cone_relative_c.photon_upload"):
            nodes = xp.asarray(clip.nodes_eV[:, tile])
            q = xp.asarray(clip.weights_eV[:, tile])
        with phase("brems.cone_relative_c.score"):
            cells = _evaluate(table, state, nodes)
            if plasma:
                cells *= dielectric_scoring_factor(
                    state.incident_energy_keV, nodes, plasma, array_module=xp
                )
            count += xp.sum(cells * q, axis=1)
            energy += xp.sum(cells * (nodes * q), axis=1)
    return count, energy


def _accumulate_source_tiles(
    xp, tally, table, state, rules, weights, ids, plasma, photon_tile, clip=None
):
    from pyrite.montecarlo.spectrum._ordered_bincount import _sum_prepared_bins
    from pyrite.montecarlo.spectrum.brem_bremslib import (
        dielectric_scoring_factor,
        evaluate_bremslib,
    )

    from ._endpoint_rule import add_endpoint_moments, shared_bin_mask

    n_primaries = tally.shape[1]
    if xp is not np:
        order = np.argsort(ids, kind="stable")
        bounds = xp.asarray(np.searchsorted(ids[order], np.arange(n_primaries + 1)), dtype=xp.int64)
        order = xp.asarray(order, dtype=xp.int64)
    for col, energies, quadrature in rules:
        count = xp.zeros(ids.size, dtype=xp.float64)
        energy = xp.zeros_like(count)
        for start in range(0, energies.size, photon_tile):
            tile = slice(start, start + photon_tile)
            with phase("brems.cone_relative_c.photon_upload"):
                nodes, q = xp.asarray(energies[tile]), xp.asarray(quadrature[tile])
            with phase("brems.cone_relative_c.score"):
                cells = evaluate_bremslib(table, state, nodes)
                if plasma:
                    cells *= dielectric_scoring_factor(
                        state.incident_energy_keV, nodes, plasma, array_module=xp
                    )
                count += cells @ q
                energy += cells @ (nodes * q)
        mask = shared_bin_mask(xp, clip, col)
        row_weights = weights if mask is None else weights * mask
        with phase("brems.cone_relative_c.primary_reduce"):
            for moment, values in enumerate((row_weights * count, row_weights * energy)):
                if xp is np:
                    tally[moment, :, col] += np.bincount(ids, weights=values, minlength=n_primaries)
                else:
                    tally[moment, :, col] += _sum_prepared_bins(xp, values, order, bounds)
    if clip is not None:
        count, energy = _source_endpoint_moments(xp, table, state, clip, plasma, photon_tile)
        moments = (weights * count, weights * energy)
        add_endpoint_moments(xp, tally, ids, clip, moments, "brems.cone_relative_c")


def score_source_cone(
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
):
    """Score C through angular contraction of the DDCS with no escape weighting.

    Validation: forward-cone-relative-source
    """
    from pyrite._backend import BACKEND, _to_cpu, xp
    from pyrite.materials.attenuation import _normalize_composition
    from pyrite.montecarlo.spectrum._brem_block_setup import prepare_brem_rows
    from pyrite.montecarlo.spectrum.brem_bremslib import (
        _integrated_bremslib_segment_state,
        stage_bremslib_elements,
    )
    from pyrite.montecarlo.spectrum.brem_events import (
        _check_transport_partition,
        _scoring_plasma_eV,
    )

    from ._endpoint_rule import row_endpoint_rule

    angular_order, photon_tile, chunk = controls
    _check_transport_partition(segments, cutoff_eV, tables)
    comp = _normalize_composition(None, None, composition)
    plasma = _scoring_plasma_eV(segments, {"composition": comp})
    ids, rows, length, energy = prepare_brem_rows(segments, segments["Ne"], xp=np, real=np.float64)
    directions = np.asarray(segments["v_hat"])
    n, cols = outputs["source_photons"].shape
    row_tile = chunk
    try:
        staged, _ = stage_bremslib_elements(
            comp, tables, energy, strict=bool(plasma), array_module=xp
        )
        tally = xp.zeros((2, n, cols), dtype=xp.float64)
        for element, density in comp:
            table = staged[element]
            # Bound the temporary incident-row gathers of the angular DDCS tables.
            _, n_theta, n_ratio = table.scaled_ddcs_mb_sr.shape
            row_tile = min(chunk, max(1, (1 << 20) // max(n_theta * n_ratio, photon_tile)))
            for start in range(0, rows.size, row_tile):
                tile = slice(start, start + row_tile)
                source = rows[tile]
                with phase("brems.cone_relative_c.row_setup"):
                    tilt_cos = np.sum(directions[source] * axis, axis=1)
                    weights = _ring_basis_weights(
                        table.table.theta_rad, tilt_cos, half_angle, angular_order
                    )
                with phase("brems.cone_relative_c.row_upload"):
                    state = _integrated_bremslib_segment_state(
                        table, xp.asarray(energy[tile]), xp.asarray(weights)
                    )
                    # Number density [1/angstrom^3] times length [angstrom] -> [1/cm^2].
                    column_density = density * xp.asarray(length[tile]) * 1e16
                clip = None if endpoint is None else row_endpoint_rule(endpoint, 1e3 * energy[tile])
                _accumulate_source_tiles(
                    xp,
                    tally,
                    table,
                    state,
                    rules,
                    column_density,
                    ids[source],
                    plasma,
                    photon_tile,
                    clip,
                )
        with phase("brems.cone_relative_c.score_readback"):
            counts, energy_sums = _to_cpu(tally)
    except Exception as error:
        if not BACKEND.is_oom_error(error):
            raise
        raise RuntimeError(
            f"C electron-relative FP64 {BACKEND.name} out of memory with {n} primaries, "
            f"{cols} bins, photon tile {photon_tile}, row tile {row_tile}"
        ) from error
    outputs["source_photons"][:] = counts
    outputs["source_energy_eV"][:] = energy_sums
