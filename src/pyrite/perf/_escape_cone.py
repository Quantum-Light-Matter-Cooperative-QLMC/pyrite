"""Bounded ray and photon tiles for the D uncollided-escape benchmark."""

import numpy as np

from .._gpu_phases import phase

_MAX_TILE_CELLS = 1 << 20
# Three possible forward face pairs cut one rectangular-slab row into at most four pieces.
_MAX_PIECES_PER_RAY = 4


def _ray_packet(segments, rays, weights, rows, ids, energy, length, layers):
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_paths

    tangents = np.asarray(segments["v_hat"])[rows]
    pieces = []
    for ray, omega in zip(rays, weights, strict=True):
        owner, fraction, start, end = segment_escape_paths(segments, rows, ray, layers=layers)
        cosine = np.sum(tangents * ray, axis=1)
        pieces.append(
            (energy[owner], length[owner] * fraction * omega, cosine[owner], start, end, ids[owner])
        )
    result = tuple(np.concatenate(arrays) for arrays in zip(*pieces, strict=True))
    if any(not np.all(np.isfinite(values)) for values in result):
        raise ValueError("nonfinite path or state in D ray tile")
    return result[:-1], result[-1]


def _photon_tiles(comp, rules, photon_tile):
    from pyrite.materials.attenuation import _finite_mu_or_raise, _mu_total_inv_ang

    tiles = []
    for col, (energies, weights) in enumerate(rules):
        mu = _finite_mu_or_raise(_mu_total_inv_ang(comp, energies), energies, "D replay cone")
        if (
            np.any(mu < 0)
            or np.any(np.diff(energies) <= 0)
            or not np.all(np.isfinite(weights) & (weights > 0))
        ):
            raise ValueError("D needs ascending energies and positive finite band weights")
        for start in range(0, energies.size, photon_tile):
            sl = slice(start, start + photon_tile)
            grid = energies[sl]
            tiles.append((col, (grid, mu[sl], weights[sl], grid * weights[sl])))
    return tiles


def _score_portable_rows(comp, staged, rows, grid, mu, plasma, count_q, energy_q):
    from pyrite.montecarlo.spectrum.brem_bremslib import (
        bremslib_segment_state,
        dielectric_scoring_factor,
        evaluate_bremslib,
    )
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission

    energy, length, cosine, start, end = rows
    survival = mean_transmission(start * mu, end * mu)
    if plasma:
        survival *= dielectric_scoring_factor(energy, grid, plasma)
    count = np.zeros_like(length)
    energy_sum = np.zeros_like(length)
    for element, density in comp:
        table = staged[element]
        state = bremslib_segment_state(table, energy, cosine)
        cells = evaluate_bremslib(table, state, grid) * survival
        column_density = density * length * 1e16
        count += column_density * (cells @ count_q)
        energy_sum += column_density * (cells @ energy_q)
    return count, energy_sum


def _accumulate_ray_packet(xp, output, comp, staged, rows, ids, tiles, plasma, stats):
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _score_prevalidated_positive_band
    from pyrite.montecarlo.spectrum._ordered_bincount import _sum_prepared_bins

    n_primaries = output.shape[1]
    if xp is np:
        for col, tile in tiles:
            counts, energy = _score_portable_rows(comp, staged, rows, *tile[:2], plasma, *tile[2:])
            output[0, :, col] += np.bincount(ids, weights=counts, minlength=n_primaries)
            output[1, :, col] += np.bincount(ids, weights=energy, minlength=n_primaries)
        return

    order = np.argsort(ids, kind="stable")
    bounds = np.searchsorted(ids[order], np.arange(n_primaries + 1))
    with phase("brems.cone_d.ray_upload"):
        order_d = xp.asarray(order, dtype=xp.int64)
        bounds_d = xp.asarray(bounds, dtype=xp.int64)
        rows_d = tuple(xp.asarray(part, dtype=xp.float64) for part in rows)
    for col, tile in tiles:
        with phase("brems.cone_d.photon_upload"):
            grid, mu, count_q, energy_q = (xp.asarray(a, dtype=xp.float64) for a in tile)
        for moment, weights in enumerate((count_q, energy_q)):
            values = _score_prevalidated_positive_band(
                xp, comp, staged, rows_d, grid, mu, plasma, weights, stats
            )
            with phase("brems.cone_d.primary_reduce"):
                output[moment, :, col] += _sum_prepared_bins(xp, values, order_d, bounds_d)


def score_escape_cone(
    segments, composition, tables, cutoff_eV, layers, directions, weights, rules, outputs, controls
):
    """Score D with bounded packets of ray pieces and device-resident primary totals."""
    from pyrite._backend import BACKEND, _to_cpu, xp
    from pyrite.materials.attenuation import _normalize_composition
    from pyrite.montecarlo.spectrum._brem_block_setup import prepare_brem_rows
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _new_stats
    from pyrite.montecarlo.spectrum.brem_bremslib import stage_bremslib_elements
    from pyrite.montecarlo.spectrum.brem_events import (
        _check_transport_partition,
        _scoring_plasma_eV,
    )

    angular_tile, photon_tile, chunk = controls
    angular_tile = min(angular_tile, len(directions))
    width = _MAX_PIECES_PER_RAY * angular_tile * photon_tile
    if width > _MAX_TILE_CELLS:
        raise ValueError("D angular and photon tiles exceed the cell budget for a single row")
    row_tile = min(chunk, _MAX_TILE_CELLS // width)
    _check_transport_partition(segments, cutoff_eV, tables)
    comp = _normalize_composition(None, None, composition)
    plasma = _scoring_plasma_eV(segments, {"composition": comp})
    n = int(segments["Ne"])
    ids, rows, length, energy = prepare_brem_rows(segments, n, xp=np, real=np.float64)
    cols = outputs["escape_photons"].shape[1]
    tiles = _photon_tiles(comp, rules, photon_tile)
    stats = _new_stats(row_tile=65536, min_cells=0)
    try:
        staged, _ = stage_bremslib_elements(
            comp, tables, energy, strict=bool(plasma), array_module=xp
        )
        tally = xp.zeros((2, n, cols), dtype=xp.float64)
        for angle in range(0, len(directions), angular_tile):
            rays = slice(angle, angle + angular_tile)
            for start in range(0, rows.size, row_tile):
                tile = slice(start, start + row_tile)
                with phase("brems.cone_d.ray_setup"):
                    pieces, primary_ids = _ray_packet(
                        segments,
                        directions[rays],
                        weights[rays],
                        rows[tile],
                        ids[rows[tile]],
                        energy[tile],
                        length[tile],
                        layers,
                    )
                _accumulate_ray_packet(
                    xp, tally, comp, staged, pieces, primary_ids, tiles, plasma, stats
                )
        with phase("brems.cone_d.score_readback"):
            counts, energy_sums = _to_cpu(tally)
    except Exception as error:
        if not BACKEND.is_oom_error(error):
            raise
        raise RuntimeError(
            f"D FP64 {BACKEND.name} out of memory with {n} primaries, {cols} bins, "
            f"ray tile {angular_tile}, photon tile {photon_tile}, row tile {row_tile}"
        ) from error
    outputs["escape_photons"][:] = counts
    outputs["escape_energy_eV"][:] = energy_sums
