"""Reduce #1040 raw transport shards to sparse incident-primary occupation."""

import argparse
import json
from pathlib import Path

import numpy as np

from pyrite._util.hashing import file_sha256

N_COLUMNS = 15
DEPTH_UM = np.linspace(0.0, 100.0, 21)
ENERGY_FRACTION = np.array([0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.7, 0.85, 0.95, 0.99, 1])
CONE_SEPARATION_DEG = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10, 14, 16, 20, 45, 90, 180])
BEAM_POLAR_DEG = np.array([0, 1, 2, 5, 10, 14, 16, 20, 30, 45, 90, 180])


def angles(v, axis):
    # atan2 resolves a direction close to the cone axis without rounding acos to zero.
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(v, axis), axis=1), v @ axis))


def bins(values, edges):
    # The final endpoint belongs to the last bin.
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def sparse_sum(ids, coordinates, sizes, weights):
    cell = np.ravel_multi_index(coordinates, sizes)
    n_cells = int(np.prod(sizes))
    keys, inverse = np.unique(ids * n_cells + cell, return_inverse=True)
    return keys // n_cells, keys % n_cells, np.bincount(inverse, weights=weights)


def reduce(rows, histories, incident_keV):
    if rows.shape[1:] != (N_COLUMNS,) or not np.all(np.isfinite(rows)):
        raise ValueError("invalid row shape or nonfinite transport record")
    primary = rows[:, 0].astype(np.int64)
    length = rows[:, 1]
    depth = rows[:, 4]
    direction = rows[:, 5:8]
    energy = rows[:, 8:11]
    terminal_code = rows[:, 14].astype(np.int64)
    if (
        np.any(primary != rows[:, 0])
        or np.any((primary < 0) | (primary >= histories))
        or np.any(length < 0)
        or np.any((depth < -1e-6) | (depth > 100 + 1e-6))
        or np.any((energy < 0) | (energy > incident_keV * (1 + 1e-10)))
        or np.any(energy[:, 1] + 1e-8 < energy[:, 2])
        or not np.allclose(np.linalg.norm(direction, axis=1), 1.0, rtol=0, atol=1e-7)
        or np.any(terminal_code != rows[:, 14])
        or not np.all(np.isin(terminal_code, [0, 4, 5, 6, 7]))
    ):
        raise ValueError("out-of-contract transport record")
    # Captures keep each primary contiguous within its worker file.
    continues = primary[:-1] == primary[1:]
    if np.any(continues & (terminal_code[:-1] != 0)) or not np.allclose(
        rows[:-1, 11:14][continues], direction[1:][continues], rtol=0, atol=1e-7
    ):
        raise ValueError("terminal or directional discontinuity within a primary")
    last = np.flatnonzero(terminal_code)
    last = last[np.argsort(primary[last])]
    if not np.array_equal(primary[last], np.arange(histories)):
        raise ValueError("expected exactly one terminal row per incident primary")
    if not np.allclose(np.linalg.norm(rows[last, 11:14], axis=1), 1.0, rtol=0, atol=1e-7):
        raise ValueError("non-unit terminal direction")
    tilted = np.radians(15.0)
    detector = np.array([np.sin(tilted), 0.0, np.cos(tilted)])
    beam = np.array([0.0, 0.0, 1.0])
    edges = (DEPTH_UM, ENERGY_FRACTION, BEAM_POLAR_DEG, CONE_SEPARATION_DEG)
    sizes = tuple(len(edge) - 1 for edge in edges)
    depth_bin = bins(depth, DEPTH_UM)
    coordinates = (
        depth_bin,
        bins(0.5 * (energy[:, 0] + energy[:, 1]) / incident_keV, ENERGY_FRACTION),
        bins(angles(direction, beam), BEAM_POLAR_DEG),
        bins(angles(direction, detector), CONE_SEPARATION_DEG),
    )
    positive = length > 0
    pid, cell, occupation = sparse_sum(
        primary[positive], tuple(coord[positive] for coord in coordinates), sizes, length[positive]
    )
    depth_key = primary * sizes[0] + depth_bin
    raw_loss = energy[:, 0] - energy[:, 2]
    loss_by_depth = np.bincount(
        depth_key, weights=raw_loss, minlength=histories * sizes[0]
    ).reshape(histories, sizes[0])
    radiative = energy[:, 1] > energy[:, 2]
    return dict(
        depth_edges_um=DEPTH_UM,
        energy_edges_fraction=ENERGY_FRACTION,
        beam_polar_edges_deg=BEAM_POLAR_DEG,
        cone_separation_edges_deg=CONE_SEPARATION_DEG,
        occupation_shape=sizes,
        occupation_primary=pid,
        occupation_cell=cell,
        occupation_um=occupation,
        incident_primaries=histories,
        terminal_code=terminal_code[last],
        terminal_keV=energy[last, 2],
        terminal_polar_deg=angles(rows[last, 11:14], beam),
        primary_path_um=np.bincount(primary, weights=length, minlength=histories),
        primary_loss_by_depth_keV=loss_by_depth,
        hard_debit_keV=energy[radiative, 1] - energy[radiative, 2],
        hard_turn_deg=np.degrees(
            np.arctan2(
                np.linalg.norm(np.cross(direction[radiative], rows[radiative, 11:14]), axis=1),
                np.sum(direction[radiative] * rows[radiative, 11:14], axis=1),
            )
        ),
    )


def read_rows(paths, max_bytes):
    bytes_by_file = [path.stat().st_size for path in paths]
    if any(size % (8 * N_COLUMNS) for size in bytes_by_file) or sum(bytes_by_file) > max_bytes:
        raise ValueError("partial row or oversized shard; reduce independent smaller shards")
    rows = np.empty((sum(bytes_by_file) // (8 * N_COLUMNS), N_COLUMNS), dtype="<f8")
    offset = 0
    for path, size in zip(paths, bytes_by_file, strict=True):
        count = size // 8
        part = np.fromfile(path, dtype="<f8", count=count)
        count_rows = count // N_COLUMNS
        rows[offset : offset + count_rows] = part.reshape(-1, N_COLUMNS)
        offset += count_rows
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("energy", type=int, choices=(3, 30, 100))
    parser.add_argument("histories", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("rows", type=Path, nargs="+")
    parser.add_argument("--max-input-bytes", type=int, default=512 * 1024**2)
    args = parser.parse_args()
    if args.histories < 2 or args.max_input_bytes <= 0:
        parser.error("at least two histories and a positive input byte limit required")
    rows = read_rows(args.rows, args.max_input_bytes)
    reduced = reduce(rows, args.histories, args.energy * 1000)
    provenance = json.dumps({path.name: file_sha256(path) for path in args.rows})
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, raw_sha256=provenance, **reduced)


if __name__ == "__main__":
    main()
