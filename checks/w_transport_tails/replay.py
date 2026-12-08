"""Replay both tungsten source laws on saved #1040 electron populations."""

import argparse
import json
from pathlib import Path

import numpy as np

from checks.fixed_w_brem.compare import (
    ATOMS_ANG3,
    HALF_ANGLE_RAD,
    MASS_MEV,
    TUNGSTEN,
    SeltzerBerger,
    integrate_band,
    tsai_cones,
)
from checks.w_transport_tails.reduce import angles, read_rows
from pyrite._util.hashing import file_sha256
from pyrite.materials.attenuation import plasma_energy_eV
from pyrite.materials.photon_cross_sections import EPDL_TABLE_SHA256
from pyrite.montecarlo.geometry import first_prism_exit
from pyrite.montecarlo.spectrum.brem_bremslib import stage_bremslib_table
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

# ATOMS_ANG3 × 1e24 converts the number density to atoms/cm³.
# Multiplying by a length in µm requires one additional factor of 1e-4.
CM2_TO_PER_UM = ATOMS_ANG3 * 1e20
KERNELS = ("bremslib", "sb-2bs", "sb-modified-tsai")
PATHS = ("source", "center_escape", "shortest_escape", "longest_escape")
DETECTORS_DEG = (0.0, 15.0)
ESTIMATOR_TILE = 8192
MAX_PATH_MM = 0.1 / np.cos(np.deg2rad(16.0))


def add_midpoints(grid, *, logarithmic=False):
    mid = np.sqrt(grid[1:] * grid[:-1]) if logarithmic else (grid[1:] + grid[:-1]) / 2
    return np.sort(np.r_[grid, mid])


def axes(incident_mev, fine):
    bands = np.geomspace(0.01, incident_mev, 7)
    energy = np.unique(
        np.r_[np.geomspace(0.01, incident_mev, 25), bands, incident_mev * np.linspace(0.6, 1.0, 9)]
    )
    separation = np.unique(
        np.r_[np.linspace(0, 3, 13), np.linspace(3, 20, 35), np.linspace(20, 180, 41), 179]
    )
    paths = np.linspace(0, MAX_PATH_MM, 17)
    if fine:
        return (
            bands,
            add_midpoints(energy, logarithmic=True),
            add_midpoints(separation),
            add_midpoints(paths),
        )
    return bands, energy, separation, paths


def make_table(incident_mev, sb_path, fine, order):
    bands, energy, separation, paths = axes(incident_mev, fine)
    sb = SeltzerBerger(sb_path)
    table = load_bremsstrahlung_tables(["W"])["W"]
    staged = stage_bremslib_table(table, array_module=np)
    plasma_mev = float(plasma_energy_eV(TUNGSTEN)) * 1e-6
    separation_rad = np.deg2rad(separation)
    result = np.zeros((len(energy), len(separation), len(paths), len(KERNELS), len(bands) - 1))
    for index, e in enumerate(energy):
        if e <= bands[0]:
            continue
        fractions = tsai_cones(1 + e / MASS_MEV, separation_rad, order)
        for band, (lo, hi) in enumerate(zip(bands[:-1], bands[1:], strict=True)):
            if lo < e:
                result[index, :, :, :, band] = integrate_band(
                    staged,
                    sb,
                    e,
                    (lo, min(hi, e)),
                    order,
                    separation_rad,
                    fractions,
                    plasma_mev,
                    escape_paths_mm=paths,
                )
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError("invalid fixed-state replay table")
    return dict(
        cross_section_cm2=result,
        bands_MeV=bands,
        energy_MeV=energy,
        separation_deg=separation,
        path_mm=paths,
        kernels=KERNELS,
        order=order,
        fine=fine,
        sb_sha256=file_sha256(sb_path),
        epdl_sha256=EPDL_TABLE_SHA256,
        bremslib=table.digest,
    )


def bracket(grid, query):
    value = np.clip(query, grid[0], grid[-1])
    lo = np.clip(np.searchsorted(grid, value, side="right") - 1, 0, len(grid) - 2)
    fraction = (value - grid[lo]) / (grid[lo + 1] - grid[lo])
    return ((lo, 1 - fraction), (lo + 1, fraction))


def evaluate(table, energy, separation, paths):
    """Linear in log kinetic energy, separation, and distance, retaining zero bins."""
    grid = table["cross_section_cm2"]
    answer = np.zeros((len(energy), *grid.shape[-2:]))
    e_index = bracket(np.log(table["energy_MeV"]), np.log(np.maximum(energy, 0.01)))
    a_index = bracket(table["separation_deg"], separation)
    p_index = bracket(table["path_mm"], paths)
    for i, f in e_index:
        for j, g in a_index:
            for k, h in p_index:
                answer += grid[i, j, k] * (f * g * h)[:, None, None]
    return answer


def distance_controls(points_um, axis):
    """Central ray and conservative all-ray exit lengths in the finite W box."""
    points_mm = np.asarray(points_um) * 1e-3
    wall_lo = points_mm - [-5, -5, 0]
    wall_hi = [5, 5, 0.1] - points_mm
    distances = np.maximum(np.concatenate((wall_lo, wall_hi), axis=1), 0)
    polar = np.arccos(np.r_[-axis, axis])
    v_max = np.cos(np.maximum(0, polar - HALF_ANGLE_RAD))
    v_min = np.cos(np.minimum(np.pi, polar + HALF_ANGLE_RAD))

    def first_outward(speed):
        return np.min(
            np.divide(
                distances,
                speed,
                out=np.full_like(distances, np.inf),
                where=speed > 0,
            ),
            axis=1,
        )

    center, _ = first_prism_exit(
        points_mm * 1e7,
        np.broadcast_to(axis, points_mm.shape),
        z_min_ang=0.0,
        z_max_ang=1e6,
        width_ang=1e8,
        height_ang=1e8,
    )
    return np.stack(
        (np.zeros_like(center), center * 1e-7, first_outward(v_max), first_outward(v_min))
    )


def score(table, rows, histories):
    result = np.zeros((histories, len(DETECTORS_DEG), len(PATHS), len(KERNELS), 6))
    ids = rows[:, 0].astype(np.int64)
    if not np.array_equal(np.sort(ids[rows[:, 14] != 0]), np.arange(histories)):
        raise ValueError("replay requires exactly one terminal row per incident primary")
    detector_polar = np.deg2rad(DETECTORS_DEG)
    detector_axes = np.column_stack((np.sin(detector_polar), np.zeros(2), np.cos(detector_polar)))
    for start in range(0, len(rows), ESTIMATOR_TILE):
        end = start + ESTIMATOR_TILE
        tile = rows[start:end]
        primary = ids[start:end]
        energy = (tile[:, 8] + tile[:, 9]) * 0.5e-3
        weight = tile[:, 1] * CM2_TO_PER_UM
        for detector, axis in enumerate(detector_axes):
            separation = angles(tile[:, 5:8], axis)
            for kind, paths in enumerate(distance_controls(tile[:, 2:5], axis)):
                values = evaluate(table, energy, separation, paths) * weight[:, None, None]
                result[:, detector, kind] += np.stack(
                    [
                        np.bincount(primary, weights=entry, minlength=histories)
                        for entry in values.reshape(len(values), -1).T
                    ],
                    axis=1,
                ).reshape(histories, len(KERNELS), 6)
    return result


def write_npz(path, **payload):
    with path.open("xb") as stream:
        np.savez_compressed(stream, **payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    table = sub.add_parser("table")
    table.add_argument("energy", type=int, choices=(3, 30, 100))
    table.add_argument("br74", type=Path)
    table.add_argument("output", type=Path)
    table.add_argument("--order", type=int, default=8)
    table.add_argument("--fine", action="store_true")
    run = sub.add_parser("score")
    run.add_argument("table", type=Path)
    run.add_argument("histories", type=int)
    run.add_argument("output", type=Path)
    run.add_argument("rows", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "table":
        write_npz(args.output, **make_table(args.energy, args.br74, args.fine, args.order))
    else:
        rows = read_rows(args.rows, 512 * 1024**2)
        with np.load(args.table, allow_pickle=False) as archive:
            table_payload = dict(archive)
        scores = score(table_payload, rows, args.histories)
        write_npz(
            args.output,
            scores=scores,
            kernels=KERNELS,
            paths=PATHS,
            detector_polar_deg=DETECTORS_DEG,
            bands_MeV=table_payload["bands_MeV"],
            table_sha256=file_sha256(args.table),
            raw_sha256=json.dumps({path.name: file_sha256(path) for path in args.rows}),
        )


if __name__ == "__main__":
    main()
