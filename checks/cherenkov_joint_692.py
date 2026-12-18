"""Warm CPU replay benchmark. Run with pixi run --locked python -m checks.cherenkov_joint_692.

Use --band on a remote CPU for the four-history paired reference study.
Validation: cherenkov-joint-slab-field (infinite film only).
"""

import argparse
import cProfile
import json
import platform
import resource
import time
import tracemalloc

import numpy as np

from pyrite.montecarlo.spectrum._cherenkov_field import _joint_slab_field
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import (
    _aperture_fields,
    _silica_pass,
    _slab_histories,
)

_DEPTH = 0.025


def _score(batch, medium, nodes, cells, energies):
    axis = np.linspace(-2, 2, nodes)
    radius = np.sqrt(1 + axis[:, None] ** 2 + axis**2)
    nx, ny = axis[:, None] / radius, axis / radius
    values = []
    for energy in energies:
        field = _joint_slab_field(
            batch, medium, nx, ny, energy_eV=energy, thickness_mm=_DEPTH, subdivisions=cells
        )
        density = np.sum(np.abs(field) ** 2, axis=-1) / radius**3
        values.append(np.trapezoid(np.trapezoid(density, axis), axis))
    return np.array(values)


def _benchmark(batch, medium):
    for nodes, cells, count in ((33, 2, 1), (65, 2, 1), (65, 4, 1), (65, 2, 3)):
        energies = np.array([2.0]) if count == 1 else np.linspace(1.5, 3, count)
        args = batch, medium, nodes, cells, energies
        expected = _score(*args)
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            actual = _score(*args)
            samples.append(time.perf_counter() - start)
            np.testing.assert_array_equal(expected, actual)
        tracemalloc.start()
        _score(*args)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(
            json.dumps(
                dict(
                    nodes=nodes,
                    cells_per_row=cells,
                    energies_eV=energies.tolist(),
                    photons_per_eV=expected.tolist(),
                    seconds=samples,
                    peak_traced_bytes=peak,
                    process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            ),
            flush=True,
        )
    profile = cProfile.Profile()
    profile.runcall(_score, batch, medium, 65, 2, [2.0])
    profile.print_stats("tottime")


def _band(batches, medium, rows, histories):
    for count, nodes, cells in ((17, 49, 1), (33, 73, 2), (65, 97, 4)):
        energies = np.linspace(*medium.band_eV, count)
        joint = np.array(
            [np.trapezoid(_score(b, medium, nodes, cells, energies), energies) for b in batches]
        )
        reference = _aperture_fields(
            rows,
            histories,
            medium,
            _DEPTH,
            (-2, 2, -2, 2),
            energies,
            nodes=nodes,
            subdivisions=cells,
        )
        complete = np.trapezoid(reference[:, :, 1], energies, axis=0)
        print(
            json.dumps(
                dict(
                    nodes=nodes,
                    energies=count,
                    cells_per_row=cells,
                    joint=joint.tolist(),
                    reference=complete.tolist(),
                    mean=joint.mean(),
                    sem=joint.std(ddof=1) / np.sqrt(len(joint)),
                    relative_bias=joint.sum() / complete.sum() - 1,
                )
            ),
            flush=True,
        )
        np.testing.assert_allclose(joint, complete, rtol=1e-8, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band", action="store_true")
    args = parser.parse_args()
    medium, segments = _silica_pass(_DEPTH, 4, seed=29)
    rows, histories = _slab_histories(segments, 4, _DEPTH)
    batches = [
        {
            key: value[order]
            for key, value in segments.items()
            if getattr(value, "shape", ())[:1] == rows.electron_id.shape
        }
        for order, _, _ in histories
    ]
    print(
        platform.platform(),
        platform.python_version(),
        np.__version__,
        [len(order) for order, _, _ in histories],
        flush=True,
    )
    if args.band:
        _band(batches, medium, rows, histories)
    else:
        _benchmark(batches[0], medium)


if __name__ == "__main__":
    main()
