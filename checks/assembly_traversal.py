"""CPU broad-phase experiment for a single layer of solid or drilled plates (#2111).

Run python -m checks.assembly_traversal on a pinned CPU deployment.
No production index. Both candidates retain the exact binary64 narrow phase.
"""

import json
import resource
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from pyrite.detectors import PlanarPose
from pyrite.geometry import (
    CSG,
    Assembly,
    Box,
    Cylinder,
    Placement,
    SubstanceRef,
    prepare_photon_geometry,
)
from pyrite.materials import CATALOG
from pyrite.montecarlo.transport._photon_geometry import PhotonGeometry
from pyrite.montecarlo.transport.photon_histories import (
    PhotonAperture,
    detected_spectrum,
    ledger_residual_eV,
    track_photon_histories,
)


def _tree(points, ids):
    low = points[ids].min(axis=0)
    high = points[ids].max(axis=0)
    if len(ids) == 1:
        return low - 0.5, high + 0.5, ids[0], ()
    axis = np.argmax(high - low)
    groups = np.array_split(ids[np.argsort(points[ids, axis])], 2)
    return low - 0.5, high + 0.5, None, tuple(_tree(points, g) for g in groups)


def _query(node, p, d):
    low, high, index, children = node
    near, far = 0.0, np.inf
    for a, b, x, v in zip(low, high, p, d, strict=True):
        if v == 0:
            if not a <= x <= b:
                return
            continue
        t, u = (a - x) / v, (b - x) / v
        near, far = max(near, min(t, u)), min(far, max(t, u))
        if near > far:
            return
    if not children:
        yield index
    for child in children:
        yield from _query(child, p, d)


def _grid(side, p, d):
    # Each unit cell owns one plate, strictly inside its x/y boundaries.
    # Cover the projection of the entire ray segment in the layer's z slab.
    if d[2] == 0:
        if abs(p[2]) <= 0.5:
            yield from range(side**2)
        return
    start, end = sorted(((-0.5 - p[2]) / d[2], (0.5 - p[2]) / d[2]))
    if end < 0:
        return
    a, b = p[:2] + max(0.0, start) * d[:2], p[:2] + end * d[:2]
    low, high = np.clip(np.floor([np.minimum(a, b), np.maximum(a, b) + 1]), 0, side).astype(int)
    for i in range(low[0], high[0]):
        for j in range(low[1], high[1]):
            yield i * side + j


class _Probe(PhotonGeometry):
    def _batch_visits(self, origins_mm, directions):
        # Stop the traversal clock before yielding. The caller packs the
        # returned chords into optical columns while this generator sleeps.
        batches = self._visits(origins_mm, directions)
        while True:
            start = perf_counter()
            rows = next(batches, None)
            self.times.append(perf_counter() - start)
            if rows is None:
                return
            yield rows

    def _visits(self, origins_mm, directions):
        if self.mode == "flat":
            yield from super()._batch_visits(origins_mm, directions)
            return
        candidates = [[] for _ in self._volumes]
        for k, (p, d) in enumerate(zip(origins_mm, directions, strict=True)):
            ids = _grid(self.side, p, d) if self.mode == "grid" else _query(self.tree, p, d)
            for index in ids:
                candidates[index].append(k)
        for volume, ids in zip(self._volumes, candidates, strict=True):
            rows = [()] * len(origins_mm)
            for k in ids:
                rows[k] = tuple(volume.visits_mm(origins_mm[k], directions[k]))
            yield rows


def _fixed_rays(model, candidate):
    """Check full visit intervals, including voids that have no collision."""
    origins = np.array(
        [
            (0.5, 0.5, -1),
            (0.2, 0.5, -1),
            (0.2, 0.5, 1),
            (-1, 0.5, 0),
            (0.5, -1, 0),
            (0.05, 0.5, 0),
            (0.5, 0.5, 0),
            (-1, 0.2, -1),
            (1, 1, 0),
        ]
    )
    rays = np.array(
        [
            (0, 0, 1),
            (0, 0, 1),
            (0, 0, -1),
            (1, 0, 0),
            (0, 1, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1.5, 0, 1),
            (0, 0, 1),
        ],
        dtype=float,
    )
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    expected = model._batch_visits(origins, rays)
    actual = candidate._batch_visits(origins, rays)
    for a, b in zip(expected, actual, strict=True):
        for row, other in zip(a, b, strict=True):
            np.testing.assert_array_equal(row, other)


def _replay(geom, batch, seed, reference):
    """Compare by primary and particle key so chunk boundaries can move."""
    n = len(batch[0])
    order = np.random.default_rng(seed).permutation(n)
    edges = np.array([1000.0, 5000.0, 15000.0, 25000.0, 31000.0])
    tally = detected_spectrum(reference, edges, n)
    for size in (13, 37):
        parts = []
        for start in range(0, n, size):
            ids = order[start : start + size]
            parts.append(_track(geom, tuple(column[ids] for column in batch), seed))
        for name in ("ledger", "interactions", "exits", "charged"):
            expected = getattr(reference, name)
            tables = [getattr(part, name) for part in parts]
            key = "history_id" if name == "ledger" else "key"
            rows = np.argsort(expected[key])
            if not len(rows):
                assert all(not len(t[key]) for t in tables)
                continue
            tables = [t for t in tables if len(t[key])]
            merged = np.argsort(np.concatenate([t[key] for t in tables]))
            for column, values in expected.items():
                combined = np.concatenate([t[column] for t in tables])
                np.testing.assert_array_equal(combined[merged], values[rows])
        actual = sum(detected_spectrum(part, edges, n) for part in parts)
        np.testing.assert_allclose(actual, tally, rtol=8 * np.finfo(float).eps, atol=0)
    return tally.tolist()


def _track(geom, batch, seed):
    side = geom.side
    aperture = PhotonAperture(
        (side * 5e6, side * 5e6, 1e7), (1, 0, 0), (0, 1, 0), side * 5e6, side * 5e6
    )
    return track_photon_histories(
        *batch,
        geom,
        seed=seed,
        photon_cutoff_eV=1000.0,
        electron_cutoff_eV=1000.0,
        aperture=aperture,
        source_time_ang=batch[4].astype(float),
    )


def _compare_histories(reference, result):
    for name in ("ledger", "exits", "interactions", "charged"):
        expected, actual = getattr(reference, name), getattr(result, name)
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])


def _measure(side, n, repeats, drilled, mode):
    seed = 2111
    rng = np.random.default_rng(seed)
    points = np.array([(i + 0.5, j + 0.5, 0.0) for i in range(side) for j in range(side)])
    solid = Box((0.9, 0.9, 0.4))
    if drilled:
        solid = CSG("difference", solid, Cylinder(0.15, 1.0))
    pieces = tuple(
        Placement(
            f"cell{i}", solid, PlanarPose(tuple(p)), SubstanceRef("medium", "aluminum"), "transport"
        )
        for i, p in enumerate(points)
    )
    start = perf_counter()
    model = prepare_photon_geometry(Assembly(pieces), catalog=CATALOG)
    prep = perf_counter() - start
    assert model.paths == tuple(f"/cell{i}" for i in range(len(points)))
    origins = np.column_stack((rng.uniform(0, side, (n, 2)), np.full(n, -1.0))) * 1e7
    directions = np.column_stack((rng.uniform(-0.2, 0.2, (n, 2)), np.ones(n)))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    batch = origins, directions, np.full(n, 3e4), np.ones(n), np.arange(n), np.zeros(n, dtype=int)
    reference = None
    start = perf_counter()
    geom = _Probe(model._volumes, model.digest)
    geom.mode = mode
    geom.side = side
    geom.tree = _tree(points, np.arange(len(points))) if mode == "bvh" else None
    build = perf_counter() - start
    times = []
    for _ in range(2 + repeats):
        geom.times = []
        start = perf_counter()
        result = track_photon_histories(
            *batch, geom, seed=seed, photon_cutoff_eV=1000.0, electron_cutoff_eV=1000.0
        )
        times.append((perf_counter() - start, sum(geom.times)))
        if reference is None:
            reference = result
        _compare_histories(reference, result)
        assert np.max(np.abs(ledger_residual_eV(result.ledger))) <= 3e4 * 1e-12
    # Keep aperture replay and chunk checks outside the measured workload.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    _fixed_rays(model, geom)
    aperture = _track(geom, batch, seed)
    tally = _replay(geom, batch, seed, aperture)
    report = dict(
        mode=mode,
        shape="drilled" if drilled else "solid",
        seed=seed,
        n=n,
        bodies=side**2,
        prep_s=prep,
        build_s=build,
        total_and_intervals_s=times[2:],
        interval_scope="candidate selection and chords, excluding caller packing",
        traversal_fraction=[elapsed / total for total, elapsed in times[2:]],
        peak_process_kib=peak,
        replay_chunks=[13, 37],
        detected_per_primary_per_eV=tally,
    )
    return report, reference, aperture


def benchmark(side, n, repeats, *, drilled=True):
    """Isolate each arm's Linux peak RSS, including imports, prep and warmups."""
    baseline = None
    for mode in ("flat", "grid", "bvh"):
        with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as worker:
            report, result, aperture = worker.submit(
                _measure, side, n, repeats, drilled, mode
            ).result()
        if baseline is None:
            baseline = result, aperture
        for expected, actual in zip(baseline, (result, aperture), strict=True):
            _compare_histories(expected, actual)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    for side in (2, 8):
        for drilled in (False, True):
            benchmark(side, 256, 5, drilled=drilled)
