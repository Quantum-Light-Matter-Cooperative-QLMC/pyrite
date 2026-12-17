"""Photon queue experiment for a single layer of solid or drilled plates (#2111).

Run python -m checks.assembly_traversal on a pinned CPU deployment.
Add --device on a GPU allocation to compare solid plates with the existing
analytic CPU and device box queues. Use --irregular to run only the
nonuniform box array with the same incident batch. Use --planar for a
Boolean plate and STL ring with array flights and CPU collision sampling.
Add --resident to --device --planar for resident waves alongside batched CPU
and device flights. The CPU grid and BVH retain
the exact binary64 narrow phase. No production index.
"""

import argparse
import json
import resource
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import floor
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
from pyrite.materials import CATALOG, MediumSpec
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
    return track_photon_histories(
        *batch,
        geom,
        seed=seed,
        photon_cutoff_eV=1000.0,
        electron_cutoff_eV=1000.0,
        aperture=_aperture(geom.side),
        backend="cpu",
        source_time_ang=batch[4].astype(float),
    )


def _aperture(side):
    return PhotonAperture(
        (side * 5e6, side * 5e6, 1e7), (1, 0, 0), (0, 1, 0), side * 5e6, side * 5e6
    )


def _compare_histories(reference, result):
    for name in ("ledger", "exits", "interactions", "charged"):
        expected, actual = getattr(reference, name), getattr(result, name)
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])


def _analytic(model, batch, side, seed, repeats, mode):
    """Time the same solid plates as ordinary boxes, without a target slab."""
    from checks.photon_cuda.benchmark import _profile_history

    start = perf_counter()
    boxes = tuple(v.oriented_box() for v in model._volumes)
    build = perf_counter() - start
    backend = "cpu" if mode == "analytic" else "cuda"
    run = partial(
        track_photon_histories,
        *batch,
        (),
        boxes=boxes,
        backend=backend,
        seed=seed,
        photon_cutoff_eV=1000.0,
        electron_cutoff_eV=1000.0,
    )
    times = []
    start = perf_counter()
    reference = run()
    first = perf_counter() - start
    for _ in range(1 + repeats):
        start = perf_counter()
        result = run()
        times.append(perf_counter() - start)
        _compare_histories(reference, result)
    report = dict(
        mode=mode,
        shape="solid",
        seed=seed,
        n=len(batch[0]),
        bodies=len(boxes),
        build_s=build,
        first_queue_s=first,
        queue_s=times[1:],
        peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        profile=_profile_history(
            run, "cuda_first_flights" if backend == "cuda" else "scene_first_interactions"
        ),
    )
    if backend == "cuda":
        from checks.characteristic_device_memory_1455 import AllocationPeak
        from pyrite._backend import select_cupy_backend

        cp = select_cupy_backend().xp
        cp.get_default_memory_pool().free_all_blocks()
        memory = AllocationPeak(cp)
        with memory.track(), memory.span("queue"):
            run()
        report["pool"] = memory.spans["queue"]
    aperture = run(aperture=_aperture(side), source_time_ang=batch[4].astype(float))
    return report, reference, aperture


def _measure(side, n, repeats, drilled, mode, irregular=False):
    seed = 2111
    rng = np.random.default_rng(seed)
    points = np.array([(i + 0.5, j + 0.5, 0.0) for i in range(side) for j in range(side)])
    solid = Box((0.9, 0.9, 0.4))
    if drilled:
        solid = CSG("difference", solid, Cylinder(0.15, 1.0))
    shapes = [solid] * len(points)
    if irregular:
        if drilled:
            raise ValueError("irregular benchmark requires solid boxes")
        # Keep the incident RNG stream unchanged. Each box stays inside
        # its own unit cell and the common z slab used by both indices.
        layout = np.random.default_rng(19)
        points += layout.uniform(-0.1, 0.1, points.shape)
        shapes = [Box(tuple(size)) for size in layout.uniform(0.2, 0.78, points.shape)]
    pieces = tuple(
        Placement(
            f"cell{i}",
            shapes[i],
            PlanarPose(tuple(p)),
            SubstanceRef("medium", "aluminum"),
            "transport",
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
    if mode in ("analytic", "device"):
        assert not drilled
        report, result, aperture = _analytic(model, batch, side, seed, repeats, mode)
        report["prep_s"] = prep
        return report, result, aperture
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
            *batch,
            geom,
            seed=seed,
            photon_cutoff_eV=1000.0,
            electron_cutoff_eV=1000.0,
            backend="cpu",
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
        first_queue_s=times[0][0],
        total_and_intervals_s=times[2:],
        interval_scope="candidate selection and chords, excluding caller packing",
        traversal_fraction=[elapsed / total for total, elapsed in times[2:]],
        peak_process_kib=peak,
        replay_chunks=[13, 37],
        detected_per_primary_per_eV=tally,
    )
    return report, reference, aperture


def benchmark(side, n, repeats, *, drilled=True, device=False, irregular=False):
    """Isolate each arm's Linux peak RSS, including imports, prep and warmups."""
    baseline = None
    modes = ["flat", "grid", "bvh"]
    if device and not drilled:
        modes.extend(("analytic", "device"))
    for mode in modes:
        with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as worker:
            report, result, aperture = worker.submit(
                _measure, side, n, repeats, drilled, mode, irregular
            ).result()
        if baseline is None:
            baseline = result, aperture
        for expected, actual in zip(baseline, (result, aperture), strict=True):
            if mode in ("analytic", "device"):
                from checks.photon_cuda.benchmark import _compare_histories as compare_boxes

                compare_boxes(expected, actual)
            else:
                _compare_histories(expected, actual)
        if mode in ("analytic", "device"):
            edges = np.array([1000.0, 5000.0, 15000.0, 25000.0, 31000.0])
            tally = detected_spectrum(aperture, edges, n)
            np.testing.assert_allclose(
                tally, detected_spectrum(baseline[1], edges, n), rtol=1e-12, atol=0
            )
            report["detected_per_primary_per_eV"] = tally.tolist()
        if irregular:
            report.update(shape="irregular", layout_seed=19)
        print(json.dumps(report), flush=True)


_CATALOG_PLATES = {
    "Cu": ("medium", "copper"),
    "Ge": ("medium", "germanium"),
    "GaAs": ("crystal", "gaas"),
    "GeSe": ("crystal", "gese"),
    "Au": ("medium", "gold"),
    "Pb": ("medium", "lead"),
}


_STACKS = {
    "light-stack": ("Si", "GaAs", "Cu"),
    "heavy-stack": ("GaAs", "Au", "Pb"),
}


_STACK_SIZES = (256, 512, 768, 1024, 2048, 4096)


def _warm_threshold(rows):
    """First of at least two consecutive clear wins through the largest stack queue."""
    if tuple(row["n"] for row in rows) != _STACK_SIZES:
        raise ValueError("expected a complete staggered stack sweep")
    if len({(row["element"], row["energy_eV"]) for row in rows}) != 1:
        raise ValueError("cannot pool different stacks")
    threshold = None
    for row in rows:
        times = row["queue_s"]
        cpu, gpu = times["batched_cpu"], times["resident"]
        if any(len(arm) != 5 or not all(0 < t < float("inf") for t in arm) for arm in (cpu, gpu)):
            raise ValueError("expected five positive finite trials per arm")
        if max(gpu) >= min(cpu):
            threshold = None
        elif threshold is None:
            threshold = row["n"]
    return None if threshold == _STACK_SIZES[-1] else threshold


def _paired_sweep(cpu, gpu):
    """Return warm crossover and projected 4096-queue break-even for one isolated pair."""
    rows = []
    recurring = bool(cpu and cpu[0].get("recurring"))
    for left, right in zip(cpu, gpu, strict=True):
        if (
            any(
                left[key] != right[key]
                for key in ("element", "energy_eV", "n", "seed", "layer_counts", "tally")
            )
            or left["seed"] != cpu[0]["seed"]
            or any(
                row.get("irregular", False) != cpu[0].get("irregular", False)
                for row in (left, right)
            )
        ):
            raise ValueError("expected identical workloads and outcomes")
        if set(left["queue_s"]) != {"batched_cpu"} or set(right["queue_s"]) != {"resident"}:
            raise ValueError("expected isolated CPU and resident arms")
        for row in (left, right):
            cold = row["cold_s"]
            if row.get("recurring", False) != recurring:
                raise ValueError("cannot mix timing modes")
            if not recurring and row["n"] == _STACK_SIZES[-1]:
                if cold is None or not 0 < cold < float("inf"):
                    raise ValueError("expected a positive finite cold measurement")
            elif cold is not None:
                raise ValueError("unexpected cold measurement")
        rows.append(dict(left, queue_s=left["queue_s"] | right["queue_s"]))
    return _warm_threshold(rows[::-1]), None if recurring else _break_even(cpu[0], gpu[0])


def _break_even(cpu, gpu):
    """First strict win including one cold call, then worst GPU vs best CPU."""
    saving = min(cpu["queue_s"]["batched_cpu"]) - max(gpu["queue_s"]["resident"])
    if saving <= 0:
        return None
    return max(1, 2 + floor((gpu["cold_s"] - cpu["cold_s"]) / saving))


def planar_queue(
    xp,
    host,
    n,
    repeats,
    *,
    resident=False,
    element="Al",
    seed=2111,
    isolated=False,
    cold_start=None,
    recurring=False,
    irregular=False,
):
    """Compare reference, array flight and optional device-resident photon queues.

    Validation: assembly-photon-flights, photon-history-queue
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from checks.photon_cuda.benchmark import _compare_histories as compare
    from checks.photon_cuda.benchmark import _profile_history, _time_histories
    from pyrite.montecarlo.transport import photon_navigation as nav
    from pyrite.montecarlo.transport._assembly_intervals import assembly_intervals
    from tests.campaign.test_mesh_navigation import _ring, _snapshot

    class ArrayFlights(PhotonGeometry):
        backend = xp
        download = staticmethod(host)

        def first_interactions(self, origins, directions, energies_eV, uniforms):
            p, d, energy, u = nav._validate_flights(origins, directions, energies_eV, uniforms)
            backend = self.backend
            lo, hi, owners = assembly_intervals(self, p, d, xp=backend)
            hits = nav._interval_first_interactions(
                lo, hi, compositions, energy, u, xp=backend, visit_regions=owners
            )
            return {name: self.download(values) for name, values in hits.items()}

    start = perf_counter()
    substances = {"Al": ("medium", "aluminum"), "Si": ("crystal", "silicon")}
    plate_element, ring_element = ("Al", "Si") if element == "Al-Si" else (element, element)
    catalog = CATALOG
    if element in _STACKS or element in _CATALOG_PLATES:
        substances.update(_CATALOG_PLATES)
        ring_element = "Al"
    if element == "alloy":
        from dataclasses import replace

        # Synthetic number densities [atoms/Å³] for qualification only.
        alloy = MediumSpec("alloy", (("Si", 0.02), ("Al", 0.03)))
        catalog = replace(CATALOG, media={**CATALOG.media, alloy.key: alloy})
        substances[alloy.key] = ("medium", alloy.key)
        ring_element = "Al"
    # The irregular variant uses different slot widths, plate thicknesses
    # and spacings, with a wider beam that also misses the stack.
    if irregular and element not in _STACKS:
        raise ValueError("irregular planar queues require a stack")
    if irregular:
        offsets = ((0.4, 4, 0.1), (-0.8, 8, -0.2), (1.1, 15, 0.4))
        widths = (1.2, 1.8, 2.5)
        thicknesses = (0.125, 0.75, 2.5)
    else:
        offsets = ((0, 6, 0), (0.6, 11, 0), (-0.6, 16, 0))
        widths = (2, 2, 2)
        thicknesses = (4, 4, 4)
    plates = tuple(
        Placement(
            f"slots{i}" if element in _STACKS else "slots",
            CSG("difference", Box((4, thicknesses[i], 2)), Box((widths[i], thicknesses[i] / 2, 4))),
            PlanarPose(offsets[i]),
            SubstanceRef(*substances[key]),
            "transport",
        )
        for i, key in enumerate(_STACKS.get(element, (plate_element,)))
    )
    with TemporaryDirectory() as folder:
        snapshot = _snapshot(Path(folder), _ring(6), substance=substances[ring_element])

    def prepare():
        model = prepare_photon_geometry(Assembly(plates), stl=snapshot, catalog=catalog)
        compositions = model._validate()
        candidate = ArrayFlights(model._volumes, model.digest)
        prep = perf_counter() - start
        rng = np.random.default_rng(seed)
        p = np.column_stack((rng.uniform(-1.5, 1.5, n), np.full(n, -4), rng.uniform(-0.8, 0.8, n)))
        d = np.column_stack((rng.uniform(-0.05, 0.05, n), np.ones(n), rng.uniform(-0.05, 0.05, n)))
        d /= np.linalg.norm(d, axis=1)[:, None]
        if irregular:
            p[:, (0, 2)] *= 3
        # Open the Au and Pb K shells while retaining the earlier 30 keV workloads.
        energy_eV = 100000.0 if element in ("Au", "Pb", "heavy-stack") else 30000.0
        track = partial(
            track_photon_histories,
            p * 1e7,
            d,
            np.full(n, energy_eV),
            np.ones(n),
            np.arange(n),
            np.zeros(n, dtype=int),
            seed=seed,
            photon_cutoff_eV=1000.0,
            electron_cutoff_eV=1000.0,
            aperture=PhotonAperture(
                (0, 2e8 if element in _STACKS else 1e8, 0), (1, 0, 0), (0, 0, -1), 3e7, 3e7
            ),
            source_time_ang=np.arange(n, dtype=float),
        )
        arms = {
            "reference": partial(track, model, backend="cpu"),
            "array": partial(track, candidate, backend="cpu"),
        }
        if resident:

            class CpuFlights(ArrayFlights):
                backend = np
                download = staticmethod(np.asarray)

            arms["batched_cpu"] = partial(
                track, CpuFlights(model._volumes, model.digest), backend="cpu"
            )
            arms["resident"] = partial(track, model, backend="cuda")
        return arms, energy_eV, compositions, prep

    arms, energy_eV, compositions, prep = prepare()
    edges = [1000.0, 5000.0, 15000.0, 25000.0, 31000.0]
    if energy_eV > edges[-1]:
        edges.extend([80000.0, energy_eV + 1000.0])
    edges = np.asarray(edges)
    if isolated:
        # Never initialize the reference or another arm before the cold call.
        name = "batched_cpu" if xp is np else "resident"

        def run():
            # Rebuild from the frozen STL and authored placements, without file import.
            batch = prepare()[0] if recurring else arms
            return batch[name]()

        actual = run()
        cold = perf_counter() - cold_start if cold_start is not None else None
        run()
        timings = _time_histories({name: run}, repeats)
        # Untimed scalar navigation oracle, including ordered ledger and aperture.
        expected = arms["reference"]()
        compare(expected, actual, stack_energy_eV=energy_eV)
        assert actual.ledger["complete"].all()
        tally = detected_spectrum(expected, edges, n)
        np.testing.assert_allclose(detected_spectrum(actual, edges, n), tally, rtol=1e-12, atol=0)
        return dict(
            seed=seed,
            n=n,
            element=element,
            energy_eV=energy_eV,
            cold_s=cold,
            recurring=recurring,
            irregular=irregular,
            queue_s=timings,
            tally=tally.tolist(),
            layer_counts=np.bincount(
                actual.interactions["layer"], minlength=len(compositions)
            ).tolist(),
            peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    # First invocation per workload. Both arms share a process and table caches.
    first = {}
    for _ in range(2):
        start = perf_counter()
        expected = arms["reference"]()
        first.setdefault("reference", perf_counter() - start)
        tally = detected_spectrum(expected, edges, n)
        for name, run in list(arms.items())[1:]:
            start = perf_counter()
            actual = run()
            first.setdefault(name, perf_counter() - start)
            compare(expected, actual)
            for layer, composition in enumerate(compositions):
                mask = actual.interactions["layer"] == layer
                assert set(actual.interactions["element"][mask]) == set(range(len(composition)))
            assert actual.ledger["complete"].all()
            np.testing.assert_allclose(
                detected_spectrum(actual, edges, n), tally, rtol=1e-12, atol=0
            )
    report = dict(
        seed=seed,
        n=n,
        prep_s=prep,
        navigation=xp.__name__,
        element=element,
        energy_eV=energy_eV,
        layer_counts=np.bincount(
            expected.interactions["layer"], minlength=len(compositions)
        ).tolist(),
        interactions=len(expected.interactions["layer"]),
        tally=tally.tolist(),
        first_queue_s=first,
        queue_s=_time_histories(arms, repeats),
        profile={
            name: _profile_history(run, "_flight" if name == "resident" else "first_interactions")
            for name, run in arms.items()
        },
        peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if xp is not np:
        from checks.characteristic_device_memory_1455 import AllocationPeak

        xp.get_default_memory_pool().free_all_blocks()
        memory = AllocationPeak(xp)
        with memory.track(), memory.span("queue"):
            arms["array"]()
        if resident:
            xp.get_default_memory_pool().free_all_blocks()
            with memory.track(), memory.span("resident"):
                arms["resident"]()
            report["resident_pool"] = memory.spans["resident"]
        report["pool"] = memory.spans["queue"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", action="store_true")
    parser.add_argument("--irregular", action="store_true")
    parser.add_argument("--planar", action="store_true")
    parser.add_argument("--resident", action="store_true")
    parser.add_argument(
        "--recurring", action="store_true", help="rebuild geometry and sources per timed batch"
    )
    parser.add_argument("--isolated-seed", type=int, help="single-arm stack sweep, largest first")
    materials = parser.add_mutually_exclusive_group()
    materials.add_argument("--alloy", action="store_true", help="synthetic Si/Al plate and Al ring")
    materials.add_argument("--mixed", action="store_true", help="Al slotted plate and Si ring")
    materials.add_argument(
        "--plate", choices=tuple(_CATALOG_PLATES), help="catalog plate and Al ring"
    )
    materials.add_argument("--stack", choices=tuple(_STACKS))
    args = parser.parse_args()
    if args.stack and not args.planar:
        parser.error("--stack requires --planar")
    if args.plate and not args.planar:
        parser.error("--plate requires --planar")
    if args.alloy and not args.planar:
        parser.error("--alloy requires --planar")
    if args.mixed and not args.planar:
        parser.error("--mixed requires --planar")
    if args.resident and not (args.device and args.planar):
        parser.error("--resident requires --planar --device")
    if args.recurring and args.isolated_seed is None:
        parser.error("--recurring requires --isolated-seed")
    if args.isolated_seed is not None:
        if not args.stack or args.resident:
            parser.error("--isolated-seed requires --stack and omits --resident")
        start = perf_counter()
        from pyrite._backend import select_cupy_backend

        xp = select_cupy_backend().xp if args.device else np
        for n in reversed(_STACK_SIZES):
            row = planar_queue(
                xp,
                xp.asnumpy if args.device else np.asarray,
                n,
                5,
                resident=True,
                element=args.stack,
                seed=args.isolated_seed,
                isolated=True,
                recurring=args.recurring,
                irregular=args.irregular,
                cold_start=start if not args.recurring and n == _STACK_SIZES[-1] else None,
            )
            print(json.dumps(row), flush=True)
        raise SystemExit
    if args.planar:
        from pyrite._backend import select_cupy_backend

        xp = select_cupy_backend().xp if args.device else np
        sizes = (256, 1024, 4096, 16384) if args.resident else (256, 1024)
        if args.stack and args.resident:
            sizes = _STACK_SIZES
        rows = []
        for n in sizes:
            row = planar_queue(
                xp,
                xp.asnumpy if args.device else np.asarray,
                n,
                5,
                resident=args.resident,
                element="alloy"
                if args.alloy
                else "Al-Si"
                if args.mixed
                else args.stack or args.plate or "Al",
            )
            if args.stack and args.resident:
                rows.append(row)
                if n == sizes[-1]:
                    row["warm_threshold_photons"] = _warm_threshold(rows)
            print(json.dumps(row), flush=True)
        raise SystemExit
    for side in (2, 8):
        for drilled in (False,) if args.irregular else (False, True):
            benchmark(side, 256, 5, drilled=drilled, device=args.device, irregular=args.irregular)
