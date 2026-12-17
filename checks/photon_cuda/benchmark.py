"""Fixed-physics CUDA scaling, profiling and Optuna chunk experiments (#341).

Remote GPU allocation only. Run as a module so the original maintained
workload is reused: ``pixi run -e nvidia python -m
checks.photon_cuda.benchmark scaling|histories|trace|tune``. Timings include host rates
and both transfer directions. No physical parameters or numerical defaults
are optimized. GPU-event elapsed time includes idle gaps between dispatches;
use the Nsight trace to distinguish active GPU kernels from host dispatch.
"""

import argparse
import cProfile
import hashlib
import json
import platform
import pstats
import resource
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from checks.photon_first_flight_cuda import SEED, _workload
from pyrite._backend import select_backend
from pyrite.materials.photon_cross_sections import EPDL_TABLE_SHA256
from pyrite.montecarlo.transport import photon_navigation as nav
from pyrite.montecarlo.transport.photon_cuda import scene_first_interactions_cuda


def workload(n, regions):
    args, kwargs = _workload(n)
    if regions != 3:
        step = 3e7 / (regions - 1)
        layers = [
            (i * step, (i + 0.8) * step, [("C", 0.08), ("Pb", 0.02)]) for i in range(regions - 1)
        ]
        args = (*args[:4], layers, args[5])
        nav.validate_photon_regions(layers, args[5], **kwargs)
    return args, kwargs


def cuda_host(cp, args, kwargs, chunk, implementation="fused", threads=128):
    n = len(args[0])
    out = {"distance_ang": np.empty(n)}
    out.update({key: np.empty(n, dtype=np.int64) for key in ("layer", "channel", "element")})
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        hit = scene_first_interactions_cuda(
            *(a[sl] for a in args[:4]),
            *args[4:],
            implementation=implementation,
            threads=threads,
            **kwargs,
        )
        for key, values in hit.items():
            out[key][sl] = cp.asnumpy(values)
    return out


def parity(expected, actual):
    for key in expected:
        if key == "distance_ang":
            np.testing.assert_allclose(actual[key], expected[key], rtol=2e-13, atol=1e-13)
        else:
            np.testing.assert_array_equal(actual[key], expected[key])


def measure(run, repeats=5):
    run()
    run()
    values = []
    for _ in range(repeats):
        start = perf_counter()
        run()
        values.append(perf_counter() - start)
    return values


def scaling(cp):
    rows = []
    for regions in (3, 17):
        for n in (1024, 16384, 262144):
            args, kwargs = workload(n, regions)
            expected = nav.scene_first_interactions(*args, **kwargs)
            gpu = partial(cuda_host, cp, args, kwargs, n)
            parity(expected, gpu())
            cpu_times = measure(partial(nav.scene_first_interactions, *args, **kwargs))
            gpu_times = measure(gpu)
            array = partial(cuda_host, cp, args, kwargs, n, "array")
            parity(expected, array())
            array_times = measure(array)
            rows.append(
                {
                    "rays": n,
                    "regions": regions,
                    "cpu_seconds": cpu_times,
                    "cuda_seconds": gpu_times,
                    "array_seconds": array_times,
                    "parity": "pass",
                }
            )
    profile = cProfile.Profile()
    args, kwargs = workload(16384, 3)
    profile.runcall(cuda_host, cp, args, kwargs, 16384)
    stats = pstats.Stats(profile)
    top = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)[:25]
    return {
        "scaling": rows,
        "cprofile_cumulative": [
            {
                "function": f"{Path(key[0]).name}:{key[1]}:{key[2]}",
                "calls": value[1],
                "exclusive_seconds": value[2],
                "cumulative_seconds": value[3],
            }
            for key, value in top
        ],
    }


def _history_workload(n, count):
    """Si slab followed by disjoint, aperiodically tilted and offset bodies."""
    from pyrite.montecarlo.transport.photon_histories import PhotonAperture

    rng = np.random.default_rng(SEED)
    positions = np.column_stack((rng.uniform(-1e7, 1e7, (n, 2)), np.full(n, -8e6)))
    directions = np.column_stack((rng.uniform(-0.015, 0.015, (n, 2)), np.ones(n)))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    energy = np.where(np.arange(n) % 2, 27000.0, 33000.0)
    batch = positions, directions, energy, np.linspace(0.5, 1.5, n), np.arange(n), np.zeros(n, int)
    layers = [(0, 1e6, (("Si", 0.05),))]
    boxes = []
    for i in range(count):
        angle = rng.uniform(-0.26, 0.26)
        x, y = rng.uniform(-0.8e7, 0.8e7, 2)
        c, s = np.cos(angle), np.sin(angle)
        boxes.append(
            nav.PhotonBox(
                (x, y, (i + 1) * 1e7),
                ((c, 0, s), (0, 1, 0), (-s, 0, c)),
                tuple(rng.uniform([4e6, 4e6, 1e6], [7e6, 7e6, 2.5e6])),
                ((("Al", 0.060), ("Si", 0.050), ("C", 0.10))[i % 3],),
            )
        )
    aperture = PhotonAperture(((0, 0, (count + 1) * 1e7)), (1, 0, 0), (0, 1, 0), 2e7, 2e7)
    return (*batch, layers), dict(
        boxes=tuple(boxes), aperture=aperture, photon_cutoff_eV=1000, electron_cutoff_eV=1000
    )


def _compare_histories(expected, actual, *, stack_energy_eV=None):
    from pyrite.montecarlo.transport.photon_histories import ledger_residual_eV

    for group in ("exits", "charged", "interactions", "ledger"):
        left, right = getattr(expected, group), getattr(actual, group)
        assert left.keys() == right.keys()
        for key, values in left.items():
            label = f"{group}.{key}"
            if values.dtype.kind in "biu" or (stack_energy_eV is not None and key == "weight"):
                np.testing.assert_array_equal(right[key], values, err_msg=label)
                continue
            rtol, atol = 3e-11, 1e-5
            if stack_energy_eV is not None:
                # Scale direction errors to the unit vector and energy errors
                # to the per-history closure budget, including near-zero terms.
                if key == "direction":
                    rtol, atol = 0, 3e-11
                elif key.endswith("_eV"):
                    rtol, atol = 0, stack_energy_eV * 1e-12
            np.testing.assert_allclose(right[key], values, rtol=rtol, atol=atol, err_msg=label)
    for result in (expected, actual):
        residual = ledger_residual_eV(result.ledger)
        assert np.all(np.abs(residual) <= 1e-12 * result.ledger["incident_eV"])


def _profile_history(run, flight_name):
    profile = cProfile.Profile()
    profile.runcall(run)
    stats = pstats.Stats(profile)
    flight = sum(row[3] for (_, _, name), row in stats.stats.items() if name == flight_name)
    return {"profile_seconds": stats.total_tt, "first_flight_seconds": flight}


def _time_histories(arms, repeats=5):
    times = {name: [] for name in arms}
    for repeat in range(repeats):
        order = tuple(arms) if repeat % 2 == 0 else tuple(reversed(arms))
        for name in order:
            start = perf_counter()
            arms[name]()
            times[name].append(perf_counter() - start)
    return times


def histories(cp):
    """Measure full photon queues on geometries supported by both backends."""
    from checks.characteristic_device_memory_1455 import AllocationPeak
    from pyrite.montecarlo.transport.photon_histories import (
        detected_spectrum,
        track_photon_histories,
    )

    rows = []
    edges = np.array([1000, 12000, 20000, 30000, 40000])
    for count in (4, 48):
        for n in (512, 4096):
            start = perf_counter()
            args, kwargs = _history_workload(n, count)
            prep_seconds = perf_counter() - start
            run = partial(track_photon_histories, *args, seed=SEED, **kwargs)
            arms = {name: partial(run, backend=name) for name in ("cpu", "cuda")}
            # Two warmups per arm. Keep comparisons and profiling out of timed repeats.
            for _ in range(2):
                expected, actual = arms["cpu"](), arms["cuda"]()
            _compare_histories(expected, actual)
            for result in (expected, actual):
                assert np.any(result.interactions["layer"] > 0)
                assert np.any(result.exits["detected"])
                assert result.ledger["complete"].all()
            expected_tally = detected_spectrum(expected, edges, n)
            np.testing.assert_allclose(
                detected_spectrum(actual, edges, n), expected_tally, rtol=1e-12, atol=0
            )

            times = _time_histories(arms)
            profiles = {
                "cpu": _profile_history(arms["cpu"], "scene_first_interactions"),
                "cuda": _profile_history(arms["cuda"], "cuda_first_flights"),
            }
            # Isolate pool high water for this arm; collecting it perturbs wall time.
            cp.get_default_memory_pool().free_all_blocks()
            memory = AllocationPeak(cp)
            with memory.track(), memory.span("device_history"):
                arms["cuda"]()
            rows.append(
                {
                    "histories": n,
                    "offset_boxes": count,
                    "energy_eV": [27000, 33000],
                    "photon_cutoff_eV": kwargs["photon_cutoff_eV"],
                    "electron_cutoff_eV": kwargs["electron_cutoff_eV"],
                    "interactions": len(actual.interactions["layer"]),
                    "box_interactions": int(np.count_nonzero(actual.interactions["layer"] > 0)),
                    "aperture_hits": int(np.count_nonzero(actual.exits["detected"])),
                    "host_scene_setup_seconds": prep_seconds,
                    "queue_seconds": times,
                    "profile": profiles,
                    "cuda_pool": memory.spans["device_history"],
                    "device_memory_at_pool_high_water": memory.device_high_water,
                    "parity": "pass",
                }
            )
    return {"histories": rows}


def tune(cp):
    from pyrite.optimization import Categorical, Objective, OptunaOptimizer, ParameterSpace

    args, kwargs = workload(262144, 3)
    expected = nav.scene_first_interactions(*args, **kwargs)
    optimizer = OptunaOptimizer(
        ParameterSpace(
            {
                "chunk": Categorical((4096, 16384, 65536, 131072, 262144)),
                "threads": Categorical((32, 64, 128, 256, 512)),
            }
        ),
        (Objective("seconds", "minimize", "s"),),
        seed=SEED,
    )
    trials = []
    for _ in range(24):
        proposal = optimizer.ask()
        chunk = proposal.parameters["chunk"]
        threads = proposal.parameters["threads"]
        run = partial(cuda_host, cp, args, kwargs, chunk, "fused", threads)
        try:
            parity(expected, run())
            times = measure(run, repeats=3)
        except Exception:
            optimizer.tell(proposal, None, failed=True)
            raise
        optimizer.tell(proposal, (float(np.median(times)),))
        trials.append({"chunk": chunk, "threads": threads, "seconds": times})
    best = int(optimizer.study.best_params["chunk"])
    best_threads = int(optimizer.study.best_params["threads"])
    # Fresh alternating observations; optimizer trials are selection data only.
    holdout = {"unchunked": [], "selected": []}
    for repeat in range(9):
        arms = (("unchunked", 262144, 128), ("selected", best, best_threads))
        for name, chunk, threads in arms if repeat % 2 == 0 else reversed(arms):
            start = perf_counter()
            actual = cuda_host(cp, args, kwargs, chunk, "fused", threads)
            holdout[name].append(perf_counter() - start)
            parity(expected, actual)
    return {
        "tuning": {
            "rays": 262144,
            "regions": 3,
            "seed": SEED,
            "trials": trials,
            "selected_chunk": best,
            "selected_threads": best_threads,
            "holdout_seconds": holdout,
        }
    }


def trace(cp):
    from cupy.cuda import profiler

    args, kwargs = workload(16384, 3)
    for _ in range(2):
        cuda_host(cp, args, kwargs, 16384)
    profiler.start()
    for _ in range(5):
        cuda_host(cp, args, kwargs, 16384)
    cp.cuda.get_current_stream().synchronize()
    profiler.stop()
    return {"trace_calls": 5, "rays_per_call": 16384, "regions": 3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scaling", "histories", "trace", "tune"))
    args = parser.parse_args()
    backend = select_backend("cuda")
    cp = backend.xp
    result = {"scaling": scaling, "histories": histories, "trace": trace, "tune": tune}[args.mode](
        cp
    )
    root = Path(__file__).resolve().parents[2]
    sources = (
        "checks/photon_cuda/benchmark.py",
        "checks/photon_first_flight_cuda.py",
        "src/pyrite/montecarlo/transport/photon_cuda.py",
        "src/pyrite/montecarlo/transport/_photon_cuda_kernel.py",
        "src/pyrite/montecarlo/transport/photon_navigation.py",
    )
    if args.mode == "histories":
        sources += (
            "checks/characteristic_device_memory_1455.py",
            "src/pyrite/montecarlo/transport/photon_histories.py",
            "src/pyrite/montecarlo/transport/photon_cuda_events.py",
        )
    result.update(
        {
            "device": backend.device.name,
            "cupy": cp.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "seed": SEED,
            "epdl_table_sha256": EPDL_TABLE_SHA256,
            "warmups": 2,
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "device_pool_reserved_bytes": cp.get_default_memory_pool().total_bytes(),
            "memory_scope": "combined process peak and retained device pool, not per-arm peaks",
            "source_sha256": {
                path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in sources
            },
        }
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
