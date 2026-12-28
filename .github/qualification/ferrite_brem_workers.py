"""Compare fixed-budget CPU BremsLib scoring through the installed Ferrite wheel.

Run under a dedicated CPU allocation with NUMBA_NUM_THREADS set to its size and
BLAS thread counts set to one. Supply an empty NUMBA_CACHE_DIR to measure first
calls with a cold Numba cache, or reuse it to measure cache-load startup.
Each shape, mode, arm and caller has its own cache subdirectory.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import resource
import sys
from functools import partial
from importlib import import_module
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

_SEED = 1794
_BASELINE_ARMS = ("numba", "serial", "parallel")


def _timed(call):
    wall, cpu = perf_counter(), process_time()
    result = call()
    return result, (perf_counter() - wall, process_time() - cpu)


def _workload(shape, band, sparse):
    import numpy as np

    from pyrite.montecarlo.spectrum import brem
    from tests.montecarlo.brem.test_brem_cpu_fused import _case, _table
    from tests.montecarlo.brem.test_brem_photon_blocking import _segments

    n_rows, n_bins = shape
    tables = {"C": _table(6), "N": _table(7)}
    _, kwargs = _case(tables, layered=True, plasma=30.0, band=False)
    segments = _segments(n=n_rows, seed=_SEED, n_electrons=32)
    segments["E_repr_keV"] = segments["E_keV"].copy()
    photons = (
        np.geomspace(185_000.0, 240_000.0, n_bins)
        if sparse
        else np.geomspace(800.0, 150_000.0, n_bins)
    )
    if band:
        kwargs["electron_band_weights"] = np.gradient(photons)
    brem._USE_JIT_BREM_REDUCTION = True
    return lambda: brem.mc_brem_spectrum(segments, photons, **kwargs)


def _silicon_workload():
    import numpy as np

    import pyrite as pr
    from pyrite import api
    from pyrite.config import FixedSampling, RadiationNumerics, TransportNumerics
    from pyrite.detectors import EnergyBins
    from pyrite.montecarlo.runner import run_case
    from pyrite.montecarlo.runner.case_tables import case_table_markers

    # Same scene and numerics as the pinned 64-history Si continuum comparison.
    scene = pr.Scene(
        pr.Beam(
            energy_keV=300, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()
        ),
        pr.geometry.Slab("silicon", thickness_ang=2e6, tilt_deg=5, width=None, height=None),
        pr.Detector(),
        physics=pr.Physics(
            bremsstrahlung_model="bremslib",
            radiative_model="bremslib-soft-hard",
            radiative_cutoff_eV=1000,
            cxr_source="none",
        ),
    )
    case = api.build_case(
        scene,
        pr.Numerics(
            transport=TransportNumerics(energy_model="midpoint"),
            sampling=FixedSampling(64, 64),
            seed=1469,
            radiation=RadiationNumerics(
                energy_bins=EnergyBins(
                    cxr=np.linspace(1000, 20000, 16), brem=np.geomspace(2000, 280000, 24)
                )
            ),
        ),
    )
    return partial(run_case, case, transport_core="per-electron"), case_table_markers(case)


def _kernel(fused, native, caller, arm, threads, accumulate):
    import numpy as np

    # Reuse the exact arguments prepared by the whole caller.
    blocks = []

    def capture(rows, weight, energy, mu, table, out, q, **_options):
        blocks.append((rows, weight, energy, mu, table, out, q))

    with (
        patch.dict(os.environ, {"PYRITE_FERRITE_BREM": "1"}),
        patch.object(native, "brem_accumulate", capture),
    ):
        caller()
    if not blocks:
        raise RuntimeError("the workload did not reach the fused scorer")

    def run():
        for rows, weight, energy, mu, table, out, q in blocks:
            if arm != "numba":
                accumulate(rows, weight, energy, mu, table, out, q, threads=threads)
            elif q is not None:
                fused._band_rows(rows, weight, q, energy, mu, table, out, True, 0)
            elif energy.size >= 2 * fused._PHOTON_TILE:
                fused._spectrum_photon_tiles(rows, weight, energy, mu, table, 0, out)
            else:
                for tile in range(0, rows[0].size, fused._ROW_TILE):
                    stop = min(tile + fused._ROW_TILE, rows[0].size)
                    fused._spectrum_tile(rows, weight, tile, stop, energy, mu, table, out)

    def reset():
        for block in blocks:
            block[-2].fill(0.0)

    sizes = []
    for rows, _, energy, _, _, _, q in blocks:
        positive = np.sort(energy[energy > 0])
        per_row = np.searchsorted(positive, rows[0], side="right")
        step = max(1, (rows[0].size + 15) // 16)
        sizes.append(
            {
                "rows": rows[0].size,
                "bins": energy.size,
                "supported_cells": int(per_row.sum()),
                "estimated_supported_cells": int(per_row[::step].sum() * step),
                "units": rows[0].size if q is not None else (positive.size + 63) // 64,
            }
        )
    return run, reset, sizes


def _worker(pipe, shape, band, sparse, arm, allocation, cpus, index, inline_cells=0):
    started = perf_counter()
    if cpus is not None:
        os.sched_setaffinity(0, cpus)
    threads = 1 if arm == "serial" else allocation
    if root := os.environ.get("NUMBA_CACHE_DIR"):
        label = "silicon" if shape is None else f"{shape[0]}x{shape[1]}"
        mode = "band" if band else "spectrum"
        cache = Path(root) / f"{label}-{mode}-{arm}-{threads}-{index}"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(cache)

    import _pyrite_ferrite as native
    import numba
    import numpy as np

    from pyrite.montecarlo.spectrum import _brem_cpu_fused as fused

    numba.set_num_threads(allocation if shape is None or arm == "numba" else 1)
    os.environ["PYRITE_FERRITE_BREM"] = str(int(arm != "numba"))
    os.environ["PYRITE_FERRITE_BREM_THREADS"] = str(threads)
    base_accumulate = native.brem_accumulate
    if arm.startswith("pool"):
        options = {"_pooled": True}
        if arm == "pool-inline":
            options["_inline_cells_per_lane"] = inline_cells
        accumulate = partial(base_accumulate, **options)
    else:
        accumulate = base_accumulate
    native.brem_accumulate = accumulate
    ready = perf_counter()
    if shape is None:
        os.environ["PYRITE_FERRITE_TRANSPORT"] = "1"
        caller, markers = _silicon_workload()
    else:
        caller = _workload(shape, band, sparse)
        markers = None
    fixture = perf_counter() - ready
    output, cold = _timed(caller)
    arrays = (
        {"score": output}
        if isinstance(output, np.ndarray)
        else {key: value for key, value in output.items() if isinstance(value, np.ndarray)}
    )

    def measure_stage():
        preparation = 0.0
        stage = fused._staged_rows

        def timed_stage(*args):
            nonlocal preparation
            start = perf_counter()
            staged = stage(*args)
            preparation += perf_counter() - start
            return staged

        with patch.object(fused, "_staged_rows", timed_stage):
            caller()
        return preparation

    pipe.send(
        {
            "imports_s": ready - started,
            "fixture_s": fixture,
            "threads": threads,
            "cpus": cpus,
            "first_score": cold,
            "numpy": np.__version__,
            "numba": numba.__version__,
            "extension": import_module(base_accumulate.__module__).__file__,
            "digest": {
                key: hashlib.sha256(arr.tobytes()).hexdigest() for key, arr in arrays.items()
            },
            "output": {key: arr.tolist() for key, arr in arrays.items()},
            "n_segments": None if shape is not None else output["n_segments"],
            "table_markers": markers,
        }
    )
    for phase in iter(pipe.recv, None):
        if phase == "caller":
            pipe.send(_timed(caller)[1])
        elif phase == "staging":
            pipe.send(measure_stage())
        elif phase == "capture":
            caller_peak = _peak_rss_bytes()
            started = perf_counter()
            kernel, reset, blocks = _kernel(fused, native, caller, arm, threads, accumulate)
            pipe.send(
                {
                    "capture_s": perf_counter() - started,
                    "blocks": blocks,
                    "caller_peak_rss_bytes": caller_peak,
                }
            )
        else:
            reset()
            pipe.send(_timed(kernel)[1])
    pipe.send(_peak_rss_bytes())
    pipe.close()


def _peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _cpu_busy_ticks():
    if sys.platform != "linux":
        return {}
    ticks = {}
    for line in Path("/proc/stat").read_text().splitlines():
        name, *fields = line.split()
        if name.startswith("cpu") and name[3:].isdigit():
            user, nice, system, _, _, irq, softirq, steal, *_ = map(int, fields)
            ticks[name[3:]] = user + nice + system + irq + softirq + steal
    return ticks


def _receive(pipe, process):
    if not pipe.poll(120):
        raise RuntimeError(f"benchmark worker {process.pid} timed out")
    return pipe.recv()


def _compare(shape, band, sparse, budget, callers, repeats, affinity, arms, inline_cells):
    import numpy as np

    ctx = multiprocessing.get_context("spawn")
    groups = {}
    allocation = budget // callers
    slots = [None] * callers
    if affinity is not None:
        slots = [affinity[i : i + allocation] for i in range(0, budget, allocation)]
    try:
        for arm in arms:
            workers = []
            groups[arm] = workers
            for index, cpus in enumerate(slots):
                pipe, child = ctx.Pipe()
                process = ctx.Process(
                    target=_worker,
                    args=(child, shape, band, sparse, arm, allocation, cpus, index, inline_cells),
                )
                launch = perf_counter()
                process.start()
                child.close()
                workers.append((pipe, process))
                cold = _receive(pipe, process)
                cold["launch_through_first_score_s"] = perf_counter() - launch
                workers[-1] = (pipe, process, cold)
        reference = groups["numba"][0][2]["output"]
        serial = groups["serial"][0][2]["digest"]
        for arm, workers in groups.items():
            for _, _, cold in workers:
                output = cold.pop("output")
                if output.keys() != reference.keys():
                    raise AssertionError("output arrays differ between arms")
                if cold["n_segments"] != groups["numba"][0][2]["n_segments"]:
                    raise AssertionError("transport rows differ between arms")
                for name, expected in reference.items():
                    np.testing.assert_allclose(
                        output[name], expected, rtol=128 * np.finfo(float).eps, atol=0.0
                    )
                if arm != "numba" and cold["digest"] != serial:
                    raise AssertionError("native results differ byte for byte")

        samples = {arm: [{} for _ in range(repeats)] for arm in arms}
        host_busy = {}
        for phase in ("caller", "staging", "kernel"):
            if phase == "kernel":
                for workers in groups.values():
                    for pipe, process, cold in workers:
                        pipe.send("capture")
                        cold.update(_receive(pipe, process))
            for i in range(-3, repeats):
                if i == 0:
                    phase_started = perf_counter()
                    busy_before = _cpu_busy_ticks()
                order = arms if (i // len(arms)) % 2 == 0 else arms[::-1]
                shift = i % len(order)
                for arm in order[shift:] + order[:shift]:
                    workers = groups[arm]
                    start = perf_counter()
                    for pipe, _, _ in workers:
                        pipe.send(phase)
                    rows = [_receive(pipe, process) for pipe, process, _ in workers]
                    if i >= 0:
                        samples[arm][i][phase] = {"batch_s": perf_counter() - start, "calls": rows}
            busy_after = _cpu_busy_ticks()
            host_busy[phase] = {
                "wall_s": perf_counter() - phase_started,
                "ticks": {cpu: ticks - busy_before[cpu] for cpu, ticks in busy_after.items()},
            }

        return {
            "host_busy": host_busy,
            "samples": samples,
            "paired_speedup": {
                phase: [
                    serial_sample[phase]["batch_s"] / parallel_sample[phase]["batch_s"]
                    for serial_sample, parallel_sample in zip(
                        samples["serial"], samples["parallel"], strict=True
                    )
                ]
                for phase in ("caller", "kernel")
            },
            "workers": {
                arm: [_finish(pipe, process, cold) for pipe, process, cold in workers]
                for arm, workers in groups.items()
            },
        }
    finally:
        for workers in groups.values():
            for pipe, process, *_ in workers:
                pipe.close()
                if process.is_alive():
                    process.terminate()
                process.join()


def _finish(pipe, process, cold):
    pipe.send(None)
    peak = _receive(pipe, process)
    process.join()
    return cold | {"peak_rss_bytes": peak}


def _dispatch_startup(units, threads, pooled, repeats):
    import _pyrite_ferrite as native

    probe = partial(native._brem_dispatch_probe, units, threads, pooled)
    print(
        json.dumps(
            {
                "units": units,
                "threads": threads,
                "pooled": pooled,
                "dispatch": [_timed(probe)[1] for _ in range(repeats + 1)],
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--callers", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--shape", type=int, nargs=2, action="append", metavar=("ROWS", "BINS"))
    parser.add_argument("--sparse", action="store_true", help="shift photons to the support edge")
    parser.add_argument("--silicon", action="store_true", help="run the 64-history continuum case")
    parser.add_argument(
        "--dispatch-units", type=int, help="time cold and warm native dispatch alone"
    )
    parser.add_argument("--dispatch-pool", action="store_true")
    parser.add_argument(
        "--pool", action="store_true", help="include the reusable native worker arm"
    )
    parser.add_argument(
        "--inline-cells-per-lane",
        type=int,
        default=0,
        help="include a pool arm with this estimated supported-cell inline cutoff",
    )
    args = parser.parse_args()
    if not (0 < args.callers <= args.budget <= int(os.environ.get("NUMBA_NUM_THREADS", "0"))):
        parser.error("require 0 < callers <= budget <= NUMBA_NUM_THREADS")
    if args.budget % args.callers:
        parser.error("callers must divide the CPU budget evenly")
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    if affinity is not None and len(affinity) != args.budget:
        parser.error("pin the process to exactly --budget logical CPUs")
    if args.repeats <= 0 or any(min(shape) < 2 for shape in args.shape or ()):
        parser.error("repeats must be positive and each shape dimension at least two")
    if args.inline_cells_per_lane < 0:
        parser.error("inline cutoff must be nonnegative")
    if args.dispatch_units is not None:
        if args.dispatch_units <= 0 or args.callers != 1:
            parser.error("dispatch timing requires positive units and one caller")
        _dispatch_startup(args.dispatch_units, args.budget, args.dispatch_pool, args.repeats)
        return
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "seed": _SEED,
                "budget": args.budget,
                "callers": args.callers,
                "repeats": args.repeats,
                "affinity": affinity,
                "linux_user_hz": os.sysconf("SC_CLK_TCK") if sys.platform == "linux" else None,
                "cache_dir": os.environ.get("NUMBA_CACHE_DIR"),
                "inline_cells_per_lane": args.inline_cells_per_lane,
                "fields": "caller/kernel: [wall s, CPU s]; staging: row staging wall s",
            }
        ),
        flush=True,
    )
    shapes = (None,) if args.silicon else args.shape or ((64, 32), (1024, 512))
    arms = (*_BASELINE_ARMS, "pool") if args.pool else _BASELINE_ARMS
    if args.inline_cells_per_lane:
        arms = (*arms, "pool-inline")
    for shape in shapes:
        for band in (False,) if shape is None else (False, True):
            print(
                json.dumps(
                    {
                        "shape": shape,
                        "mode": "silicon" if shape is None else "band" if band else "spectrum",
                        "sparse": args.sparse,
                        **_compare(
                            shape,
                            band,
                            args.sparse,
                            args.budget,
                            args.callers,
                            args.repeats,
                            affinity,
                            arms,
                            args.inline_cells_per_lane,
                        ),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
