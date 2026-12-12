"""Isolated #2013 trial of the four #2009 arms. Run as a module in py314t.

Each arm runs the production history-GPU feed (``_BlockRun``) inside the
exclusive thread-run lease, with ``PYRITE_MC_SCORER_LANES``-style lanes:
per-lane threads, streams and scorer reservations, and the lane feed depth.
This process has no other runner, checkpoint or callback. Only timing and
score-interval hooks are added; no ownership or memory check is relaxed.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import sysconfig
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from threading import Lock, get_native_id
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace
from unittest.mock import patch

ARMS = ("lanes-1", "lanes-2", "score-lanes-1", "score-lanes-2")
HISTORIES, BLOCK, WORKERS = 40_000, 5_000, 4


def _require_free_threading():
    if sys.version_info[:2] != (3, 14) or not sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise RuntimeError("use the py314t environment")
    if "gil" in sys._xoptions or os.environ.get("PYTHON_GIL"):
        raise RuntimeError("remove explicit GIL overrides so unsupported imports are detectable")
    if sys._is_gil_enabled():
        raise RuntimeError("the GIL was enabled during the lane trial")


def _prepare_catalog():
    """Gemmi 0.7.5 imports on cp314t but enables the GIL. Parse in one child.

    Only the normal CIF adapter runs there. Catalog validation, freezing and
    caching run in this process, before any worker or CUDA context exists.
    """
    from pyrite.materials import _cif, _parse, catalog

    def read(path, mosaic_fwhm_deg):
        return pool.submit(_cif.load_crystal_from_cif, path, mosaic_fwhm_deg).result()

    with (
        patch.dict(os.environ, PYTHON_GIL="1"),
        ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool,
        patch.object(_parse, "load_crystal_from_cif", read),
    ):
        catalog._get_default_catalog()
    _require_free_threading()


class _ScoreLog:
    """Score intervals per native thread. Host overlap can include blocking
    CUDA calls; it says nothing about simultaneous kernels on the device."""

    def __init__(self):
        self.lock = Lock()
        self.intervals = {}

    def wrap(self, score):
        def timed(index, payload):
            start = perf_counter_ns()
            try:
                return score(index, payload)
            finally:
                with self.lock:
                    self.intervals.setdefault(get_native_id(), []).append(
                        (start, perf_counter_ns())
                    )

        return timed


def _lane_stats(intervals, width, peak_slots):
    if len(intervals) != width:
        raise RuntimeError(f"expected {width} scoring threads, found {len(intervals)}")
    counts = sorted(len(spans) for spans in intervals.values())
    overlap = 0
    if width == 2:
        first, second = intervals.values()
        overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in first for c, d in second)
    return dict(blocks_per_lane=counts, host_overlap_ns=overlap, peak_slots=peak_slots)


def _signature(output):
    import numpy as np

    from checks.streamed_scoring_memory import SPECTRA
    from checks.thread_pipeline_integration import _digest

    spectra = {name: output[name] for name in (*SPECTRA, "brem", "E_grid", "E_grid_brem")}
    if not all(np.isfinite(values).all() for values in spectra.values()):
        raise RuntimeError("non-finite scoring output")
    if output["n_segments"] <= 0 or not np.any(spectra["brem_wide"]):
        raise RuntimeError("empty scoring output")
    return dict(sha256=_digest(spectra), segments=int(output["n_segments"]))


def _measure(arms, repeats, run, sync, capture=None, *, pool_stats=None):
    """One warm-up per arm. Reverse each pair on alternating repetitions."""
    reference = None
    samples = []

    def trial(arm, rep):
        nonlocal reference
        sync()
        start_cpu = process_time_ns()
        start = perf_counter_ns()
        output, stats = run(arm)
        sync()
        wall, cpu = perf_counter_ns() - start, process_time_ns() - start_cpu
        _require_free_threading()
        result = _signature(output)
        if reference is None:
            reference = result
        if result != reference:
            raise RuntimeError(f"{arm} rep {rep}: parity failure {result} != {reference}")
        # Sample only after the timed fence. Distinguish live allocations
        # from free blocks retained by CuPy in per-stream arenas.
        if pool_stats is not None:
            stats = {**stats, **pool_stats()}
        samples.append(dict(arm=arm, rep=rep, wall_ns=wall, cpu_ns=cpu, **result, **stats))

    for arm in arms:
        trial(arm, 0)
    with capture if capture is not None else nullcontext():
        for rep in range(1, repeats + 1):
            for arm in arms if rep % 2 else reversed(arms):
                trial(arm, rep)
    return dict(reference=reference, samples=samples)


def _timings(samples):
    report = {}
    for name in ("lanes", "score-lanes"):
        paired = []
        for width in (1, 2):
            arm = f"{name}-{width}"
            times = [s["wall_ns"] / 1e6 for s in samples if s["arm"] == arm and s["rep"]]
            paired.append(times)
            report[arm] = dict(median_ms=median(times), min_ms=min(times), max_ms=max(times))
        ratios = [one / two for one, two in zip(*paired, strict=True)]
        report[name] = dict(paired_speedups=ratios, median_speedup=median(ratios))
    return report


def _exercise(case, sync, repeats, profile_arm):
    import cupy
    from cupyx.profiler import profile

    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import _history_gpu
    from pyrite.montecarlo.runner._thread_run import thread_run_scope
    from pyrite.montecarlo.runner.history_shards import shard_ranges, transport_history_shard

    # Materialize identical counter-addressed rows once, outside timing and
    # outside the transport ledger. This also warms CPU dispatch before fanout.
    stored = [transport_history_shard(case, a, b) for a, b in shard_ranges(case, BLOCK)]
    arms = (profile_arm,) if profile_arm else ARMS
    is_oom, feed = runner._is_gpu_oom, _history_gpu.run_thread_feed
    peaks = []
    lane_tids = set()

    def pool_stats():
        pool = cupy.get_default_memory_pool()
        streams = _history_gpu._lane_stream.cache_info()
        return dict(
            pool_reserved_bytes=int(pool.total_bytes()),
            pool_live_bytes=int(pool.used_bytes()),
            lane_streams_created=streams.misses,
            lane_streams_reused=streams.hits,
        )

    def refuse_retry(error):
        if is_oom(error):
            raise RuntimeError("GPU allocation recovery invalidates lane timing") from error
        return False

    def recorded_feed(*args, **kwargs):
        stats = feed(*args, **kwargs)
        peaks.append(stats.peak_slots)
        return stats

    class Replay(_history_gpu._BlockRun):
        def prepare(self, index, token):
            return lambda: (stored[index], 0)

    def run(arm):
        width = int(arm[-1])
        log = _ScoreLog()
        blocks = (Replay if arm.startswith("score-") else _history_gpu._BlockRun)(case, BLOCK)
        blocks.score = log.wrap(blocks.score)
        settings = SimpleNamespace(workers=WORKERS, eager=True, lanes=width)
        with thread_run_scope(WORKERS, width, free_threading=True) as check:
            output = blocks.run(settings, sync, check, None)
        expected = min(len(stored), _history_gpu._feed_depth(WORKERS, width))
        if (peak := peaks.pop()) != expected:
            raise RuntimeError(f"{arm}: feed reached {peak} live slots, expected {expected}")
        lane_tids.update(log.intervals)
        return output, _lane_stats(log.intervals, width, expected)

    with (
        patch.object(runner, "_is_gpu_oom", refuse_retry),
        patch.object(_history_gpu, "run_thread_feed", recorded_feed),
    ):
        _require_free_threading()
        report = _measure(
            arms, repeats, run, sync, profile() if profile_arm else None, pool_stats=pool_stats
        )
    report.update(lane_tids=sorted(lane_tids), profile_arm=profile_arm)
    if not profile_arm:
        report["timings"] = _timings(report["samples"])
    return report


def _trial(args):
    _prepare_catalog()
    import cupy
    import numba
    import numpy as np
    import psutil
    from endf_parserpy import EndfParserFactory

    from checks.streamed_scoring_memory import _case
    from checks.thread_pipeline_integration import _environment
    from pyrite._math_mode import math_mode_scope
    from pyrite._util.hashing import file_sha256
    from pyrite.campaign.realization import prepare_executor_case
    from pyrite.execution.history_gpu import HistoryGPUExecutor
    from pyrite.montecarlo.runner._history_gpu import _prepare_device
    from pyrite.montecarlo.runner._lazy_device_imports import _complete_lazy_device_imports
    from pyrite.montecarlo.runner._thread_admission import validate_shard_thread_case
    from pyrite.montecarlo.runner._thread_runtime import validate_thread_runtime
    from pyrite.montecarlo.runner.shard_scoring import scoring_scope

    _complete_lazy_device_imports()
    # EndfFile selects its parser lazily. A cached optional C++ build can
    # re-enable the GIL even after a successful endf_parserpy import.
    parser = EndfParserFactory.create(select="fastest", warn_slow=False)
    if sys._is_gil_enabled():
        raise RuntimeError(
            "GIL enabled at ENDF setup. Check the py314t parser build in checks/README.md"
        )
    numba.get_num_threads()
    executor = HistoryGPUExecutor(block_electrons=BLOCK, eager=True)
    case = prepare_executor_case(
        executor, _case("hopg", HISTORIES, 30, 1e4, 0, point_spot=True, fixed_reflections=True)
    )
    validate_shard_thread_case(case)
    _require_free_threading()
    source = case.get("cxr_source", "mc")
    if source not in ("mc", "none") or case.get("reflection_selection") is not None:
        raise ValueError("expected fixed HOPG reflections or CXR off")
    meta = dict(
        python=sys.version,
        gil=sys._is_gil_enabled(),
        kernel=platform.release(),
        numpy=np.__version__,
        numba=numba.__version__,
        cupy=cupy.__version__,
        psutil=psutil.__version__,
        threading_layer=numba.threading_layer(),
        endf_parser=type(parser).__name__,
        lock_sha256=file_sha256(Path("pixi.lock")),
        probe_sha256=file_sha256(Path(__file__)),
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        catalog=os.environ.get("PYRITE_CATALOG"),
        cxr=source,
        reflections=len(case["hkl_list"]),
        histories=HISTORIES,
        block=BLOCK,
        workers=WORKERS,
        seed=0,
        material="hopg",
        energy_keV=30,
    )
    if args.preflight:
        return dict(preflight=meta)
    # Four producers plus a CPU for each of the two scoring lanes.
    meta["threading_layer"] = validate_thread_runtime(WORKERS, 2, free_threading=True)
    meta.update(_environment("cuda"))
    with math_mode_scope("reproducible"), scoring_scope(case):
        sync = _prepare_device(case)
        report = _exercise(case, sync, args.repeats, args.profile_arm)
    _require_free_threading()
    return dict(provenance=meta, **report)


def _collect(output, repeats):
    """Keep untraced timings independent of every attribution pass."""
    from checks._lane_trace import summarize_trace
    from pyrite._util.io import atomic_write_json
    from pyrite.perf.gpu_capture.nsys import export_sqlite_command, nsys_command

    command = [sys.executable, "-m", "checks.free_threaded_lanes"]
    subprocess.run([*command, "--repeats", str(repeats), "--output", str(output)], check=True)
    report = json.loads(output.read_text())
    report["traces"] = {}
    missing = []
    for arm in ARMS:
        base = output.with_name(f"{output.stem}-{arm}")
        record, database = Path(f"{base}.json"), Path(f"{base}.sqlite")
        child = [*command, "--output", str(record), "--profile-arm", arm, "--repeats", "3"]
        cmd = nsys_command("nsys", base, [], osrt=True)
        subprocess.run(
            [*cmd, "--osrt-threshold=1000", "--osrt-backtrace-threshold=1000", *child], check=True
        )
        trace = json.loads(record.read_text())
        if trace["reference"] != report["reference"]:
            raise RuntimeError(f"{arm}: traced result differs from untraced reference")
        subprocess.run(
            export_sqlite_command("nsys", Path(f"{base}.nsys-rep"), database), check=True
        )
        metrics = summarize_trace(database, 3, lane_tids=trace["lane_tids"])
        report["traces"][arm] = metrics
        if not (metrics["cuda_runtime"] or metrics["cuda_driver"]):
            missing.append(f"{arm}: CUDA API")
        if not (metrics["lock_wait"] or metrics["ioctl"]):
            missing.append(f"{arm}: OS runtime")
        atomic_write_json(output, report)
    if missing:
        raise RuntimeError("missing lane trace evidence: " + ", ".join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="build the case without a GPU")
    mode.add_argument("--nsys", action="store_true", help="also capture each arm separately")
    mode.add_argument("--profile-arm", choices=ARMS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1 or (not args.preflight and args.output is None):
        parser.error("measurement requires --output and positive repeats")
    _require_free_threading()
    if os.environ.get("PYRITE_STREAM_CHECKPOINT_DIR"):
        parser.error("disable checkpoint restart for this experiment")
    # A fresh interpreter per invocation. Set native limits before importing
    # the scientific stack, including in the catalog helper.
    os.environ.update(
        PYRITE_MC_BACKEND="cpu" if args.preflight else "cuda",
        PYRITE_MC_TRANSPORT_CORE="per-electron",
        PYRITE_MC_TRANSPORT_PRECISION="fp64",
        PYRITE_MATH="reproducible",
        PYRITE_FP64="0",
        STREAM_GRID="final",
        NUMBA_THREADING_LAYER="threadsafe",
        NUMBA_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYRITE_EXPERIMENTAL_FREE_THREADING="1",
    )
    if args.nsys:
        _collect(args.output, args.repeats)
        return
    report = _trial(args)
    from pyrite._util.io import atomic_write_json

    if args.output:
        atomic_write_json(args.output, report)
    print(json.dumps(report.get("timings", report), indent=2))


if __name__ == "__main__":
    main()
