"""Single-case history shards: serial vs spawned processes vs threads (#1961).

Diagnostic only; run on a pinned remote CPU allocation (``shard_routes_1961.sbatch``).
Each invocation is one fresh process running one arm ``--repeats`` times; the
first repeat is the cold (fresh-process) call, the rest are warm. Per repeat it
records the transport phase (until the shard join starts), the join plus
spectrum phase, the first shard's completion time (spawn/warm-up proxy), the
row bytes that cross the route boundary, peak RSS and PSS summed over this
process and its children, and SHA-256 digests of the spectra. The serial arm
runs the same per-electron core in one process (one native transport lane).

The hopg-spread scene (#2005) times the whole public simulate call instead.
It uses energy spread, unequal populations and the public electron cutoffs.
Only the process control forces a thread admission refusal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

SCENES = {
    # Scoring-heavy: the #1956/#1959 HOPG fixture (fixed grid, four basal families).
    "hopg-cxr": {"thickness_ang": 1.0e4, "cxr_source": "mc"},
    # Transport-heavy control: ten times thicker, CXR off.
    "hopg-transport": {"thickness_ang": 1.0e5, "cxr_source": "none"},
    "hopg-spread": {"thickness_ang": 1.0e4, "cxr_source": "mc"},
}
SPECTRA = ("spec", "spec_characteristic", "brem_wide")


def build_input(scene: str, histories: int, seed: int):
    import pyrite as pr
    from pyrite import api
    from pyrite.config import (
        CxrReflections,
        FixedSampling,
        KernelTuning,
        RadiationNumerics,
        TransportNumerics,
    )
    from pyrite.detectors import EnergyBins

    spec = SCENES[scene]
    host = scene == "hopg-spread"
    numerics = pr.Numerics(
        sampling=FixedSampling(
            cxr_histories=histories, brem_histories=max(1, histories // 2) if host else histories
        ),
        execution=KernelTuning(transport_core="per-electron") if host else None,
        seed=seed,
        transport=TransportNumerics(energy_model="midpoint"),
        radiation=RadiationNumerics(
            cxr_reflections=CxrReflections(n_families=4),
            energy_bins=EnergyBins(
                cxr=np.linspace(1000.0, 20000.0, 400), brem=np.arange(1000.0, 30000.0, 1000.0)
            ),
        ),
    )
    physics = pr.Physics(
        bremsstrahlung_model="bremslib",
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=1000.0,
        cxr_source=spec["cxr_source"],
    )
    scene_obj = pr.Scene(
        pr.Beam(
            30.0,
            transverse=pr.beams.PointSpot(),
            longitudinal=pr.beams.PointBunch(),
            energy_spread_frac=1e-3 if host else None,
        ),
        pr.geometry.Slab(
            "hopg",
            thickness_ang=spec["thickness_ang"],
            tilt_deg=30.0,
            footprint=pr.geometry.Footprint(5.0, 5.0),
        ),
        pr.Detector(),
        physics=physics,
    )
    if host:
        return scene_obj, numerics
    case = api.build_case(scene_obj, numerics)
    return replace(case, E_cut_lines_keV=5.0, E_cut_brem_keV=5.0)


class MemorySampler:
    """Peak RSS and PSS summed over this process tree, sampled every ``period`` s."""

    def __init__(self, period: float = 0.1):
        import psutil

        self._root = psutil.Process()
        self._period = period
        self._stop = threading.Event()
        self.peak_rss = self.peak_pss = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        import psutil

        rss = pss = 0
        for proc in [self._root, *self._root.children(recursive=True)]:
            try:
                info = proc.memory_full_info()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            rss += info.rss
            pss += getattr(info, "pss", info.rss)
        self.peak_rss = max(self.peak_rss, rss)
        self.peak_pss = max(self.peak_pss, pss)

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()


def digests(output) -> dict[str, str]:
    out = {}
    for key in SPECTRA:
        value = output.get(key)
        if value is not None:
            array = np.ascontiguousarray(np.asarray(value))
            out[key] = hashlib.sha256(array.tobytes()).hexdigest()
    return out


def run_host(request, route: str, workers: int, worker_bytes: int) -> dict:
    from pyrite import simulate
    from pyrite.execution import HostResources
    from pyrite.montecarlo.runner import _thread_admission

    scene, numerics = request
    resources = HostResources(
        cpu_workers=workers, worker_memory=worker_bytes if workers > 1 else None
    )
    # Exercise the real fallback without adding a public route override.
    control = (
        patch.object(
            _thread_admission,
            "validate_shard_thread_case",
            side_effect=_thread_admission.ShardThreadRefusal("#2005 process control"),
        )
        if route == "process"
        else nullcontext()
    )
    with control, MemorySampler() as memory:
        start = time.perf_counter()
        result = simulate(scene, numerics=numerics, resources=resources)
        elapsed = time.perf_counter() - start
    layout = result.provenance["host_execution"]
    if layout["route"] != route or layout["cpu_workers"] != workers:
        raise RuntimeError(f"expected {route} at {workers} workers, got {layout}")
    output = {
        "spec": result.cxr.incoherent.density,
        "brem_wide": result.brem.density,
    }
    if result.characteristic is not None:
        output["spec_characteristic"] = result.characteristic.density
    return {
        "wall_s": elapsed,
        "peak_rss_bytes": memory.peak_rss,
        "peak_pss_bytes": memory.peak_pss,
        "layout": layout,
        "identity": result.provenance["identity_digest"],
        "digests": digests(output),
    }


def run_once(case, route: str, workers: int, worker_bytes: int) -> dict:
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import host_parallel
    from pyrite.montecarlo.runner.stream_sizing import retained_nbytes

    marks: dict = {}
    record: dict = {}
    join = host_parallel.run_case_from_shards

    def timed_join(case, shards, **kwargs):
        marks["join"] = time.perf_counter()
        marks["row_bytes"] = sum(retained_nbytes(shard) for shard in shards)
        return join(case, shards, **kwargs)

    def first_shard(done, total):
        marks.setdefault("first", time.perf_counter())

    token = runner._TRANSPORT_PROGRESS.set(first_shard)
    try:
        with (
            MemorySampler() as memory,
            patch.object(host_parallel, "run_case_from_shards", timed_join),
        ):
            start = time.perf_counter()
            if route == "serial":
                output = runner.run_case(case, transport_core="per-electron")
            else:
                output, record = host_parallel.run_case_parallel(
                    case,
                    transport_core="per-electron",
                    workers=workers,
                    worker_bytes=worker_bytes,
                    route=route,
                )
            end = time.perf_counter()
    finally:
        runner._TRANSPORT_PROGRESS.reset(token)
    join_at = marks.get("join")
    return {
        "wall_s": end - start,
        "transport_s": None if join_at is None else join_at - start,
        "join_score_s": None if join_at is None else end - join_at,
        "first_shard_s": None if "first" not in marks else marks["first"] - start,
        "row_bytes": marks.get("row_bytes"),
        "peak_rss_bytes": memory.peak_rss,
        "peak_pss_bytes": memory.peak_pss,
        "layout": record,
        "digests": digests(output),
    }


def environment() -> dict:
    import numba

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "numba_threads": numba.get_num_threads(),
        "numba_layer_config": numba.config.THREADING_LAYER,
        "env": {
            key: os.environ.get(key)
            for key in (
                "NUMBA_NUM_THREADS",
                "NUMBA_THREADING_LAYER",
                "OMP_NUM_THREADS",
                "PYRITE_MATH",
                "PYRITE_MC_BACKEND",
            )
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=sorted(SCENES), required=True)
    parser.add_argument("--route", choices=("serial", "process", "thread"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--histories", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=1961)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker-gib", type=float, default=2.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.route == "serial" and args.workers != 1:
        parser.error("the serial arm runs one worker")
    host = args.scene == "hopg-spread"
    case = build_input(args.scene, args.histories, args.seed)
    run = run_host if host else run_once
    worker_bytes = int(args.worker_gib * 2**30)
    runs = []
    for repeat in range(args.repeats):
        row = run(case, args.route, args.workers, worker_bytes)
        row["repeat"] = repeat
        row["phase"] = "cold" if repeat == 0 else "warm"
        runs.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "digests"}), flush=True)
    try:
        import numba

        layer = numba.threading_layer()
    except ValueError:
        layer = None  # no parallel region ran
    result = {
        "issue": 2005 if host else 1961,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "environment": {**environment(), "numba_threading_layer": layer},
        "runs": runs,
    }
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
