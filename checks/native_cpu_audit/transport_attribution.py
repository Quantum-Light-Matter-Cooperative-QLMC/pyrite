"""Warm fixed-count transport attribution for #1693. Run on a pinned allocation."""

import argparse
import json
import os
import resource
import runpy
import select
import sys
import traceback
import warnings
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

import pyrite as pr
from pyrite._backend import BACKEND
from pyrite._progress import PhaseProgress, progress_heartbeat
from pyrite._util.io import atomic_write_text
from pyrite.campaign.trajectories import trajectory_request
from pyrite.config import FixedSampling, KernelTuning, RadiationNumerics, TransportKernelTuning
from pyrite.detectors import EnergyBins
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import case_driver
from pyrite.montecarlo.runner.case_tables import case_table_markers
from pyrite.montecarlo.runner.scheduling import _SpectrumActivity, _TransportProgress
from pyrite.montecarlo.runner.transport_options import transport_tuning
from pyrite.montecarlo.transport import host_pass

_AUDIT = Path(__file__).resolve().parents[1] / "native_cpu_audit.py"
FIXTURES = {
    "hopg": ("hopg", 300.0, 1e4),
    "si": ("silicon", 300.0, 2e6),
    "w": ("tungsten", 1000.0, 1e6),
    "layered": ("mos2", 300.0, 1e4),
    # Crystalline substrate: shell soft/hard refuses the amorphous sio2 layer.
    "layered-si": ("mos2", 300.0, 1e4),
}
SUBSTRATES = {"layered": "sio2", "layered-si": "silicon"}
PHYSICS = {
    "production": {},
    "continuous": dict(inelastic_model="continuous", radiative_model="uncoupled", straggling=False),
    "shell": dict(radiative_model="uncoupled"),
    "radiative": dict(inelastic_model="continuous", straggling=False),
    "secondary": dict(secondary_threshold_eV=5000),
    "mixed-elastic": dict(transport_mode="mixed"),
    "elastic-deflection": dict(
        straggling=False,
        inelastic_model="continuous",
        radiative_model="uncoupled",
        atomic_electron_deflection="none",
    ),
}


def request(fixture, mode, precision, histories, schedule=None):
    material, energy, thickness = FIXTURES[fixture]
    beam = pr.Beam(
        energy_keV=energy, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()
    )
    target = pr.geometry.Slab(
        material, thickness_ang=thickness, tilt_deg=5, width=None, height=None
    )
    if fixture in SUBSTRATES:
        target = pr.geometry.Stack.on_substrate(
            material,
            thickness,
            SUBSTRATES[fixture],
            1e6,
            tilt_deg=5,
            footprint=pr.geometry.Footprint(5, 5),
        )
    numerics = pr.Numerics(
        sampling=FixedSampling(histories, histories),
        seed=1469,
        execution=KernelTuning(
            transport=TransportKernelTuning(precision=precision, schedule=schedule)
        ),
        radiation=RadiationNumerics(
            energy_bins=EnergyBins(
                cxr=np.linspace(1000, 20000, 400), brem=np.arange(1000, 1e5, 1000)
            )
        ),
    )
    _, case, resolved = trajectory_request(
        beam, target, pr.Physics(**PHYSICS[mode]), numerics, None
    )
    return case, resolved


class TransportProbe:
    """Collect one diagnostic call using existing ranges and transport results."""

    def __init__(self, digest):
        self.digest = digest
        self.stack = []
        self.ranges = defaultdict(list)
        self.rows = None
        self.attempts = []
        self.kernel_events = []
        self.events = None
        if BACKEND.name != "cpu":
            from cupy.cuda import Event

            self.events = Event

    def push(self, name):
        event = self.events() if self.events and name.endswith(".launch") else None
        if event is not None:
            event.record()
        self.stack.append((name, perf_counter(), event))

    def pop(self):
        name, start, event = self.stack.pop()
        if event is not None:
            end = self.events()
            end.record()
            self.kernel_events.append((event, end))
        if name.startswith("pyrite.transport."):
            self.ranges[name].append(perf_counter() - start)

    def transport(self, original, *args, **kwargs):
        out = original(*args, **kwargs)
        self.rows = out["segs"]
        return out

    def attempt(self, original, inputs, launch, electron_start, controls):
        started = perf_counter()
        record = {
            "histories": inputs.Ne,
            "step_budget": inputs.max_steps,
            "core": controls.transport_core,
            "secondary_generation": launch is not None,
        }
        self.attempts.append(record)
        try:
            return original(inputs, launch, electron_start, controls)
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            record["seconds"] = perf_counter() - started

    def record(self):
        device_ms = []
        if self.kernel_events:
            from cupy.cuda import get_elapsed_time

            self.kernel_events[-1][1].synchronize()
            device_ms = [get_elapsed_time(start, end) for start, end in self.kernel_events]
        segs = self.rows
        events, counts = np.unique(segs["event_kind"], return_counts=True)
        arrays = {key: value for key, value in segs.items() if isinstance(value, np.ndarray)}
        return {
            "phase_host_seconds": dict(self.ranges),
            "launch_range_device_ms": device_ms,
            "pass_attempts": self.attempts,
            "rows": int(segs["L_ang"].size),
            "physical_flights": int(np.count_nonzero(segs["substep_id"] == 0)),
            "row_end_events": dict(zip(events.tolist(), counts.tolist(), strict=True)),
            "logical_array_bytes": sum(a.nbytes for a in arrays.values()),
            "counts": {k: int(v) for k, v in segs.items() if k.startswith("n_") and np.isscalar(v)},
            "array_digests": {k: self.digest(v) for k, v in arrays.items()},
        }


class MemoryTrace:
    """Per-stage CuPy pool peaks and large-allocation sites for one call (#1711)."""

    def __init__(self, threshold_bytes=256 << 20):
        import cupy

        self.cupy = cupy
        self.pool = cupy.get_default_memory_pool()
        self.threshold = threshold_bytes
        self.stage = "setup"
        self.stages = {}
        self.large = []
        trace = self

        class Hook(cupy.cuda.MemoryHook):
            name = "pyrite-1711-trace"

            def alloc_preprocess(self, **kwargs):
                trace.requested(int(kwargs["mem_size"]))

            def alloc_postprocess(self, **kwargs):
                trace.allocated()

        self.hook = Hook()

    def snapshot(self):
        free, total = self.cupy.cuda.runtime.memGetInfo()
        return dict(
            pool_used=int(self.pool.used_bytes()),
            pool_total=int(self.pool.total_bytes()),
            pool_limit=int(self.pool.get_limit()),
            device_free=int(free),
            device_total=int(total),
        )

    def enter(self, stage):
        self.stage = stage
        self.stages.setdefault(stage, {"entry": self.snapshot(), "peak_used": 0})

    def allocated(self):
        entry = self.stages.setdefault(self.stage, {"entry": None, "peak_used": 0})
        entry["peak_used"] = max(entry["peak_used"], int(self.pool.used_bytes()))

    def requested(self, size):
        """Log a large request before it can fail, so an OOM keeps its site."""
        if size >= self.threshold:
            used = int(self.pool.used_bytes())
            frames = [
                f"{Path(f.filename).name}:{f.lineno}:{f.name}"
                for f in traceback.extract_stack()[:-3]
                if "pyrite" in f.filename
            ]
            self.large.append(
                dict(stage=self.stage, bytes=size, pool_used=used, stack=frames[-12:])
            )

    @contextmanager
    def active(self):
        original_transport = runner._transport_case
        original_stage = case_driver._spectrum_stage_start

        def transport(*args, **kwargs):
            self.enter("transport")
            out = original_transport(*args, **kwargs)
            self.enter("transport_done")
            return out

        def stage(name):
            self.enter(f"spectrum:{name}")
            return original_stage(name)

        with (
            self.hook,
            patch.object(runner, "_transport_case", transport),
            patch.object(case_driver, "_spectrum_stage_start", stage),
        ):
            self.enter("start")
            try:
                yield self
            finally:
                self.enter("end")


@contextmanager
def report_progress(transport_only):
    """Log runner activity and heartbeat during opaque transport or scoring."""

    def emit(message):
        print(message, file=sys.stderr, flush=True)

    phase = PhaseProgress("Transport", emit)
    phase.update()

    def scoring(stage, *, step=None):
        nonlocal phase
        name = stage if step is None else step
        if phase.phase != name:
            phase = PhaseProgress(name, emit)
            phase.update()
        if step is not None:
            emit(stage)

    def report_transport(done, total):
        eta = transport.eta_seconds
        estimate = "" if eta is None else f" · ETA {eta:.1f}s"
        emit(f"Transport · {done:,}/{total:,} histories{estimate}")

    transport = _TransportProgress(
        False,
        report_transport,
        on_complete=None if transport_only else lambda: scoring("Spectrum"),
    )
    spectrum = _SpectrumActivity(scoring, None)
    transport_token = runner._TRANSPORT_PROGRESS.set(transport)
    spectrum_token = runner._SPECTRUM_PROGRESS.set(spectrum)
    try:
        with progress_heartbeat(lambda: phase.poll(), 10.0):
            yield
    finally:
        runner._SPECTRUM_PROGRESS.reset(spectrum_token)
        runner._TRANSPORT_PROGRESS.reset(transport_token)


@contextmanager
def perf_window(paths):
    """Gate perf stat around one warm transport call using acknowledged commands."""
    control_path, ack_path = paths
    with ExitStack() as close:
        control = os.open(control_path, os.O_WRONLY | os.O_NONBLOCK)
        close.callback(os.close, control)
        ack = os.open(ack_path, os.O_RDONLY | os.O_NONBLOCK)
        close.callback(os.close, ack)

        def command(action):
            os.write(control, action.encode("ascii") + b"\n")
            if (
                not select.select([ack], [], [], 5.0)[0]
                or os.read(ack, 16).rstrip(b"\0") != b"ack\n"
            ):
                raise RuntimeError(f"perf did not acknowledge {action}")

        command("enable")
        try:
            yield
        finally:
            command("disable")


def measure(
    case,
    numerics,
    core,
    digest,
    diagnostic=False,
    keep=None,
    *,
    progress=False,
    transport_only=False,
    perf_control=None,
    memory_trace=None,
):
    probe = TransportProbe(digest)
    original = runner._transport_case
    original_pass = host_pass._run_validated_pass
    phases = patch.multiple(runner, _nsys_push=probe.push, _nsys_pop=probe.pop)
    capture = patch.object(
        runner, "_transport_case", lambda *args, **kw: probe.transport(original, *args, **kw)
    )
    attempts = patch.object(
        host_pass, "_run_validated_pass", lambda *args: probe.attempt(original_pass, *args)
    )
    with transport_tuning(numerics), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with (
            phases if diagnostic else nullcontext(),
            capture if diagnostic else nullcontext(),
            attempts if diagnostic else nullcontext(),
            report_progress(transport_only) if progress else nullcontext(),
            memory_trace.active() if memory_trace is not None else nullcontext(),
        ):
            run = runner._transport_case if transport_only else runner.run_case
            with perf_window(perf_control) if perf_control else nullcontext():
                started = perf_counter()
                result = run(case, record_timing=True, transport_core=core)
                elapsed = perf_counter() - started
    if keep is not None:
        keep.append({k: v for k, v in result.items() if isinstance(v, np.ndarray) and v.size < 1e6})
    arrays = result["segs"] if transport_only else result
    digest_key = "trajectory_digests" if transport_only else "spectrum_digests"
    return {
        "wall_s": elapsed,
        "case_phase_s": {k: v for k, v in result.items() if k.startswith("_t_")},
        digest_key: {k: digest(v) for k, v in arrays.items() if isinstance(v, np.ndarray)},
        "warnings": sorted({str(w.message) for w in caught}),
        **({"diagnostic": probe.record()} if diagnostic else {}),
    }


def attempt(record, key, action):
    try:
        record[key] = action()
    except Exception as exc:
        record["failure"] = dict(
            stage=key,
            type=type(exc).__name__,
            message=str(exc),
            traceback=traceback.format_exception(exc)[-40:],
        )
    return "failure" not in record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=FIXTURES, default="si")
    parser.add_argument("--modes", choices=PHYSICS, nargs="+", default=["production"])
    parser.add_argument("--histories", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warm-only", action="store_true")
    parser.add_argument("--transport-only", action="store_true", help="skip spectrum scoring")
    parser.add_argument(
        "--perf-control",
        nargs=2,
        type=Path,
        metavar=("CONTROL", "ACK"),
        help="gate perf stat via FIFOs during warm CPU transport",
    )
    parser.add_argument(
        "--arm",
        choices=("lockstep", "per-electron", "fp64", "mixed"),
        help="run a single CPU core or GPU precision (default: both)",
    )
    parser.add_argument("--progress", action="store_true", help="log active runner phases")
    parser.add_argument(
        "--schedules",
        nargs="+",
        choices=("auto", "full-history", "continuation"),
        help="interleave these transport schedules as separate arms (default: process default)",
    )
    parser.add_argument(
        "--save-arrays",
        action="store_true",
        help="write spectrum arrays to <out>.arrays.npz; index 0 is the cold first call",
    )
    parser.add_argument(
        "--trace-memory",
        action="store_true",
        help="record per-stage GPU pool peaks and >=256 MiB allocation sites (#1711)",
    )
    parser.add_argument(
        "--diffracted-bytes-per-row",
        type=int,
        help="override the DBR/Kossel per-row device estimate to force electron blocks (#1711)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.trace_memory and BACKEND.name == "cpu":
        parser.error("--trace-memory requires a CuPy backend")
    if args.transport_only and args.save_arrays:
        parser.error("--save-arrays requires spectrum scoring")
    if args.diffracted_bytes_per_row is not None:
        from pyrite.montecarlo.runner import diffracted_brem

        diffracted_brem.DIFFRACTED_DEVICE_BYTES_PER_ROW = args.diffracted_bytes_per_row
    audit = runpy.run_path(str(_AUDIT))
    digest = audit["digest"]
    arms = [
        (core, precision, schedule)
        for core, precision in (
            (("lockstep", None), ("per-electron", None))
            if BACKEND.name == "cpu"
            else (("cuda", "fp64"), ("cuda", "mixed"))
        )
        for schedule in args.schedules or (None,)
        if args.arm is None or args.arm == (precision or core)
    ]
    if not arms:
        parser.error(f"--arm {args.arm} is unavailable on {BACKEND.name}")
    if args.perf_control and (
        BACKEND.name != "cpu"
        or not args.transport_only
        or len(arms) != 1
        or len(args.modes) != 1
        or args.repeats < 1
    ):
        parser.error(
            "--perf-control requires one CPU transport-only arm and at least one warm repeat"
        )
    arrays = {}
    records = []
    report = {
        "fixture": args.fixture,
        "histories": args.histories,
        "seed": 1469,
        "environment": {**audit["environment"](), "backend": BACKEND.name},
        "schedules": args.schedules,
        "progress": args.progress,
        "transport_only": args.transport_only,
        "diffracted_bytes_per_row": args.diffracted_bytes_per_row,
        "perf_scope": "warm CPU transport only" if args.perf_control else None,
        "records": records,
    }

    def save():
        report["process_ru_maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        atomic_write_text(args.out, json.dumps(report, indent=2, default=str) + "\n")
        if args.save_arrays:
            flat = {
                f"{label}/{index}/{name}": value
                for label, samples in arrays.items()
                for index, sample in enumerate(samples)
                for name, value in sample.items()
            }
            np.savez_compressed(args.out.with_suffix(".arrays.npz"), **flat)

    for mode in args.modes:
        active = []
        for core, precision, schedule in arms:
            record = dict(
                mode=mode,
                core=core,
                precision=precision or "fp64",
                schedule=schedule or "default",
                warm=[],
            )
            records.append(record)
            started = perf_counter()
            if attempt(
                record,
                "setup",
                lambda mode=mode, precision=precision, schedule=schedule: request(
                    args.fixture, mode, precision, args.histories, schedule
                ),
            ):
                case, numerics = record.pop("setup")
                record["setup_s"] = perf_counter() - started
                record["case"] = case.to_dict()
                record["tables"] = case_table_markers(case)

                label = f"{mode}/{core}/{record['precision']}/{record['schedule']}"
                kept = arrays.setdefault(label, []) if args.save_arrays else None

                def run(
                    diagnostic=False,
                    *,
                    warm=False,
                    case=case,
                    numerics=numerics,
                    core=core,
                    kept=kept,
                    record=record,
                ):
                    trace = MemoryTrace() if args.trace_memory and not warm else None
                    if trace is not None:
                        record.setdefault("memory_trace", []).append(trace.stages)
                        record.setdefault("large_allocations", []).append(trace.large)
                    return measure(
                        case,
                        numerics,
                        core,
                        digest,
                        diagnostic,
                        None if diagnostic else kept,
                        progress=args.progress,
                        transport_only=args.transport_only,
                        perf_control=args.perf_control if warm else None,
                        memory_trace=trace,
                    )

                if args.progress:
                    print(f"{label} · first call", file=sys.stderr, flush=True)
                save()
                if attempt(record, "first_call", run):
                    active.append((record, run))
            save()
        for index in range(args.repeats):
            for record, run in reversed(active) if index % 2 else active:
                if args.progress and "failure" not in record:
                    print(
                        f"{mode}/{record['core']}/{record['precision']}/{record['schedule']}"
                        f" · warm {index + 1}/{args.repeats}",
                        file=sys.stderr,
                        flush=True,
                    )
                if "failure" not in record and attempt(record, "sample", partial(run, warm=True)):
                    record["warm"].append(record.pop("sample"))
                    if args.progress:
                        seconds = record["warm"][-1]["wall_s"]
                        print(f"Warm sample complete · {seconds:.2f}s", file=sys.stderr, flush=True)
                save()
        if not args.warm_only:
            for record, run in active:
                if "failure" not in record:
                    if args.progress:
                        print(
                            f"{mode}/{record['core']}/{record['precision']}/{record['schedule']}"
                            " · diagnostic",
                            file=sys.stderr,
                            flush=True,
                        )
                    attempt(record, "diagnostic_call", lambda run=run: run(True))
                save()
    if args.perf_control and len(records[0]["warm"]) != args.repeats:
        sys.exit("Incomplete warm transport counter run; see the report.")
    if not any(record["warm"] for record in records):
        sys.exit("All transport arms failed; see the report.")


if __name__ == "__main__":
    main()
