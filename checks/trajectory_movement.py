"""Measure result-pipe and device trajectory movement on production runner paths (#1688)."""

import argparse
import concurrent.futures
import json
import os
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import wraps
from multiprocessing.connection import Connection
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from checks.streamed_scoring_memory import _case
from checks.thread_pipeline_integration import (
    _digest,
    _environment,
    _MemorySampler,
    _warm_process_pool,
)
from pyrite._util.hashing import file_sha256
from pyrite.montecarlo import runner, trajectories
from pyrite.montecarlo.realization import core_pin_override
from pyrite.montecarlo.runner import artifacts, scheduling, streamed_scoring
from pyrite.montecarlo.spectrum.cxr import _kernels
from pyrite.montecarlo.transport import batching, continuation

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_REFUSALS = {"adaptive-coherent": "adaptive precision does not support coherent emission"}


def _arrays(value, prefix=""):
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _arrays(item, f"{prefix}.{key}" if prefix else key)
    elif hasattr(value, "nbytes"):
        yield prefix, value


def census(rows):
    """Report array views and object aliases without downloading device rows."""
    primary = trajectories.row_fields()
    names = {}
    columns = {}
    for name, array in _arrays(rows):
        if not hasattr(array, "nbytes"):
            continue
        first = names.setdefault(id(array), name)
        columns[name] = {
            "shape": array.shape,
            "dtype": str(array.dtype),
            "bytes": int(array.nbytes),
            "location": "host" if isinstance(array, np.ndarray) else "device",
            "row_field": name in primary,
            "alias_of": None if first == name else first,
        }
    return columns


def _row_bytes(columns):
    """Bytes per row over enabled columns; disabled columns have zero rows."""
    return sum(int(np.prod(col.shape[1:])) * col.dtype.itemsize for col in columns if col.shape[0])


class Movement:
    """Collect timestamps and successful transport-boundary byte counts."""

    def __init__(self, cp, nvtx):
        self.cp = cp
        self.nvtx = nvtx
        self.events = []

    @contextmanager
    def span(self, name, **fields):
        start = perf_counter_ns()
        if self.nvtx:
            self.cp.cuda.nvtx.RangePush(f"census.{name}")
        try:
            yield
        finally:
            if self.nvtx:
                self.cp.cuda.nvtx.RangePop()
            self.events.append(dict(name=name, start_ns=start, end_ns=perf_counter_ns(), **fields))

    def rows(self, name, rows):
        self.events.append(dict(name=name, time_ns=perf_counter_ns(), columns=census(rows)))
        if self.cp is not None:
            self.pool(f"{name}.pool")

    def pool(self, name):
        pool = self.cp.get_default_memory_pool()
        self.events.append(
            dict(
                name=name,
                time_ns=perf_counter_ns(),
                device_pool_live=pool.used_bytes(),
                device_pool_reserved=pool.total_bytes(),
                pinned_pool_free_blocks=self.cp.get_default_pinned_memory_pool().n_free_blocks(),
            )
        )

    def pipe(self, scope, pool):
        reader = pool._result_queue._reader
        receive = Connection._recv
        message = Connection.recv
        reads = []

        @wraps(receive)
        def counted(connection, size, *args, **kwargs):
            if connection is not reader:
                return receive(connection, size, *args, **kwargs)
            start_ns = perf_counter_ns()
            buffer = receive(connection, size, *args, **kwargs)
            reads.append(
                dict(
                    name="result_pipe_read",
                    start_ns=start_ns,
                    end_ns=perf_counter_ns(),
                    bytes=buffer.tell(),
                    requested=size,
                )
            )
            return buffer

        @wraps(message)
        def decoded(connection):
            if connection is not reader:
                return message(connection)
            reads.clear()
            item = message(connection)
            decoded_ns = perf_counter_ns()
            self.events.extend(reads)
            payload = getattr(item, "result", None)
            if isinstance(payload, Mapping) and reads:
                self.events.append(
                    dict(
                        name="result_decoded",
                        worker_return=payload.get("_t_worker_return"),
                        wire_bytes=sum(read["bytes"] for read in reads),
                        time_ns=decoded_ns,
                        decode_after_last_read_ns=decoded_ns - reads[-1]["end_ns"],
                    )
                )
            return item

        scope.enter_context(patch.object(Connection, "_recv", counted))
        scope.enter_context(patch.object(Connection, "recv", decoded))

    def hooks(self, scope, pool):
        if pool is not None:
            self.pipe(scope, pool)
        score_process = scheduling._CaseRun._pipeline_spectrum
        score_block = streamed_scoring.BlockSpectrumScorer.add
        join = continuation.join_rounds
        stage = _kernels._RowStager.__call__
        upload = _kernels._RowStager._upload
        scope.enter_context(
            patch.object(_kernels._RowStager, "__call__", stage_row_hook(self, stage))
        )
        scope.enter_context(
            patch.object(_kernels._RowStager, "_upload", pin_copy_hook(self, upload))
        )
        self.transport_hooks(scope)

        def process(run, index, payload, learned):
            case = run.cases[index]
            self.rows(f"process.rows.{index}", payload["segs"])
            with self.span(
                f"process.score.{index}",
                seed=case["seed"],
                worker_return=payload.get("_t_worker_return"),
            ):
                return score_process(run, index, payload, learned)

        def block(scorer, rows, *args, **kwargs):
            self.rows("block.rows", rows)
            with self.span("block.score"):
                return score_block(scorer, rows, *args, **kwargs)

        def compact(xp, runs, retained, columns, nseg, targets=None, stats=None):
            # One logical destination write per ordered row. The CUDA trace
            # measures DMA separately; this is not a DRAM traffic count.
            written = nseg * _row_bytes(columns)
            with self.span("continuation.join", rows=nseg, destination_bytes=written):
                joined = join(xp, runs, retained, columns, nseg, targets, stats)
            if stats:
                self.events.append(dict(name="continuation.join.stats", **stats))
            return joined

        scope.enter_context(patch.object(scheduling._CaseRun, "_pipeline_spectrum", process))
        scope.enter_context(patch.object(streamed_scoring.BlockSpectrumScorer, "add", block))
        scope.enter_context(patch.object(continuation, "join_rounds", compact))

    def transport_hooks(self, scope):
        scatter = continuation._scatter_host
        append = continuation._Retained.append
        round_buffers = continuation._round_buffers
        compact = batching._download_compacted_batch
        batch_vectors = batching._batch_status_vectors

        def scattered(chunks, rows_total, retained, targets, nseg):
            # Host-retained (unstaged or spilled) rounds bypass join_rounds.
            written = nseg * _row_bytes([target[:nseg] for target in targets])
            with self.span("continuation.scatter_host", rows=nseg, destination_bytes=written):
                return scatter(chunks, rows_total, retained, targets, nseg)

        def gathered(retained, columns, lanes=0):
            written = sum(int(array.nbytes) for array in columns)
            with self.span("continuation.gathered", row_write_bytes=written, lanes=lanes):
                result = append(retained, columns, lanes)
            if retained.xp is self.cp:
                self.pool("continuation.retained.pool")
            return result

        def scratch(*args):
            rows, count, exit_code = round_buffers(*args)
            self.events.append(
                dict(
                    name="continuation.scratch",
                    reserved_row_bytes=sum(int(array.nbytes) for array in rows),
                    initialized_status_bytes=int(count.nbytes + exit_code.nbytes),
                )
            )
            return rows, count, exit_code

        def compact_batch(xp, out, slots, keep, nseg, total, to_host):
            sizes = (
                slot.dtype.itemsize * int(np.prod(slot.shape[2:]))
                for slot in slots
                if slot is not None
            )
            written = total * sum(sizes)
            with self.span("batch.compact", row_write_bytes=written, destination_bytes=written):
                return compact(xp, out, slots, keep, nseg, total, to_host)

        def status(*args):
            count, exit_code = batch_vectors(*args)
            self.events.append(
                dict(
                    name="batch.status",
                    initialized_status_bytes=int(count.nbytes + exit_code.nbytes),
                )
            )
            return count, exit_code

        scope.enter_context(patch.object(continuation, "_scatter_host", scattered))
        scope.enter_context(patch.object(continuation._Retained, "append", gathered))
        scope.enter_context(patch.object(continuation, "_round_buffers", scratch))
        scope.enter_context(patch.object(batching, "_download_compacted_batch", compact_batch))
        scope.enter_context(patch.object(batching, "_batch_status_vectors", status))


def stage_row_hook(audit, stage):
    def observed(stager, source):
        location = "host" if isinstance(source, np.ndarray) else "device"
        with audit.span("scorer.stage", input_bytes=int(source.nbytes), source=location):
            dest = stage(stager, source)
        audit.events.append(
            dict(
                name="scorer.stage.result",
                time_ns=perf_counter_ns(),
                dtype=str(dest.dtype),
                shape=dest.shape,
                bytes=int(dest.nbytes),
                reused=dest is source,
            )
        )
        return dest

    return observed


def pin_copy_hook(audit, upload):
    def observed(stager, source, dest, cast):
        with audit.span("scorer.pinned_ring", host_copy_bytes=int(source.nbytes)):
            return upload(stager, source, dest, cast)

    return observed


def run_arm(arm, cases, options, pool, cp, repeat, audit=None):
    core = "cuda" if cp is not None else "per-electron"
    # One capture per sample, so every recorded checksum keeps its file.
    capture_path = options.output.with_name(f"{options.output.stem}-{arm}-{repeat + 1}.h5")
    error = None
    fields = {}
    span = audit.span if audit else lambda *_args, **_kwargs: nullcontext()
    if audit and cp is not None:
        audit.pool("pool.before")
    if cp is not None:
        cp.cuda.Device().synchronize()
    with ExitStack() as scope:
        memory = scope.enter_context(_MemorySampler()) if audit and not audit.nvtx else None
        if audit:
            audit.hooks(scope, pool if arm == "process" else None)
        start = perf_counter_ns()
        try:
            pinned_core = (
                core if arm in {"host", "resident", "streamed", "export"} else "per-electron"
            )
            with span(arm), core_pin_override(pinned_core):
                output = execute(arm, cases, options, pool, core, span, audit, capture_path)
                if cp is not None:
                    cp.cuda.Device().synchronize()
        except ValueError as exc:
            refusal = EXPECTED_REFUSALS.get(arm)
            if refusal is None or refusal not in str(exc):
                raise
            output = None
            error = f"{type(exc).__name__}: {exc}"
        wall = perf_counter_ns() - start
    if audit and cp is not None:
        audit.pool("pool.after")
    if memory is not None:
        fields["host_memory"] = memory.report()
    if audit and output:
        arrays_path = options.output.with_name(f"{options.output.stem}-{arm}-spectra.npz")
        np.savez(
            arrays_path,
            **{
                f"{index}.{key}": value
                for index, item in enumerate(output)
                for key, value in spectra(item).items()
            },
        )
        fields["spectra_artifact"] = dict(path=arrays_path.name, sha256=file_sha256(arrays_path))
    if capture_path.exists():
        fields["artifact"] = dict(
            path=capture_path.name,
            bytes=capture_path.stat().st_size,
            sha256=file_sha256(capture_path),
        )
    return dict(
        arm=arm,
        wall_ns=wall,
        error=error,
        spectrum_digests=[_digest(spectra(item)) for item in output] if output else None,
        events=audit.events if audit else None,
        **fields,
    )


def spectra(result):
    return {
        key: value
        for key, value in result.items()
        if key.startswith(("spec", "brem")) and isinstance(value, np.ndarray)
    }


def require_process_plan(cases, workers):
    """Check process-feeder admission outside the timed region."""
    plan = runner.runtime_plan(cases, workers, engine="gpu", gpu_transport_executor="process")
    if (
        plan["engine"] != "gpu-pipeline"
        or plan["effective_workers"] != workers
        or plan["transport_core"] != "per-electron"
    ):
        raise RuntimeError(f"process GPU feeding was not admitted: {plan}")


def execute(arm, cases, options, pool, core, span, audit, capture_path):
    case = cases[0]
    if arm == "process":
        result = []
        with patch.object(
            concurrent.futures, "ProcessPoolExecutor", return_value=nullcontext(pool)
        ):
            runner.run_cases(
                cases,
                max_workers=options.workers,
                engine="gpu",
                gpu_transport_executor="process",
                progress=False,
                keep_results=False,
                callback=lambda _i, _c, out: result.append(spectra(out)),
                on_timing=(lambda _metrics: None) if audit else None,
            )
        return result
    if arm == "thread":
        from pyrite.montecarlo.runner._thread_pipeline import (
            ThreadPipelineBudget,
            run_thread_pipeline_qualification,
        )

        result = []

        def on_payload(index, _case, payload):
            audit.rows(f"thread.rows.{index}", payload["segs"])

        run_thread_pipeline_qualification(
            cases,
            workers=options.workers,
            depth=options.cases,
            budget=ThreadPipelineBudget(1536 << 20, 2048 << 20),
            expected_backend=options.backend,
            callback=lambda _i, _c, out: result.append(spectra(out)),
            on_payload=on_payload if audit else None,
        )
        return result
    if arm == "weighted":
        from pyrite._cone_splitting import ConeSplitting

        case = replace(
            case,
            cone_split=ConeSplitting(
                cone_factor=1.0, min_energy_fraction=0.0, target_weight=0.05
            ).to_dict(),
        )
        core = "per-electron"
    if arm == "adaptive-coherent":
        from pyrite._precision import Precision

        case = replace(
            case,
            coherent_emission=True,
            adaptive_precision=Precision(target_rse=0.2, max_histories=options.histories).to_dict(),
        )
    if arm in {"streamed", "adaptive-coherent"}:
        return [streamed_scoring.run_case_streamed(case, options.block, transport_core=core)]
    if arm == "export":
        capture = trajectories.TrajectoryCapture(
            str(options.output.parent / "capture"), overwrite=True
        )
        with span("export.transport_write"):
            payload = runner._transport_case(
                case,
                transport_core=core,
                keep_segments_on_device=core == "cuda",
                trajectory_capture=capture,
            )
        generated = Path(capture.root) / trajectories.artifact_relpath(case)
        generated.replace(capture_path)
        if audit:
            audit.rows("export.live_rows", payload["segs"])
        require_residency(payload, device=core == "cuda")
        with span("export.live_score"):
            live = runner._spectrum_case(case, payload)
        del payload
        with span("export.load"):
            artifact = trajectories.read_trajectory_artifact(capture_path)
        if audit:
            audit.rows("export.read_rows", artifact.transport)
        with span("export.replay"):
            replay = artifacts.spectrum_from_artifact(artifact, case)
        del artifact
        with span("export.stream_replay"):
            streamed = artifacts.stream_spectrum_from_artifact(capture_path, case)
        return [live, replay, streamed]
    with span("fixed.transport"):
        payload = runner._transport_case(
            case, transport_core=core, keep_segments_on_device=arm == "resident"
        )
    require_residency(payload, device=arm == "resident")
    if audit:
        audit.rows("fixed.rows", payload["segs"])
    with span("fixed.score"):
        return [runner._spectrum_case(case, payload)]


def require_residency(payload, *, device):
    actual = trajectories.is_device_array(payload["segs"]["L_ang"])
    if actual != device:
        recovery = {key: value for key, value in payload.items() if "recovery" in key}
        raise RuntimeError(f"row residency differed from request ({device=}): {recovery}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "rocm"), required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=(
            "process",
            "thread",
            "host",
            "resident",
            "streamed",
            "adaptive-coherent",
            "weighted",
            "export",
        ),
        required=True,
    )
    parser.add_argument("--histories", type=int, required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.histories, args.block, args.cases, args.workers) < 1 or args.repeats < 0:
        parser.error("require positive sizes and nonnegative repeats")
    if args.nvtx and (not args.audit or args.backend != "cuda"):
        parser.error("NVTX requires a CUDA audit")
    if args.backend == "cpu" and {"process", "thread", "resident"}.intersection(args.arms):
        parser.error("process feeding and resident transport require a device")

    cp = None
    provenance = {"backend": args.backend, "source_sha": os.getenv("CODE_SHA")}
    if args.backend != "cpu":
        provenance.update(_environment(args.backend))
        from pyrite._backend import BACKEND

        cp = BACKEND.xp
    provenance.update(
        # After _environment, which hashes its own module as the driver.
        driver_sha256=file_sha256(Path(__file__)),
        lock_sha256=file_sha256(ROOT / "pixi.lock"),
        node=os.uname().nodename,
        catalog=os.getenv("PYRITE_CATALOG"),
        precision=os.getenv("PYRITE_FP64"),
        math=os.getenv("PYRITE_MATH"),
        slurm_job=os.getenv("SLURM_JOB_ID"),
    )
    cases = [
        _case("hopg", args.histories, 30, 1e4, i, point_spot=True, fixed_reflections=True)
        for i in range(args.cases)
    ]
    report = dict(args=vars(args), provenance=provenance, samples=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        pool = None
        if "process" in args.arms:
            # Workers cannot see core_pin_override; they inherit this at launch.
            os.environ["PYRITE_MC_TRANSPORT_CORE"] = "per-electron"
            require_process_plan(cases, args.workers)
            pool_start = perf_counter_ns()
            pool = _warm_process_pool(scope, dict(cases[0], Ne=64, Ne_brem=64), args.workers)
            report["pool_setup_ns"] = perf_counter_ns() - pool_start
        for repeat in range(-1, args.repeats + int(args.audit)):
            diagnostic = args.audit and repeat == args.repeats
            arms = args.arms if repeat % 2 else reversed(args.arms)
            for arm in arms:
                audit = Movement(cp, args.nvtx) if diagnostic else None
                sample = run_arm(arm, cases, args, pool, cp, repeat, audit)
                sample.update(repeat=repeat, cold=repeat == -1, diagnostic=diagnostic)
                report["samples"].append(sample)
                scratch = args.output.with_suffix(".tmp")
                scratch.write_text(json.dumps(report, indent=2, default=str) + "\n")
                scratch.replace(args.output)
                print(arm, repeat, sample["wall_ns"] / 1e9, sample["error"], flush=True)


if __name__ == "__main__":
    main()
