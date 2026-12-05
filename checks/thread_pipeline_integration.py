"""Run matched process and private thread-fed GPU qualification batches.

Use fresh interpreters for each arm/pass, and retain scalar data and scientific
digests. The thread arm uses the experimental public CUDA option by default.
The auto arm omits the option (default ``"auto"``, #1705) and asserts the
resolved executor named by ``--expect-executor``.
``--samples`` includes the first batch, which the report marks separately.
"""

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
import runpy
import sys
from collections.abc import Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread, get_ident
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
# Payload timing and recovery bookkeeping. The spectrum has already passed
# through the runner timing collector before the callback sees it.
_OPERATIONAL_KEYS = frozenset(
    (
        "_t_transport",
        "_t_worker_return",
        "_transport_gpu_oom_retries",
        "_recovery_events",
        "_recovery_path",
        "_t_spectrum",
    )
)


def _digest(value):
    """Hash scientific values in order; ignore private runtime/timing fields."""
    digest = hashlib.sha256()

    def frame(value):
        digest.update(len(value).to_bytes(8, "little"))
        digest.update(value)

    def walk(item):
        if isinstance(item, Mapping):
            keys = sorted((key for key in item if key not in _OPERATIONAL_KEYS), key=repr)
            frame(b"mapping")
            frame(str(len(keys)).encode())
            for key in keys:
                walk(key)
                walk(item[key])
        elif isinstance(item, (list, tuple)):
            frame(b"sequence")
            frame(str(len(item)).encode())
            for element in item:
                walk(element)
        elif isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise TypeError("qualification digest cannot hash object arrays")
            frame(b"ndarray")
            frame(repr((item.shape, item.dtype.descr)).encode())
            # Bound scratch for strided trajectory columns.
            with np.nditer(
                item,
                flags=["external_loop", "buffered", "zerosize_ok"],
                op_flags=["readonly", "contig"],
                order="C",
                buffersize=16384,
            ) as blocks:
                for block in blocks:
                    digest.update(memoryview(block).cast("B"))
        else:
            frame(type(item).__name__.encode())
            frame(repr(item).encode())

    walk(value)
    return digest.hexdigest()


def _process_arm(cases, args, callback, on_payload, on_timing, warm_pool):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import scheduling

    workers = args.workers
    plan = runner.runtime_plan(cases, workers, engine="gpu", gpu_transport_executor="process")
    if (
        plan["engine"] != "gpu-pipeline"
        or plan["effective_workers"] != workers
        or plan["transport_core"] != "per-electron"
        or plan["backend"] != args.backend
    ):
        raise RuntimeError(f"process baseline topology mismatch: {plan}")
    depth = plan["transport_prefetch_depth"]
    if args.match_depth:
        # The process runner refills before scoring, so the scoring payload
        # adds one to its prefetch when unsubmitted cases remain.
        prefetch = args.depth if args.depth == len(cases) else args.depth - 1
        if not workers <= prefetch <= depth:
            raise RuntimeError(
                f"process admission cannot match requested depth {args.depth}: {plan}"
            )
    else:
        prefetch = depth
    original = scheduling._CaseRun._pipeline_spectrum
    peak = 0

    def activity(event):
        nonlocal peak
        count = event["in_flight_case_count"]
        peak = max(peak, count + (event["phase"] == "spectrum"))

    def observe(run, index, payload, learned):
        on_payload(index, run.cases[index], payload)
        return original(run, index, payload, learned)

    with ExitStack() as scope:
        scope.enter_context(patch.object(scheduling._CaseRun, "_pipeline_spectrum", observe))
        if args.match_depth:
            scope.enter_context(
                patch.object(scheduling, "_gpu_pipeline_prefetch", return_value=prefetch)
            )
        if warm_pool is not None:
            scope.enter_context(
                patch.object(futures, "ProcessPoolExecutor", return_value=nullcontext(warm_pool))
            )
        runner.run_cases(
            cases,
            engine="gpu",
            max_workers=workers,
            callback=callback,
            keep_results=False,
            on_timing=on_timing,
            on_activity=activity,
            progress=False,
            gpu_transport_executor="process",
        )
    if args.match_depth and peak != args.depth:
        raise RuntimeError(f"observed {peak} live process payload slots, expected {args.depth}")
    return {**plan, "prefetch": prefetch, "peak_slots": peak}


def _thread_api_arm(cases, args, callback, on_payload, on_timing):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import _thread_pipeline

    complete = _thread_pipeline._ScoringHandoff.complete
    payload_index = iter(range(len(cases)))
    reports = []

    def observe(handoff):
        payload = complete(handoff)
        index = next(payload_index)
        on_payload(index, cases[index], payload)
        return payload

    with patch.object(_thread_pipeline._ScoringHandoff, "complete", observe):
        runner.run_cases(
            cases,
            engine="gpu",
            max_workers=args.workers,
            progress=False,
            callback=callback,
            keep_results=False,
            gpu_transport_executor="thread",
            on_timing=on_timing,
            on_runtime=reports.append,
        )
    (report,) = reports
    if report["executor"] != "thread":
        raise RuntimeError(f"comparison did not use the thread executor: {report}")
    return report


def _auto_arm(cases, args, callback, on_payload, on_timing):
    """Default option: observe whichever route ``"auto"`` resolves to."""
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import _thread_pipeline, scheduling

    complete = _thread_pipeline._ScoringHandoff.complete
    original = scheduling._CaseRun._pipeline_spectrum
    payload_index = iter(range(len(cases)))
    reports = []

    def observe_thread(handoff):
        payload = complete(handoff)
        index = next(payload_index)
        on_payload(index, cases[index], payload)
        return payload

    def observe_process(run, index, payload, learned):
        on_payload(index, run.cases[index], payload)
        return original(run, index, payload, learned)

    with (
        patch.object(_thread_pipeline._ScoringHandoff, "complete", observe_thread),
        patch.object(scheduling._CaseRun, "_pipeline_spectrum", observe_process),
    ):
        runner.run_cases(
            cases,
            engine="gpu",
            max_workers=args.workers,
            progress=False,
            callback=callback,
            keep_results=False,
            on_timing=on_timing,
            on_runtime=reports.append,
        )
    (report,) = reports
    if report.get("requested_executor") != "auto" or report["executor"] != args.expect_executor:
        raise RuntimeError(f"auto resolved unexpectedly: {report}")
    return report


def _thread_arm(cases, args, callback, on_payload, on_timing, should_stop=None, *, task_bytes=None):
    from pyrite.montecarlo.runner._thread_pipeline import (
        ThreadPipelineBudget,
        run_thread_pipeline_qualification,
    )

    if args.scorer_mib is None or (task_bytes is None and args.task_mib is None):
        raise ValueError("thread arm requires --task-mib and --scorer-mib")
    if task_bytes is None:
        task_bytes = args.task_mib << 20
    with ExitStack() as scope:
        if args.evict_tables:
            from pyrite.montecarlo.runner import _thread_pipeline

            prepare = _thread_pipeline.prepare_thread_table_pins

            def prepare_and_evict(cases):
                pins = prepare(cases)
                _evict_transport_tables()
                return pins

            scope.enter_context(
                patch.object(_thread_pipeline, "prepare_thread_table_pins", prepare_and_evict)
            )
        report = run_thread_pipeline_qualification(
            cases,
            workers=args.workers,
            depth=args.depth,
            budget=ThreadPipelineBudget(
                task_bytes,
                args.scorer_mib << 20,
                tuple(args.payload_bytes) if args.payload_bytes else None,
            ),
            callback=callback,
            on_payload=on_payload,
            on_timing=on_timing,
            should_stop=should_stop,
            expected_backend=args.backend,
        )
    return asdict(report)


def _evict_transport_tables():
    """Clear ordinary caches after sealing, before any worker can enter."""
    from pyrite.montecarlo.transport import radiative_moment_transport, shell_transport, stopping
    from pyrite.xsgen.bremslib import tables

    with radiative_moment_transport._cache_lock:
        radiative_moment_transport._cache.clear()
    with shell_transport._table_cache_lock:
        shell_transport._table_cache.clear()
    stopping._CROSSOVER_CACHE.clear()
    tables._prepared.cache_clear()


def _warm_worker(case):
    from pyrite.montecarlo import runner

    runner._transport_case(case)
    return os.getpid()


def _warm_process_pool(scope, case, workers):
    from pyrite.montecarlo.runner import (
        _process_pool_kwargs,
        _transport_worker_initargs,
        _worker_init,
    )
    from pyrite.montecarlo.runner.scheduling import _single_thread_blas

    _single_thread_blas()
    pool = scope.enter_context(
        futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=_transport_worker_initargs(),
            **_process_pool_kwargs(cpu_backend=True),
        )
    )
    seen = set()
    for _ in range(20):
        pending = [pool.submit(_warm_worker, case) for _ in range(workers)]
        seen.update(job.result(timeout=600) for job in pending)
        if len(seen) == workers:
            return pool
    raise RuntimeError(f"only {len(seen)} of {workers} process workers warmed")


class _MemorySampler:
    """Sample aggregate process-tree memory while each batch is running."""

    interval_seconds = 0.05

    def __init__(self, max_cgroup_mib=None):
        self.peak = dict.fromkeys(("rss", "pss", "uss", "cgroup_current"), 0)
        self.stop = Event()
        self.thread = Thread(target=self._run)
        self.error = None
        from pyrite.montecarlo.transport.host_memory import _cgroup_limits

        limits = _cgroup_limits()
        self.cgroup = (
            min(limits, key=lambda row: (row[0], -len(row[1].parts)))[1] if limits else None
        )

        if max_cgroup_mib is not None and (
            not limits or min(limit for limit, _ in limits) > max_cgroup_mib << 20
        ):
            raise RuntimeError("qualification requires an enforced cgroup memory.max within cap")

    def check_events(self):
        if self.before and any(
            self.after["events"].get(event, 0) > self.before["events"].get(event, 0)
            for event in ("max", "oom", "oom_kill", "oom_group_kill")
        ):
            raise RuntimeError("qualification hit the cgroup memory limit")

    def _sample(self):
        root = psutil.Process()
        totals = dict.fromkeys(("rss", "pss", "uss"), 0)
        for process in [root, *root.children(recursive=True)]:
            try:
                info = process.memory_full_info()
            except psutil.NoSuchProcess:
                continue
            for field in totals:
                totals[field] += getattr(info, field)
        if self.cgroup is not None:
            totals["cgroup_current"] = int((self.cgroup / "memory.current").read_text())
        for field, value in totals.items():
            self.peak[field] = max(self.peak[field], value)
        return totals

    def _run(self):
        try:
            while not self.stop.wait(self.interval_seconds):
                self._sample()
        except Exception as error:
            self.error = error

    def _cgroup_record(self):
        if self.cgroup is None:
            return None
        return {
            "limit_bytes": int((self.cgroup / "memory.max").read_text()),
            "current_bytes": int((self.cgroup / "memory.current").read_text()),
            "lifetime_peak_bytes": int((self.cgroup / "memory.peak").read_text()),
            "events": {
                key: int(value)
                for key, value in (
                    line.split()
                    for line in (self.cgroup / "memory.events").read_text().splitlines()
                )
            },
        }

    def __enter__(self):
        self.before = self._cgroup_record()
        self.start_bytes = self._sample()
        self.thread.start()
        return self

    def __exit__(self, kind, *_):
        self.stop.set()
        self.thread.join()
        if kind is None:
            if self.error is not None:
                raise self.error
            self.end_bytes = self._sample()
            self.after = self._cgroup_record()
            self.check_events()

    def report(self):
        return {
            "sample_interval_s": self.interval_seconds,
            "peak_bytes": self.peak,
            "start_bytes": self.start_bytes,
            "end_bytes": self.end_bytes,
            "cgroup_before": self.before,
            "cgroup_after": self.after,
        }


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("process", "process-warm", "thread", "auto"))
    parser.add_argument("--expect-executor", choices=("thread", "process"), default="thread")
    parser.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    parser.add_argument("--material", choices=("hopg", "silicon"), default="hopg")
    parser.add_argument("--histories", type=int, default=64)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--match-depth", action="store_true")
    parser.add_argument(
        "--private-qualification",
        action="store_true",
        help="Use the private route for historical, ROCm, and fault-injection protocols",
    )
    parser.add_argument("--evict-tables", action="store_true")
    parser.add_argument("--trial", choices=("stop", "score-failure", "low-budget"))
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--task-mib", type=int)
    parser.add_argument("--scorer-mib", type=int)
    parser.add_argument("--payload-bytes", type=int, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--max-cgroup-mib", type=int)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or not 2 <= args.workers <= args.depth <= args.cases:
        parser.error("require samples >= 1 and 2 <= workers <= depth <= cases")
    if args.arm != "thread" and args.private_qualification:
        parser.error("--private-qualification requires the thread arm")
    if (
        args.evict_tables
        or args.trial
        or args.task_mib is not None
        or args.scorer_mib is not None
        or args.payload_bytes
    ) and not args.private_qualification:
        parser.error("custom envelope and fault-injection options require --private-qualification")
    if args.arm == "thread" and not args.private_qualification and args.backend != "cuda":
        parser.error("the public thread arm requires --backend cuda")
    if args.trial and (args.samples != 1 or args.reference):
        parser.error("--trial uses one untimed batch without a parity reference")
    return args


def _run_batch(cases, args, warm_pool):
    from pyrite.montecarlo.runner._thread_transport import thread_payload_bytes

    payloads, outputs, timings, handoffs, tables, sizes = {}, {}, [], {}, {}, {}
    nonzero_cxr_off = {}
    transport_spans, scorer_starts, scorer_spans = {}, {}, []
    owner = get_ident()

    def on_payload(index, case, payload):
        assert get_ident() == owner
        seed = str(case["seed"])
        returned = payload["_t_worker_return"]
        handoffs[seed] = perf_counter() - returned
        transport_spans[index] = (returned - payload["_t_transport"], returned)
        sizes[seed] = thread_payload_bytes(payload)
        payloads[seed] = _digest(payload)
        tables[seed] = payload["segs"]["radiative"]["bremslib_tables"]
        scorer_starts[index] = perf_counter()

    def callback(index, case, output):
        if get_ident() != owner or index != len(outputs):
            raise RuntimeError("qualification callback must deliver in order on the coordinator")
        scorer_spans.append((index, scorer_starts[index], perf_counter()))
        seed = str(case["seed"])
        if case.get("cxr_source") == "none":
            if np.any(output["spec"]):
                raise RuntimeError("CXR-off qualification produced a nonzero CXR spectrum")
            nonzero_cxr_off[seed] = {
                component: bool(np.any(output[component]))
                for component in ("brem_wide", "spec_characteristic")
            }
        outputs[seed] = _digest(output)

    with _MemorySampler(args.max_cgroup_mib) as memory:
        start = perf_counter()
        if args.arm in ("process", "process-warm"):
            report = _process_arm(cases, args, callback, on_payload, timings.append, warm_pool)
        else:
            if args.arm == "auto":
                thread_arm = _auto_arm
            else:
                thread_arm = _thread_arm if args.private_qualification else _thread_api_arm
            report = thread_arm(cases, args, callback, on_payload, timings.append)
        if report.get("executor") == "thread":
            if not report["reservations"]["closed"] or report["reservations"]["claimed_bytes"]:
                raise RuntimeError("qualification ended with outstanding host allocations")
            if args.match_depth and report["stats"]["peak_slots"] != args.depth:
                raise RuntimeError("thread admission reduced the matched payload depth")
        wall = perf_counter() - start
    if list(outputs) != list(payloads) or len(outputs) != len(cases):
        raise RuntimeError("qualification did not deliver all cases in order")
    if any(row["gpu_oom_retry_count"] or row.get("backend_fallback_reason") for row in timings):
        raise RuntimeError("qualification must finish without GPU OOM or backend fallback")
    overlaps = sum(
        any(
            worker_index != index and max(start, worker_start) < min(stop, worker_stop)
            for worker_index, (worker_start, worker_stop) in transport_spans.items()
        )
        for index, start, stop in scorer_spans
    )
    return {
        "wall_s": wall,
        "scorer_cases_overlapping_transport": overlaps,
        "payload_digests": payloads,
        "payload_bytes_by_seed": sizes,
        "spectrum_digests": outputs,
        "worker_return_to_payload_hook_s": handoffs,
        "bremslib_tables_by_seed": tables,
        "nonzero_cxr_off_components_by_seed": nonzero_cxr_off,
        "timings": timings,
        "memory": memory.report(),
        "report": report,
    }


class _InjectedScorerFailure(RuntimeError):
    pass


def _run_trial(cases, args):
    from pyrite.montecarlo.runner import _thread_pipeline
    from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError

    original_ledger = _thread_pipeline._pipeline_host_ledger
    ledgers = []
    delivered = []

    def capture(**kwargs):
        ledgers.append(original_ledger(**kwargs))
        return ledgers[-1]

    def callback(index, case, output):
        delivered.append(index)

    from pyrite.montecarlo import runner

    score = runner._spectrum_case

    def fail_after_scoring(*args, **kwargs):
        output = score(*args, **kwargs)
        raise _InjectedScorerFailure(f"failure after joined GPU scoring ({len(output)} fields)")

    if args.trial == "stop":
        report = _thread_arm(cases, args, callback, None, None, lambda: bool(delivered))
        stats = report["stats"]
        if delivered != [0] or stats["submitted"] != 1 or stats["started"] != 1:
            raise RuntimeError(f"unexpected started or delivered work after stop: {report}")
        return report

    expected = _InjectedScorerFailure
    task_bytes = None
    if args.trial == "low-budget":
        task_bytes = 1
        expected = HostMemoryResourceError
    with ExitStack() as scope:
        scope.enter_context(patch.object(_thread_pipeline, "_pipeline_host_ledger", capture))
        if args.trial == "score-failure":
            scope.enter_context(patch.object(runner, "_spectrum_case", fail_after_scoring))
        try:
            _thread_arm(cases, args, callback, None, None, task_bytes=task_bytes)
        except expected as error:
            if isinstance(error, HostMemoryResourceError) and error.required_bytes <= 1:
                raise RuntimeError(
                    "low-budget trial did not exercise a larger allocation"
                ) from error
            failure = str(error)
        else:
            raise RuntimeError(f"qualification trial did not raise {expected.__name__}")

    # Warm-up calibration owns the first ledger and the main feed the second; a
    # refusal during calibration never reaches the injected failure.
    if len(ledgers) != 2 or delivered:
        raise RuntimeError(f"qualification trial did not reach the main feed: {delivered}")
    snapshot = ledgers[-1].snapshot()
    if not snapshot.closed or snapshot.claimed_bytes or snapshot.active_tasks:
        raise RuntimeError(f"qualification trial leaked reservations: {snapshot}")
    return {"error": failure, "reservations": asdict(snapshot)}


def _environment(expected_backend):
    import numba
    from threadpoolctl import threadpool_info

    from pyrite.montecarlo.runner._thread_pipeline import _validate_device

    backend = _validate_device(expected_backend)
    return {
        "source_sha": os.environ.get("CODE_SHA"),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fixture_sha256": hashlib.sha256(
            (ROOT / "checks/streamed_scoring_memory.py").read_bytes()
        ).hexdigest(),
        "python": sys.version,
        "gil": sys._is_gil_enabled(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "cpu_libraries": threadpool_info(),
        "numba": numba.__version__,
        "numba_num_threads": numba.config.NUMBA_NUM_THREADS,
        "cupy": backend.cp.__version__,
        "backend": backend.name,
        "malloc_mmap_threshold": os.environ.get("MALLOC_MMAP_THRESHOLD_"),
        "gpu_device": backend.device.name,
        "gpu_runtime": backend.cp.cuda.runtime.runtimeGetVersion(),
        "gpu_driver": backend.cp.cuda.runtime.driverGetVersion(),
    }


def main():
    from pyrite.montecarlo.runner._thread_admission import validate_thread_pipeline_case

    args = _args()
    build = runpy.run_path(str(ROOT / "checks/streamed_scoring_memory.py"))["_case"]
    cases = [
        build(
            args.material, args.histories, 30.0, 1.0e4, i, point_spot=True, fixed_reflections=True
        )
        for i in range(args.cases)
    ]
    for case in cases:
        validate_thread_pipeline_case(case)
    cxr_source = cases[0].get("cxr_source", "mc")
    fixture = dict(
        beam="point",
        material=args.material,
        cxr_source=cxr_source,
        reflection_families=0 if cxr_source == "none" else 4,
        histories=args.histories,
        cases=args.cases,
        workers=args.workers,
        matched_depth=args.depth if args.match_depth else None,
    )
    reference = json.loads(args.reference.read_text()) if args.reference else None
    environment = _environment(args.backend)
    if reference:
        if reference["fixture"] != fixture:
            raise RuntimeError("qualification reference uses a different fixture")
        for field in (
            "source_sha",
            "driver_sha256",
            "fixture_sha256",
            "backend",
            "gpu_device",
            "gpu_driver",
            "python",
            "numba",
            "cupy",
            "malloc_mmap_threshold",
        ):
            if reference["environment"][field] != environment[field]:
                raise RuntimeError(f"qualification reference differs in environment field {field}")
    result = {"arm": args.arm, "fixture": fixture, "environment": environment, "samples": []}
    if args.trial:
        with _MemorySampler(args.max_cgroup_mib) as memory:
            trial = _run_trial(cases, args)
        result["trial"] = {"kind": args.trial, "report": trial, "memory": memory.report()}
        args.json.write_text(json.dumps(result, indent=2, default=float) + "\n")
        print(f"{args.trial}: passed; report {args.json}", flush=True)
        return
    with ExitStack() as scope:
        warm = None
        if args.arm == "process-warm":
            with _MemorySampler(args.max_cgroup_mib) as memory:
                start = perf_counter()
                warm = _warm_process_pool(scope, dict(cases[0], Ne=64, Ne_brem=64), args.workers)
                result["process_pool_warmup_s"] = perf_counter() - start
            result["process_pool_warmup_memory"] = memory.report()
        for index in range(args.samples):
            sample = _run_batch(cases, args, warm)
            result["samples"].append(dict(first_batch=index == 0, **sample))
            args.json.write_text(json.dumps(result, indent=2, default=float) + "\n")
            expected = reference["samples"][0] if reference else result["samples"][0]
            for field in ("payload_digests", "spectrum_digests"):
                if expected[field] != sample[field]:
                    raise RuntimeError(
                        f"qualification reference differs in {field}; see {args.json}"
                    )
    print(
        f"{args.arm}: {args.samples} matched batches of {len(cases)} cases; report {args.json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
