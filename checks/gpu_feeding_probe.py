"""Attribute ordered waits and stop-budget overlap on the real GPU feeders."""

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
import runpy
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from itertools import accumulate
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns, sleep
from unittest.mock import patch

from checks.thread_pipeline_integration import (
    _digest,
    _environment,
    _MemorySampler,
    _warm_process_pool,
)

ROOT = Path(__file__).resolve().parents[1]


def _transport(worker, case, args, kwargs, delay):
    from pyrite.montecarlo.runner._thread_transport import thread_payload_bytes

    start = perf_counter_ns()
    if delay:
        sleep(delay)
    payload = worker(case, *args, **kwargs)
    return payload, start, perf_counter_ns(), thread_payload_bytes(payload)


class _ProcessResult:
    def __init__(self, future, events, index):
        self.future = future
        self.events = events
        self.index = index

    def result(self):
        self.events(self.index, "wait")
        payload, start, end, size = self.future.result()
        self.events(self.index, "bytes", size)
        self.events(self.index, "consume")
        self.events(self.index, "start", start)
        self.events(self.index, "worker_end", end)
        return payload


class Trace:
    def __init__(self, cp, nvtx, delay):
        self.cp = cp
        self.nvtx = nvtx
        self.delay = delay
        self.events = defaultdict(dict)
        self.admission = []
        self.pool_times = {}

    def event(self, index, name, timestamp=None):
        self.events[index][name] = perf_counter_ns() if timestamp is None else timestamp

    @contextmanager
    def span(self, name):
        if self.nvtx:
            self.cp.cuda.nvtx.RangePush(name)
        try:
            yield
        finally:
            if self.nvtx:
                self.cp.cuda.nvtx.RangePop()

    def anchor(self):
        if self.nvtx:
            with self.span(f"feed.clock.{perf_counter_ns()}"):
                pass

    def score(self, index, call):
        self.event(index, "score_start")
        try:
            with self.span(f"feed.score.{index}"):
                return call()
        finally:
            self.event(index, "score_end")

    def process(self, scope):
        from pyrite.montecarlo.runner import scheduling

        spectrum = scheduling._CaseRun._pipeline_spectrum

        def submit(run, executor, index):
            case = run.cases[index]
            self.event(index, "submit")
            future = executor.submit(
                _transport,
                scheduling._pool_worker(case, transport=True),
                case,
                run.timing_args,
                run.capture_kw,
                self.delay if index == 0 else 0,
            )

            def ready(done):
                if not done.cancelled() and done.exception() is None:
                    self.event(index, "ready")

            future.add_done_callback(ready)
            return _ProcessResult(future, self.event, index)

        def score(run, index, payload, learned):
            return self.score(index, lambda: spectrum(run, index, payload, learned))

        scope.enter_context(patch.object(scheduling._CaseRun, "_submit_transport", submit))
        scope.enter_context(patch.object(scheduling._CaseRun, "_pipeline_spectrum", score))

    def thread(self, scope, *, ranges=False):
        from pyrite.montecarlo.runner import _thread_feed
        from pyrite.montecarlo.runner._thread_transport import thread_payload_bytes

        feed = _thread_feed._ThreadFeed
        run_slot = _thread_feed._Slot.run
        consume = feed.consume
        score_slot = feed.score_slot
        reserve = _thread_feed.HostReservationLedger.reserve

        def run(slot, gate, task):
            def timed_task():
                self.event(slot.index, "start")
                if slot.index == 0 and self.delay:
                    sleep(self.delay)
                handoff = task()
                self.event(slot.index, "worker_end")
                if ranges:
                    rows, size = handoff
                else:
                    rows = handoff.pending._payload["segs"]
                    size = thread_payload_bytes(handoff.pending._payload)
                self.event(slot.index, "bytes", size)
                self.event(slot.index, "rows", int(rows["L_ang"].size))
                return handoff

            try:
                return run_slot(slot, gate, timed_task)
            finally:
                if slot.started and slot.error is None:
                    self.event(slot.index, "ready")

        wait_start = None

        def take(pipeline, slot):
            self.event(slot.index, "wait", wait_start)
            return consume(pipeline, slot)

        def score(pipeline, slot):
            self.event(slot.index, "consume")
            return self.score(slot.index, lambda: score_slot(pipeline, slot))

        def admit(ledger, size, label):
            index = int(label.rsplit(" ", 1)[-1])
            start = perf_counter_ns()
            try:
                reservation = reserve(ledger, size, label)
            except _thread_feed.HostMemoryResourceError:
                self.admission.append([index, start, perf_counter_ns()])
                raise
            self.event(index, "submit")
            return reservation

        scope.enter_context(patch.object(_thread_feed._Slot, "run", run))
        scope.enter_context(patch.object(feed, "consume", take))
        scope.enter_context(patch.object(feed, "score_slot", score))
        scope.enter_context(patch.object(_thread_feed.HostReservationLedger, "reserve", admit))
        if ranges:
            # Eager selection waits before consume() knows the winning slot.
            def wait_ready(*args, **kwargs):
                nonlocal wait_start
                wait_start = perf_counter_ns()
                return futures.wait(*args, **kwargs)

            times = self.pool_times

            class TimedPool(futures.ThreadPoolExecutor):
                def __init__(self, *args, **kwargs):
                    times["created"] = perf_counter_ns()
                    super().__init__(*args, **kwargs)

                def shutdown(self, *args, **kwargs):
                    start = perf_counter_ns()
                    super().shutdown(*args, **kwargs)
                    times["shutdown_ns"] = perf_counter_ns() - start

            scope.enter_context(patch.object(_thread_feed, "wait", wait_ready))
            scope.enter_context(patch.object(_thread_feed, "ThreadPoolExecutor", TimedPool))

    def range_metrics(self):
        """Host-side delays. First start includes admission and task preparation."""
        metrics = _wait_attribution(self.events)
        metrics["coordinator_wait_ns"] = sum(metrics.pop("wait_ns").values())
        starts = [e["start"] for e in self.events.values() if "start" in e]
        if starts and "created" in self.pool_times:
            metrics["pool_to_first_worker_ns"] = min(starts) - self.pool_times["created"]
            metrics["pool_shutdown_ns"] = self.pool_times.get("shutdown_ns")
        return metrics


def _wait_attribution(events):
    """Partition scorer-head waits by readiness and running producer state."""
    elapsed = defaultdict(int)
    peak_ready = 0
    peak_resident = 0
    for index, head in events.items():
        if "consume" not in head:
            continue
        wait, consume = head["wait"], head["consume"]
        order_start = max(wait, min(consume, head.get("ready", consume)))
        elapsed["head_wakeup"] += consume - order_start
        for start, end in zip(
            edges := sorted(
                {
                    wait,
                    max(wait, order_start),
                    *(
                        row[key]
                        for row in events.values()
                        for key in ("ready", "consume", "start", "worker_end")
                        if key in row and wait < row[key] < order_start
                    ),
                }
            ),
            edges[1:],
            strict=False,
        ):
            ready = [
                row
                for other, row in events.items()
                if other > index and row.get("ready", end) <= start < row.get("consume", end)
            ]
            if ready:
                elapsed["later_ready"] += end - start
            elif any(
                row.get("start", end) <= start < row.get("worker_end", end)
                for row in events.values()
            ):
                elapsed["producer_running"] += end - start
            else:
                elapsed["no_ready_no_running"] += end - start
    for time in (row["ready"] for row in events.values() if "ready" in row):
        ready = [
            row
            for row in events.values()
            if row.get("ready", time + 1) <= time < row.get("consume", time + 1)
        ]
        peak_ready = max(peak_ready, len(ready))
        peak_resident = max(peak_resident, sum(row.get("bytes", 0) for row in ready))
    overlap = 0
    worker_intervals = [
        (row["start"], row["worker_end"]) for row in events.values() if "worker_end" in row
    ]
    for row in events.values():
        if "score_end" not in row:
            continue
        begin, end = row["score_start"], row["score_end"]
        intervals = sorted((max(begin, a), min(end, b)) for a, b in worker_intervals)
        covered = begin
        for a, b in intervals:
            if b > max(a, covered):
                overlap += b - max(a, covered)
                covered = b
    return {
        "wait_ns": dict(elapsed),
        "peak_ready": peak_ready,
        "peak_ready_bytes": peak_resident,
        "scorer_transport_overlap_ns": overlap,
    }


def _spectrum_totals(output):
    import numpy as np

    return {
        key: float(np.sum(output[key], dtype=np.float64))
        for key in ("spec", "brem_wide", "spec_characteristic")
    }


def _spectrum_bins(output):
    import numpy as np

    return {
        key: np.asarray(output[key], dtype=np.float64).tolist()
        for key in ("spec", "brem_wide", "spec_characteristic")
    }


def _observe_payloads(scope, digests, route):
    from pyrite.montecarlo.runner import _thread_pipeline, scheduling

    if route == "process":
        spectrum = scheduling._CaseRun._pipeline_spectrum

        def observe(run, index, payload, learned):
            digests.append(_digest(payload))
            return spectrum(run, index, payload, learned)

        scope.enter_context(patch.object(scheduling._CaseRun, "_pipeline_spectrum", observe))
    else:
        complete = _thread_pipeline._ScoringHandoff.complete

        def observe(handoff):
            payload = complete(handoff)
            digests.append(_digest(payload))
            return payload

        scope.enter_context(patch.object(_thread_pipeline._ScoringHandoff, "complete", observe))


def _run(cases, args, arm, warm_pool, cp, deadline=None, *, cold=False, prefetch_depth=None):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import _thread_pipeline

    trace = Trace(cp, args.nvtx, args.delay) if args.trace else None
    outcomes = []
    payload_digests = []
    spectrum_totals = []
    spectrum_bins = []
    timings = []
    publications = []
    delivered = []
    reports = []
    first_stop = None
    start = perf_counter_ns()
    expiry = None if deadline is None else start + int(deadline * 1e9)

    def stop():
        nonlocal first_stop
        now = perf_counter_ns()
        expired = expiry is not None and now >= expiry
        if expired and first_stop is None:
            first_stop = now
        return expired

    def callback(index, case, output):
        publications.append(perf_counter_ns())
        delivered.append(index)
        # Digest verification has its own pass so hash work cannot change stop positions.
        if arm.startswith("verify"):
            outcomes.append(_digest(output))
            if args.production_screen:
                spectrum_totals.append(_spectrum_totals(output))
            if args.production_screen and arm == "verify":
                spectrum_bins.append(_spectrum_bins(output))

    if prefetch_depth is None:
        prefetch_depth = 10 if args.width_screen and args.route == "private" else args.workers + 2
    options = dict(
        workers=args.workers,
        depth=prefetch_depth,
        callback=callback,
        should_stop=None if arm == "open" else stop,
    )
    if arm == "verify":
        options["should_stop"] = None
    error = None
    try:
        with ExitStack() as scope:
            if args.production_screen and arm.startswith("verify"):
                _observe_payloads(scope, payload_digests, args.route)
            if trace is not None:
                if args.route == "process":
                    trace.process(scope)
                else:
                    feed = _thread_pipeline.run_thread_feed

                    def observe_feed(ledger, task_bytes, **options):
                        if len(task_bytes) == 1:
                            return feed(ledger, task_bytes, **options)
                        with ExitStack() as patches:
                            trace.thread(patches)
                            return feed(ledger, task_bytes, **options)

                    scope.enter_context(
                        patch.object(_thread_pipeline, "run_thread_feed", observe_feed)
                    )
                trace.anchor()
                scope.enter_context(trace.span(f"feed.batch.{arm}"))
            if args.route == "process":
                plan = runner.runtime_plan(
                    cases, args.workers, engine="gpu", gpu_transport_executor="process"
                )
                if plan["engine"] != "gpu-pipeline" or plan["effective_workers"] != args.workers:
                    raise RuntimeError(f"process topology refused: {plan}")
                reports.append(plan)
            cp.cuda.Device().synchronize()
            start = perf_counter_ns()
            expiry = None if deadline is None else start + int(deadline * 1e9)
            if args.route == "private":
                if args.production_screen:
                    # Validate the current public fixture/device/runtime and host
                    # policy before trying the wider, private topology.
                    _thread_pipeline.admit_cuda_thread_pipeline(cases, 4, engine="gpu")
                    _thread_pipeline.validate_thread_runtime(args.workers)
                budget = _thread_pipeline.ThreadPipelineBudget(
                    1536 << 20,
                    2048 << 20,
                    (77_489_575, 157_197_275) if args.width_screen else None,
                )
                reports.append(
                    _thread_pipeline.run_thread_pipeline_qualification(
                        cases,
                        **options,
                        expected_backend=args.backend,
                        budget=_thread_pipeline._CUDA_BUDGET if args.production_screen else budget,
                        require_host_policy=args.production_screen,
                        on_timing=timings.append if arm.startswith("verify") else None,
                    )
                )
            else:
                if warm_pool is not None and not cold:
                    scope.enter_context(
                        patch.object(
                            futures, "ProcessPoolExecutor", return_value=nullcontext(warm_pool)
                        )
                    )
                runner.run_cases(
                    cases,
                    max_workers=args.workers,
                    engine="gpu",
                    progress=False,
                    keep_results=False,
                    on_runtime=reports.append,
                    gpu_transport_executor="thread" if args.route == "public" else "process",
                    callback=callback,
                    on_timing=timings.append if arm.startswith("verify") else None,
                    should_stop=options["should_stop"],
                )
            cp.cuda.Device().synchronize()
    except Exception as exc:
        import traceback

        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    end = perf_counter_ns()
    if error is None and args.route != "private":
        topology = {report.get("effective_workers") for report in reports}
        if topology and topology != {args.workers}:
            error = f"worker topology mismatch: requested {args.workers}, effective {topology}"
    full_batch = (args.width_screen or args.production_screen) and arm in ("open", "verify")
    if full_batch and error is None and len(delivered) != len(cases):
        error = f"incomplete delivery: {len(delivered)}/{len(cases)}"
    if args.production_screen and error is None:
        if args.route == "private":
            reservations = reports[0].reservations
        elif args.route == "public":
            reservations = argparse.Namespace(**reports[0]["reservations"])
        else:
            reservations = None
        if reservations is not None and (not reservations.closed or reservations.claimed_bytes):
            error = "thread reservation ledger did not close"
        if any(row["gpu_oom_retry_count"] or row.get("backend_fallback_reason") for row in timings):
            error = "GPU OOM retry or backend fallback"
    if delivered != list(range(len(delivered))):
        raise RuntimeError(f"out-of-order delivery: {delivered}")
    result = dict(
        arm=arm,
        cold=cold,
        deadline_s=deadline,
        wall_ns=end - start,
        start_ns=start,
        first_stop_ns=first_stop,
        expiry_ns=expiry,
        delivered=delivered,
        published_ns=publications,
        error=error,
        reports=reports,
        digests=outcomes,
        payload_digests=payload_digests,
        spectrum_totals=spectrum_totals,
        spectrum_bins=spectrum_bins,
        timings=timings,
    )
    if trace is not None:
        result.update(events=dict(trace.events), admission_refusals=trace.admission)
        if not error:
            result.update(_wait_attribution(trace.events))
    return result


def _contrast(cases, args, cp, record):
    """Compare CPU case feeding with serial and overlapped resident CUDA blocks."""
    from pyrite.montecarlo.realization import core_pin_override
    from pyrite.montecarlo.runner import block_transport, stream_overlap
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    def streamed(arm, cold, *, profile=False, verify=False):
        enabled = arm == "cuda-overlap"
        core = "per-electron" if arm == "cpu-block-serial" else "cuda"
        phase_ns = defaultdict(list)
        stream_blocks = block_transport._stream_electron_blocks
        outcomes = []
        spectrum_totals = []
        spectrum_bins = []
        remaining_blocks = []
        original = stream_overlap.stream_overlapped

        def observe(*args, **kwargs):
            remaining = original(*args, **kwargs)
            remaining_blocks.append(len(remaining))
            return remaining

        def traced_blocks(
            simulate, histories, block, consume, replay, on_block, should_stop, *, lockstep=False
        ):
            def timed(phase, func):
                def call(*args):
                    cp.cuda.Device().synchronize()
                    start = perf_counter_ns()
                    result = func(*args)
                    cp.cuda.Device().synchronize()
                    phase_ns[phase].append(perf_counter_ns() - start)
                    return result

                return call

            return stream_blocks(
                timed("transport", simulate),
                histories,
                block,
                timed("score", consume),
                timed("transport_replay", replay) if replay is not None else None,
                on_block,
                should_stop,
                lockstep=lockstep,
            )

        error = None
        cp.cuda.Device().synchronize()
        start = perf_counter_ns()
        try:
            with (
                core_pin_override(core),
                patch.dict(os.environ, {"PYRITE_STREAM_OVERLAP": str(int(enabled))}),
                patch.object(stream_overlap, "stream_overlapped", observe),
                patch.object(block_transport, "_stream_electron_blocks", traced_blocks)
                if profile
                else nullcontext(),
            ):
                for case in cases:
                    output = run_case_streamed(case, args.contrast_block, transport_core=core)
                    outcomes.append(int(output["n_segments"]))
                    if verify:
                        spectrum_totals.append(_spectrum_totals(output))
                        spectrum_bins.append(_spectrum_bins(output))
            cp.cuda.Device().synchronize()
            if enabled and remaining_blocks != [0] * len(cases):
                raise RuntimeError(f"GPU overlap did not cover all cases: {remaining_blocks}")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return {
            "arm": arm,
            "cold": cold,
            "wall_ns": perf_counter_ns() - start,
            "delivered": list(range(len(outcomes))),
            "error": error,
            "row_counts": outcomes,
            "serial_fallback_blocks": remaining_blocks,
            "phase_ns": dict(phase_ns),
            "profile": profile,
            "spectrum_totals": spectrum_totals,
            "spectrum_bins": spectrum_bins,
        }

    streamed_arms = (
        ("cuda-serial",)
        if args.width_screen or args.production_screen
        else ("cpu-block-serial", "cuda-serial", "cuda-overlap")
    )
    feeds = (
        (("private", 4), ("private", 6), ("private", 8), ("public", 4))
        if args.width_screen
        else (("process", 2), ("process", 4))
    )
    if args.production_screen:
        feeds = (("public", 4), ("private", 6), ("process", 4))
    elif not args.width_screen and os.environ.get("STREAM_CXR", "mc") == "mc":
        feeds += (("public", 2), ("public", 4))
    feed_options = {
        f"{route}-{workers}": argparse.Namespace(
            **(vars(args) | dict(route=route, workers=workers))
        )
        for route, workers in feeds
    }

    def feed(arm, pool, *, cold=False, profile=False):
        options = argparse.Namespace(**(vars(feed_options[arm]) | dict(trace=profile)))
        sample = _run(cases, options, "open", pool, cp, cold=cold)
        return dict(sample, arm=arm, profile=profile)

    if args.production_screen:
        _production_screen(cases, args, cp, record, feed_options, feed, streamed)
        return

    for arm in feed_options:
        record(feed(arm, None, cold=True))
    for arm in streamed_arms:
        record(streamed(arm, True))
    with ExitStack() as scope:
        small = dict(cases[0], Ne=64, Ne_brem=64)
        pools = {
            arm: _warm_process_pool(scope, small, opts.workers)
            for arm, opts in feed_options.items()
            if opts.route == "process"
        }
        arms = (*feed_options, *streamed_arms)
        for repeat in range(args.repeats):
            shift = repeat % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                if arm in feed_options:
                    record(feed(arm, pools.get(arm)))
                else:
                    record(streamed(arm, False))
        for arm in feed_options:
            record(feed(arm, pools.get(arm), profile=True))
        for arm in ("cuda-serial",) if args.width_screen else ("cpu-block-serial", "cuda-serial"):
            record(streamed(arm, False, profile=True))
        if args.width_screen:
            verification = []
            for arm in feed_options:
                sample = _run(cases, feed_options[arm], "verify", pools.get(arm), cp)
                verification.append(record(dict(sample, arm=arm, verification=True)))
            if any(sample["error"] for sample in verification):
                raise RuntimeError("width-screen verification arm failed")
            if any(sample["digests"] != verification[0]["digests"] for sample in verification[1:]):
                raise RuntimeError("width-screen feeder result digests differ")


def _production_screen(cases, args, cp, record, feed_options, feed, streamed):
    arms = {arm: lambda cold=False, arm=arm: feed(arm, None, cold=cold) for arm in feed_options}
    arms["cuda-serial"] = lambda cold=False: streamed("cuda-serial", cold)
    admitted = []
    warm_elapsed = defaultdict(list)
    for arm, run in arms.items():
        if record(run(cold=True))["error"] is None:
            admitted.append(arm)
    for repeat in range(args.repeats):
        for arm in admitted[:: 1 if repeat % 2 == 0 else -1]:
            sample = record(arms[arm]())
            if sample["error"] is None:
                warm_elapsed[arm].append(sample["wall_ns"] / 1e9)
    for arm in admitted:
        with _MemorySampler(max_cgroup_mib=32 << 10) as memory:
            sample = arms[arm]()
        record(dict(sample, memory=memory.report(), profile=True))

    verification = {}
    for arm in admitted:
        if arm == "cuda-serial":
            sample = streamed(arm, False, verify=True)
        else:
            sample = _run(cases, feed_options[arm], "verify", None, cp)
        verification[arm] = record(dict(sample, arm=arm, verification=True))

    if "private-6" in verification:
        options = argparse.Namespace(**(vars(feed_options["process-4"]) | dict(workers=6)))
        sample = _run(cases, options, "verify", None, cp)
        verification["process-6"] = record(dict(sample, arm="process-6", verification=True))
    reference = verification.get("process-4")
    for arm, sample in verification.items():
        if sample["error"]:
            continue
        if arm != "cuda-serial" and reference is not None and reference["error"] is None:
            for key in ("payload_digests", "digests"):
                if len(sample[key]) != len(cases) or sample[key] != reference[key]:
                    raise RuntimeError(f"{arm} {key} differ from process-4")
    if "public-4" in admitted:
        for arm in ("public-4", "private-6"):
            if arm not in admitted:
                continue
            opts = feed_options[arm]
            bounded = _run(cases, opts, "verify-bounded", None, cp)
            record(dict(bounded, arm=arm, verification=True, bounded=True))
            if bounded["error"] or bounded["digests"] != verification[arm]["digests"]:
                raise RuntimeError(f"{arm} depth-one spectrum parity failed")
            for fraction in (0.0, 0.25, 0.6):
                if not warm_elapsed[arm]:
                    break
                deadline = fraction * min(warm_elapsed[arm])
                sample = _run(cases, opts, "deadline", None, cp, deadline=deadline)
                record(dict(sample, arm=arm, verification=True, bounded=True))


def _peak_producers(events):
    edges = sorted(
        event
        for row in events.values()
        if "start" in row and "worker_end" in row
        for event in ((row["start"], 1), (row["worker_end"], -1))
    )
    return max(accumulate(delta for _, delta in edges), default=0)


def _producer_sweep(cases, args, cp, record):
    """Compare producer widths at fixed depth with the public route as a control."""
    topologies = {"public-4": ("public", 4, 6)}
    topologies.update({f"private-{width}": ("private", width, 10) for width in (4, 5, 6, 8)})

    def measure(arm, mode="open", *, cold=False, trace=False):
        route, workers, depth = topologies[arm]
        settings = vars(args) | dict(
            route=route, workers=workers, production_screen=True, trace=trace
        )
        sample = _run(
            cases, argparse.Namespace(**settings), mode, None, cp, cold=cold, prefetch_depth=depth
        )
        return dict(sample, arm=arm, requested_workers=workers, requested_depth=depth)

    admitted = []
    for arm in topologies:
        if record(dict(measure(arm, cold=True), pass_kind="first-use"))["error"] is None:
            admitted.append(arm)
    if not admitted:
        raise RuntimeError("producer sweep could not admit any topology")

    for repeat in range(args.repeats):
        shift = repeat % len(admitted)
        order = admitted[shift:] + admitted[:shift]
        if (repeat // len(admitted)) % 2:
            order.reverse()
        for position, arm in enumerate(order):
            record(dict(measure(arm), pass_kind="warm", rotation=repeat, position=position))

    verification = {}
    for arm in admitted:
        with _MemorySampler(max_cgroup_mib=32 << 10) as memory:
            sample = measure(arm)
        record(dict(sample, pass_kind="memory", memory=memory.report()))

        sample = measure(arm, trace=True)
        peak = _peak_producers(sample.get("events", {}))
        record(dict(sample, pass_kind="trace", peak_overlapping_producers=peak))

        verification[arm] = record(dict(measure(arm, "verify"), pass_kind="verification"))

    reference = verification.get("public-4")
    if reference is None or reference["error"]:
        raise RuntimeError("producer sweep could not verify the public control")
    for arm, sample in verification.items():
        for key in ("payload_digests", "digests"):
            if sample["error"] or len(sample[key]) != len(cases) or sample[key] != reference[key]:
                raise RuntimeError(f"producer sweep {arm} failed {key} verification")


def _production_refusals(cases, args, cp, record):
    """Exercise the measured six-worker candidate against admission and drain failures."""
    from dataclasses import replace

    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import _thread_pipeline

    candidate = argparse.Namespace(
        **(vars(args) | dict(production_screen=True, route="private", workers=6))
    )
    public = argparse.Namespace(**(vars(candidate) | dict(route="public", workers=4)))

    def require_refusal(label, reason, **details):
        sample = _run(cases, candidate, "open", None, cp)
        record(dict(sample, arm=label, **details))
        if reason not in (sample["error"] or "") or sample["delivered"]:
            raise RuntimeError(f"{label} did not refuse before publishing")

    with patch.object(_thread_pipeline, "_cgroup_limit_bytes", return_value=16 << 30):
        fallback = runner.runtime_plan(cases, 4, engine="gpu", gpu_transport_executor="auto")
        require_refusal("low-cgroup-limit", "memory.max", fallback=fallback)
        if fallback.get("executor") != "process" or "memory.max" not in fallback["fallback_reason"]:
            raise RuntimeError("auto planner did not report the memory-policy fallback")

    with patch.object(_thread_pipeline, "host_headroom_bytes", return_value=1 << 30):
        fallback = runner.runtime_plan(cases, 4, engine="gpu", gpu_transport_executor="auto")
        require_refusal("low-headroom", "headroom", fallback=fallback)
        if fallback.get("executor") != "process" or "headroom" not in fallback["fallback_reason"]:
            raise RuntimeError("auto planner did not report the headroom fallback")

    affinity = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, sorted(affinity)[:6])
        require_refusal("six-usable-cpus", "workers + 1 usable CPUs")
        sample = record(dict(_run(cases, public, "open", None, cp), arm="four-worker-control"))
        if sample["error"]:
            raise RuntimeError("four-worker control did not run on six usable CPUs")
    finally:
        os.sched_setaffinity(0, affinity)

    ledgers = []
    original = _thread_pipeline._pipeline_host_ledger

    def observe(**kwargs):
        ledger = original(**kwargs)
        ledgers.append(ledger)
        return ledger

    small = replace(_thread_pipeline._CUDA_BUDGET, payload_bytes=(1, 1))
    with (
        patch.object(_thread_pipeline, "_CUDA_BUDGET", small),
        patch.object(_thread_pipeline, "_pipeline_host_ledger", observe),
    ):
        require_refusal("payload-bound", "bytes is outside [1, 1]")
    snapshots = [ledger.snapshot() for ledger in ledgers]
    record(
        {
            "arm": "payload-bound-drain",
            "cold": False,
            "wall_ns": 0,
            "delivered": [],
            "error": None,
            "reservations": snapshots,
        }
    )
    if not snapshots or any(not snap.closed or snap.reserved_bytes for snap in snapshots):
        raise RuntimeError("payload refusal left a reservation outstanding")

    sample = record(dict(_run(cases, candidate, "verify", None, cp), arm="retry-after-refusal"))
    if sample["error"]:
        raise RuntimeError("same-process retry after a drained refusal failed")


def _production_replay(cases, args, record):
    """Exercise the real sweep, publication and restart paths at width six."""
    from dataclasses import replace

    from pyrite.checkpoints.persistence import load_checkpoint
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import _thread_pipeline
    from pyrite.runs.run import run_sweep

    cases = [replace(case, name=f"gpu-feed-{case['seed']:03d}") for case in cases]
    original_ledger = _thread_pipeline._pipeline_host_ledger
    original_score = runner._spectrum_case

    def run(label, directory, expected, *, fault=None, bounded=False):
        published, reports, dispatch, ledgers, injected = [], [], [], [], []

        def observe_ledger(**kwargs):
            ledger = original_ledger(**kwargs)
            ledgers.append(ledger)
            return ledger

        def observe_case(case):
            published.append(case["seed"])
            if fault is KeyboardInterrupt and len(published) == 2:
                raise KeyboardInterrupt("injected after storing the second case")

        def score(case, *values, **options):
            if fault is MemoryError and case["seed"] == 2:
                injected.append(case["seed"])
                raise MemoryError("injected scoring allocation failure")
            return original_score(case, *values, **options)

        error = None
        start = perf_counter_ns()
        with (
            patch.object(_thread_pipeline, "_pipeline_host_ledger", observe_ledger),
            patch.object(runner, "_spectrum_case", score),
        ):
            try:
                complete = run_sweep(
                    cases,
                    {},
                    checkpoint_dir=str(directory),
                    max_workers=6,
                    progress=False,
                    cache_read=False,
                    cache_write=False,
                    max_seconds=2.0 if bounded else None,
                    time_fn=(lambda: float(len(published))) if bounded else None,
                    gpu_transport_executor="thread",
                    on_case=observe_case,
                    on_runtime=reports.append,
                    _on_sweep_dispatch=dispatch.append,
                )
            except (KeyboardInterrupt, MemoryError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                if type(exc) is not fault:
                    raise
            else:
                if fault is not None or complete != (not bounded):
                    raise RuntimeError(f"{label} completed={complete}, expected fault={fault}")

        stored = load_checkpoint(cases[0]["crystal"], str(directory))
        digests = {
            case["seed"]: _digest(
                {
                    key: value
                    for key, value in stored[case["name"]][case["E0_keV"]].items()
                    if key != "case"
                }
            )
            for case in cases
            if case["name"] in stored
        }
        snapshots = [ledger.snapshot() for ledger in ledgers]
        record(
            dict(
                arm=label,
                cold=False,
                wall_ns=perf_counter_ns() - start,
                delivered=published,
                error=error,
                reports=reports,
                dispatch=dispatch,
                reservations=snapshots,
                stored_digests=digests,
                injected_scoring_failures=injected,
            )
        )
        if published != expected or not snapshots:
            raise RuntimeError(f"{label} published {published}, expected {expected}")
        if any(not snap.closed or snap.claimed_bytes or snap.reserved_bytes for snap in snapshots):
            raise RuntimeError(f"{label} left a reservation outstanding")
        if fault is MemoryError and injected != [2]:
            raise RuntimeError(f"{label} retried the injected scoring failure in flight")
        (event,) = dispatch
        runtime = event["sweep_dispatch"]
        if (
            runtime["feeder"] != "thread"
            or runtime["effective_workers"] != 6
            or runtime["prefetch_depth"] != (1 if bounded else 8)
            or (bounded and runtime["dispatched_case_count"] != len(expected))
        ):
            raise RuntimeError(f"{label} selected an unexpected topology: {runtime}")
        return digests

    seeds = [case["seed"] for case in cases]
    root = args.output.with_suffix("")
    reference = run("uninterrupted", root / "reference", seeds)
    for fault in (KeyboardInterrupt, MemoryError):
        label = fault.__name__
        directory = root / label
        prefix = run(label, directory, seeds[:2], fault=fault)
        if prefix != {seed: reference[seed] for seed in seeds[:2]}:
            raise RuntimeError(f"{label} checkpoint did not contain the expected prefix")
        resumed = run(f"{label}-resume", directory, seeds[2:])
        if resumed != reference:
            raise RuntimeError(f"{label} resumed checkpoint disagrees with uninterrupted run")

    bounded = run("bounded", root / "bounded", seeds[:2], bounded=True)
    if bounded != {seed: reference[seed] for seed in seeds[:2]}:
        raise RuntimeError("bounded checkpoint did not contain the expected prefix")


def _resident_cases(cases, callback, stop, cp, block, *, overlap=False):
    """Same admission boundary as the CPU ranges. Verify residency *before* staging."""
    from checks.streamed_scoring_memory import _block_sizing
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.realization import core_pin_override
    from pyrite.montecarlo.runner import stream_overlap
    from pyrite.montecarlo.runner.streamed_scoring import BlockSpectrumScorer, run_case_streamed
    from pyrite.montecarlo.spectrum.cxr._kernels import _SEG_ARRAYS

    score, add = runner._spectrum_case, BlockSpectrumScorer.add
    original = stream_overlap.stream_overlapped
    observed = overlaps = 0

    def check(rows):
        nonlocal observed
        if "L_ang" not in rows:
            raise RuntimeError("GPU transport returned no path-length column")
        host_columns = [
            key for key in _SEG_ARRAYS if key in rows and not isinstance(rows[key], cp.ndarray)
        ]
        if host_columns:
            raise RuntimeError(f"GPU transport returned host rows: {host_columns}")
        observed += 1

    def joined(case, tp, *args):
        check(tp["segs"])
        return score(case, tp, *args)

    def streamed(scorer, rows):
        check(rows)
        return add(scorer, rows)

    def concurrent(*args):
        nonlocal overlaps
        if original(*args):
            raise RuntimeError("resident stream overlap fell back to serial")
        overlaps += 1
        return []

    with (
        core_pin_override("cuda"),
        patch.object(runner, "_spectrum_case", joined),
        patch.object(BlockSpectrumScorer, "add", streamed),
        patch.object(stream_overlap, "stream_overlapped", concurrent),
        patch.dict(os.environ, PYRITE_STREAM_OVERLAP=str(int(overlap))),
    ):
        for index, case in enumerate(cases):
            if stop is not None and stop():
                break
            observed = 0
            if block is None:
                output = runner.run_case(case, keep_segments_on_device=True, transport_core="cuda")
            else:
                output = run_case_streamed(case, _block_sizing(block), transport_core="cuda")
            if (
                not observed
                or (block is None and observed != 1)
                or (overlap and overlaps != index + 1)
            ):
                raise RuntimeError("requested resident GPU path did not run")
            callback(index, case, output)


def _baseline_trial(arm, execute, sync, cases, pass_kind, *, rotation=None, position=None):
    from pyrite.montecarlo import runner

    delivered, spectra, dispatch, retries = [], [], [], []
    is_oom = runner._is_gpu_oom
    evidence = pass_kind == "verification"

    def observe_oom(error):
        if is_oom(error):
            retries.append(str(error))
            return True
        return False

    def publish(index, case, output):
        if index != len(delivered) or case["seed"] != cases[index]["seed"]:
            raise RuntimeError(f"incorrect case publication: {index}, seed {case['seed']}")
        for key in ("_recovery_events", "_backend_fallback_reason", "physics_fallbacks"):
            if output.get(key):
                raise RuntimeError(f"{key}: {output[key]}")
        delivered.append(int(case["seed"]))
        if evidence:
            import numpy as np

            grid = {
                key: np.asarray(output[key], dtype=np.float64).tolist()
                for key in ("E_grid", "E_grid_brem")
            }
            values = _spectrum_bins(output)
            if any(not np.isfinite(bins).all() for bins in (*grid.values(), *values.values())):
                raise RuntimeError(f"nonfinite spectrum on seed {case['seed']}")
            spectra.append(
                dict(
                    seed=delivered[-1],
                    rows=int(output["n_segments"]),
                    grid=grid,
                    values=values,
                    digest=_digest((grid, values)),
                )
            )

    error = None
    sync()
    start = perf_counter_ns()
    try:
        with patch.object(runner, "_is_gpu_oom", observe_oom):
            execute(publish, dispatch)
        sync()
        if retries or len(delivered) != len(cases):
            raise RuntimeError(f"GPU recovery {retries} or incomplete case delivery {delivered}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        sync()
    return dict(
        arm=arm,
        cold=pass_kind == "first-use",
        pass_kind=pass_kind,
        rotation=rotation,
        position=position,
        wall_ns=perf_counter_ns() - start,
        delivered=delivered,
        error=error,
        dispatch=dispatch,
        spectra=spectra,
    )


def _baseline_feeder(cases, callback, dispatch, *, workers, executor, pool=None):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner._dispatch_record import SweepDispatch

    observed = SweepDispatch(executor, stop_predicate=False, pending_case_count=len(cases))
    runtime = []
    target_pool = patch.object(futures, "ProcessPoolExecutor", return_value=nullcontext(pool))
    try:
        with target_pool if pool is not None else nullcontext():
            runner.run_cases(
                cases,
                max_workers=workers,
                engine="gpu",
                progress=False,
                keep_results=False,
                gpu_transport_executor=executor,
                callback=callback,
                _dispatch_record=observed,
                on_runtime=runtime.append,
            )
        if observed.feeder != executor or observed.effective_workers != workers:
            raise RuntimeError(f"requested {executor}-{workers}, observed {observed}")
        if executor == "thread":
            (report,) = runtime
            reservations = report["reservations"]
            if (
                not reservations["closed"]
                or reservations["claimed_bytes"]
                or reservations["reserved_bytes"]
            ):
                raise RuntimeError(f"thread ledger left live reservations: {reservations}")
    except Exception as exc:
        dispatch.append(dict(observed.record("failed", exc), runtime=runtime))
        raise
    dispatch.append(dict(observed.record("completed"), runtime=runtime))


def _allocated_physical_cores():
    cores = defaultdict(list)
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        siblings = (topology / "thread_siblings_list").read_text().strip()
        cores[siblings].append(cpu)
    return list(cores.values())


def _baseline_private_feeder(cases, callback, dispatch, *, workers):
    from pyrite.montecarlo.runner import _thread_pipeline

    if len(cases) < workers:
        raise ValueError(
            f"{workers} producers require at least {workers} cases to observe the width"
        )
    # Keep the qualified fixture, backend and allocation policy for the width screen.
    _thread_pipeline.admit_cuda_thread_pipeline(cases, 6, engine="gpu")
    report = _thread_pipeline.run_thread_pipeline_qualification(
        cases,
        workers=workers,
        depth=max(8, workers),
        budget=_thread_pipeline._CUDA_BUDGET,
        callback=callback,
        expected_backend="cuda",
        require_host_policy=True,
    )
    dispatch.append({"private_runtime": report})
    reservations = report.reservations
    if not reservations.closed or reservations.claimed_bytes or reservations.reserved_bytes:
        raise RuntimeError(f"thread ledger left live reservations: {reservations}")


def _baseline_core_feeder(execute, callback, dispatch, *, cores, workers, trace=None):
    """Pin producers to distinct physical cores and reserve the last core for scoring."""
    from pyrite.montecarlo.runner import _thread_feed, _thread_pipeline

    placement = {"allocated_cores": cores, "requested_producers": workers}
    dispatch.append({"physical_placement": placement})
    if len(cores) <= workers:
        raise ValueError(
            f"{workers} producers plus a coordinator need {workers + 1} physical cores; "
            f"the allocation exposes {len(cores)}"
        )
    producers = [group[0] for group in cores[:workers]]
    coordinator = cores[-1]
    placement.update(producer_cpus=producers, coordinator_cpus=coordinator, observed_workers={})
    feed = _thread_pipeline.run_thread_feed
    next_cpu = iter(producers)

    def pin_worker():
        from threading import get_native_id

        os.sched_setaffinity(0, {next(next_cpu)})
        placement["observed_workers"][get_native_id()] = sorted(os.sched_getaffinity(0))

    def placed_feed(ledger, task_bytes, **options):
        if options["workers"] == 1:  # The calibration call precedes the actual producer pool.
            return feed(ledger, task_bytes, **options)
        original = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, set(coordinator))
            placement["observed_coordinator_cpus"] = sorted(os.sched_getaffinity(0))
            with ExitStack() as scope:
                scope.enter_context(
                    patch.object(
                        _thread_feed,
                        "ThreadPoolExecutor",
                        partial(futures.ThreadPoolExecutor, initializer=pin_worker),
                    )
                )
                if trace is not None:
                    trace.thread(scope)
                return feed(ledger, task_bytes, **options)
        finally:
            os.sched_setaffinity(0, original)

    with patch.object(_thread_pipeline, "run_thread_feed", placed_feed):
        execute(callback, dispatch)


def _resident_baseline(cases, args, cp, record):
    """#1959: compare whole-case CUDA and the historical 5k streamed control."""
    from checks.streamed_scoring_memory import _PoolPeak
    from pyrite._backend import REAL
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.realization import core_pin_override
    from pyrite.montecarlo.transport.precision import precision_from_env
    from pyrite.perf.gpu_capture.telemetry import Sampler, summarize_samples

    if precision_from_env() != "fp64" or os.environ.get("PYRITE_MATH") != "reproducible":
        raise ValueError("baseline requires fp64 transport and reproducible math")
    if os.environ.get("PYRITE_STREAM_CHECKPOINT_DIR"):
        raise ValueError("disable block restart for timing")

    def resident(block=None, overlap=False):
        return lambda callback, _: _resident_cases(
            cases, callback, None, cp, block, overlap=overlap
        )

    def joined_cpu(callback, _):
        with core_pin_override("per-electron"):
            for index, case in enumerate(cases):
                callback(index, case, runner.run_case(case, transport_core="per-electron"))

    size = min(262_144, int(cases[0]["Ne"]) // 2)
    arms = {
        "resident": resident(),
        "stream-5000": resident(5000),
        "stream-auto": resident(f"mem:{args.baseline_stream_mib}"),
        f"stream-{size}": resident(size),
        f"overlap-{size}": resident(size, True),
        "joined-cpu": joined_cpu,
    }
    if len(cases) > 1:
        arms.update(
            {
                f"thread-{workers}": partial(
                    _baseline_feeder, cases, workers=workers, executor="thread"
                )
                for workers in (4, 6)
            }
        )
        arms["process-4"] = partial(_baseline_feeder, cases, workers=4, executor="process")

    core_workers = {}
    required = {"resident", "joined-cpu"}
    if args.baseline_physical_cores:
        required = {"resident", "thread-6"}
        cores = _allocated_physical_cores()
        core_workers = {"thread-6": 6, **{f"private-{width}": width for width in (8, 12, 16)}}
        arms = {"resident": arms["resident"], "thread-6": arms["thread-6"]} | {
            name: partial(_baseline_private_feeder, cases, workers=width)
            for name, width in core_workers.items()
            if name != "thread-6"
        }
        for name, width in core_workers.items():
            arms[name] = partial(_baseline_core_feeder, arms[name], cores=cores, workers=width)

    sync = cp.cuda.Device().synchronize

    def measure(arm, kind, **order):
        trace = Trace(cp, False, 0) if kind == "placement" else None
        execute = partial(arms[arm], trace=trace) if trace is not None else arms[arm]
        sample = dict(
            _baseline_trial(arm, execute, sync, cases, kind, **order),
            scoring_dtype=REAL.__name__,
            transport_precision="fp64",
        )
        if trace is not None:
            sample.update(
                events=dict(trace.events),
                admission_refusals=trace.admission,
                peak_overlapping_producers=_peak_producers(trace.events),
            )
        return record(sample)

    if args.baseline_first_use:
        if args.baseline_first_use not in arms:
            raise ValueError(f"unknown baseline arm {args.baseline_first_use!r}: {', '.join(arms)}")
        measure(args.baseline_first_use, "first-use")
        return

    admitted = [arm for arm in arms if not measure(arm, "warmup")["error"]]
    if not required.issubset(admitted):
        raise RuntimeError("required baseline refused; inspect recorded errors")
    warm = defaultdict(list)
    verified = set()
    verification_digests = {}
    with ExitStack() as scope:
        if "process-4" in admitted:
            pool = _warm_process_pool(scope, dict(cases[0], Ne=64, Ne_brem=64), 4)
            arms["process-4"] = partial(arms["process-4"], pool=pool)
        for rotation in range(args.repeats):
            shift = rotation % len(admitted)
            order = admitted[shift:] + admitted[:shift]
            if rotation % 2:
                order.reverse()
            for position, arm in enumerate(order):
                sample = measure(arm, "warm", rotation=rotation, position=position)
                if not sample["error"]:
                    warm[arm].append(sample["wall_ns"])
        for arm in admitted:
            telemetry = args.output.with_suffix(f".{arm}.ndjson")
            telemetry.unlink(missing_ok=True)
            with _MemorySampler() as host, _PoolPeak() as device, Sampler(telemetry, interval=0.02):
                sample = _baseline_trial(arm, arms[arm], sync, cases, "memory")
            memory = dict(
                host=host.report(),
                pool_used_peak_bytes=device.used_peak,
                pool_reserved_peak_bytes=device.peak,
                device=summarize_samples(telemetry),
            )
            record(dict(sample, memory=memory))
            if sample["error"]:
                continue
            placement_ok = arm not in core_workers or not measure(arm, "placement")["error"]
            verification = measure(arm, "verification")
            if placement_ok and not verification["error"]:
                verified.add(arm)
                verification_digests[arm] = [row["digest"] for row in verification["spectra"]]

    for arm in (verified & core_workers.keys()) - {"thread-6"}:
        if verification_digests[arm] != verification_digests.get("thread-6"):
            raise RuntimeError(f"{arm} spectra differ from the public six-producer control")

    summary = {
        arm: dict(median_ns=median(times), min_ns=min(times), max_ns=max(times))
        for arm, times in warm.items()
        if len(times) == args.repeats and arm in verified
    }
    print(json.dumps({"warm_summary": summary}), flush=True)
    if not required.issubset(summary):
        raise RuntimeError("required baseline failed warm, memory, or spectrum checks")


def _range_trial(arm, execute, cases, sync, *, budget_ns=None, cold=False, profile=False):
    """Fence every trial. Keep hashing and sampling outside the latency and deadline passes."""
    import numpy as np

    from pyrite.montecarlo import runner

    delivered, published, outputs, retries = [], [], [], []
    is_oom = runner._is_gpu_oom

    def observe_oom(error):
        if not is_oom(error):
            return False
        retries.append(str(error))
        return True

    def publish(index, case, output):
        published.append(perf_counter_ns() - start)
        delivered.append(index)
        if budget_ns is None:
            outputs.append(output)

    def stop():
        return perf_counter_ns() - start >= budget_ns

    error = None
    sync()
    with patch.object(runner, "_is_gpu_oom", observe_oom):
        cpu = process_time_ns()
        start = perf_counter_ns()
        try:
            execute(cases, publish, stop if budget_ns is not None else None)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            sync()
        wall, cpu = perf_counter_ns() - start, process_time_ns() - cpu
    late = sum(t > budget_ns for t in published) if budget_ns is not None else 0
    if not error and retries:
        error = f"GPU allocation recovery: {retries}"
    if not error and (
        delivered != list(range(len(delivered)))
        or (budget_ns is None and len(delivered) != len(cases))
        or (budget_ns is not None and wall < budget_ns and len(delivered) < len(cases))
        or (budget_ns == 0 and delivered)
        or late > 1
    ):
        error = f"invalid publication order or drain: {delivered}, {late} late"
    result = dict(
        arm=arm,
        cold=cold,
        profile=profile,
        wall_ns=wall,
        cpu_ns=cpu,
        error=error,
        delivered=delivered,
        published_ns=published,
        deadline_ns=budget_ns,
        late=late,
        drain_ns=max(0, wall - budget_ns) if budget_ns is not None else None,
    )
    if not error and outputs:
        bins = _spectrum_bins(outputs[0])
        if not all(np.isfinite(values).all() for values in bins.values()):
            result["error"] = "nonfinite spectrum"
        result.update(digest=_digest(bins), rows=int(outputs[0]["n_segments"]))
        if cold:
            result["spectrum_bins"] = bins
    return result


def _range_latency(arms, hybrids, case, repeats, sync, record):
    """Rotate warm trials, retaining refusals but ranking only complete arms."""
    import numpy as np

    from pyrite.validation._spectral_error import relative_max_bin

    warm = defaultdict(list)
    active = list(arms)
    expected = reference = None
    for repeat in range(repeats + 1):
        for arm in active.copy():
            sample = _range_trial(arm, arms[arm], [case], sync, cold=repeat == 0)
            if sample["cold"] and not sample["error"]:
                if arm == "joined":
                    reference = sample
                elif reference is not None:
                    sample["max_bin_error_over_joined_peak"] = {
                        key: relative_max_bin(
                            np.asarray(sample["spectrum_bins"][key]), np.asarray(bins)
                        )
                        if np.any(bins)
                        else None
                        for key, bins in reference["spectrum_bins"].items()
                    }
                    if arm in hybrids and sample["rows"] != reference["rows"]:
                        sample["error"] = "transport count differs from joined"
            if arm in ("ranges", "eager") and not sample["error"]:
                # Schedules share a numerical identity and merge order.
                expected = expected or sample["digest"]
                if sample["digest"] != expected:
                    sample["error"] = "ordered/eager spectrum mismatch"
            record(sample)
            if sample["error"]:
                active.remove(arm)
            elif repeat:
                warm[arm].append(sample["wall_ns"])
        active = active[1:] + active[:1]
    medians = {arm: median(warm[arm]) for arm in active}
    resident = [arm for arm in active if arm not in hybrids]
    if not resident or not set(hybrids).issubset(active):
        raise RuntimeError("missing comparison arm; inspect recorded refusals")
    return medians, min(resident, key=medians.__getitem__)


def _range_upload_failure(execute, case, cp):
    """Fail after real row staging, outside timed passes. Count live, not cached, bytes."""
    import gc

    from pyrite.montecarlo import runner

    class AfterUpload(RuntimeError):
        pass

    stage = runner._segments_on_device
    pool = cp.get_default_memory_pool()
    published = []

    def fail(rows):
        uploaded = stage(rows)
        if not isinstance(uploaded["L_ang"], cp.ndarray):
            raise RuntimeError("CPU-fed scorer never staged rows on the device")
        raise AfterUpload

    def live():
        cp.cuda.Device().synchronize()
        gc.collect()
        return int(pool.used_bytes())

    baseline = live()
    with patch.object(runner, "_segments_on_device", fail):
        try:
            execute([case], lambda i, *_: published.append(i), None)
        except AfterUpload:
            pass
        else:
            raise RuntimeError("the injected upload failure did not propagate")
    after = live()
    if published or after > baseline:
        raise RuntimeError(
            f"failed upload published {published}, live GPU bytes {baseline} -> {after}"
        )
    return {"before_bytes": baseline, "after_bytes": after}


def _range_contrast(cases, args, cp, record):
    """#1962: rank admitted #1959 arms on warm single calls, then give all the same clock."""
    from checks.independent_pipeline_probe import Sampler
    from checks.streamed_scoring_memory import _PoolPeak
    from pyrite._backend import REAL
    from pyrite.execution.history_gpu import HistoryGPUExecutor
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.transport.precision import precision_from_env

    if precision_from_env() != "fp64" or os.environ.get("PYRITE_MATH") != "reproducible":
        raise ValueError("ranges requires fp64 transport and reproducible math")
    if os.environ.get("PYRITE_STREAM_CHECKPOINT_DIR"):
        raise ValueError("disable block restart for timing")

    class AceSampler(Sampler):
        # #1631 monitored child pipelines. All work here runs in this process.
        def _pids(self):
            return {os.getpid()}

    def hybrid(cases, callback, stop, *, block, eager=False):
        HistoryGPUExecutor(block_electrons=block, eager=eager).execute(
            cases,
            max_workers=args.workers,
            callback=callback,
            should_stop=stop,
            progress=False,
            keep_results=False,
        )

    block = args.range_block
    arms = {
        "joined": partial(hybrid, block=None),
        "ranges": partial(hybrid, block=block),
        "eager": partial(hybrid, block=block, eager=True),
    }
    hybrids = tuple(arms)
    arms["resident"] = partial(_resident_cases, cp=cp, block=None)
    for size in sorted({block, int(cases[0]["Ne"]) // 2}):
        arms[f"stream-{size}"] = partial(_resident_cases, cp=cp, block=size)
        if args.backend == "cuda":
            arms[f"overlap-{size}"] = partial(_resident_cases, cp=cp, block=size, overlap=True)
    if target := runner._RESOURCE_POLICY.device_budget_bytes:
        arms["stream-auto"] = partial(_resident_cases, cp=cp, block=f"mem:{target >> 20}")

    sync = cp.cuda.Device().synchronize
    medians, fastest = _range_latency(arms, hybrids, cases[0], args.repeats, sync, record)
    summary = dict(
        warm_median_ns=medians,
        warm_speedup_vs_joined={arm: medians["joined"] / medians[arm] for arm in hybrids},
        warm_speedup_vs_resident={arm: medians[fastest] / medians[arm] for arm in hybrids},
        fastest_resident=fastest,
        scoring_dtype=REAL.__name__,
        transport_precision=precision_from_env(),
    )
    failures = []
    for arm in (*hybrids, fastest):
        trace = Trace(cp, False, 0) if arm in ("ranges", "eager") else None
        with (
            ExitStack() as scope,
            _MemorySampler() as host,
            _PoolPeak() as pool,
            AceSampler() if args.backend == "rocm" else nullcontext() as ace,
        ):
            if trace is not None:
                trace.thread(scope, ranges=True)
            sample = _range_trial(arm, arms[arm], cases[:1], sync, profile=True)
        if trace is not None:
            sample.update(
                trace.range_metrics(), events=dict(trace.events), admission_refusals=trace.admission
            )
            if not sample["error"]:
                try:
                    sample["upload_failure"] = _range_upload_failure(arms[arm], cases[0], cp)
                except Exception as error:
                    sample["error"] = f"upload failure check: {error}"
        record(
            dict(
                sample,
                **summary,
                host=host.report(),
                pool_peak_bytes=pool.used_peak,
                shared=ace.report() if ace else None,
            )
        )
        if sample["error"]:
            failures.append(sample["error"])
        for budget in (0, int(1.5 * medians["joined"])):
            trial = _range_trial(arm, arms[arm], cases, sync, budget_ns=budget)
            record(trial)
            if trial["error"]:
                failures.append(trial["error"])
    if failures:
        raise RuntimeError(f"range profiles or deadlines failed: {failures}")


def main():
    from dataclasses import asdict, is_dataclass

    from pyrite.montecarlo.runner._thread_pipeline import _validate_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("process", "public", "private", "ranges", "baseline"))
    parser.add_argument("--range-block", type=int, help="whole histories per GPU score (#1962)")
    parser.add_argument("--backend", choices=("cuda", "rocm"), required=True)
    parser.add_argument("--histories", type=int, nargs="+", required=True)
    parser.add_argument("--cases", type=int, default=6)
    parser.add_argument("--workers", type=int, choices=(2, 4), default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--delay", type=float, default=0)
    parser.add_argument("--contrast-block", type=int)
    parser.add_argument("--width-screen", action="store_true")
    parser.add_argument("--production-screen", action="store_true")
    parser.add_argument("--production-refusals", action="store_true")
    parser.add_argument("--production-replay", action="store_true")
    parser.add_argument("--producer-sweep", action="store_true")
    parser.add_argument("--baseline-stream-mib", type=int, default=6144)
    parser.add_argument("--baseline-first-use", help="measure one baseline arm in a fresh process")
    parser.add_argument("--baseline-physical-cores", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.route == "baseline":
        if (
            args.backend != "cuda"
            or len(args.histories) != 1
            or args.histories[0] < 10_000
            or (args.cases != 1 and args.cases < 6)
            or args.repeats < 1
            or args.baseline_stream_mib < 1
            or args.trace
            or os.environ.get("STREAM_GRID", "final") != "final"
        ):
            parser.error(
                "baseline requires CUDA, a final grid, >=10k histories, one or >=6 cases, and no trace"
            )
    elif args.cases < 3 or args.repeats < 1 or min(args.histories) < 1:
        parser.error("require at least three cases and positive histories and repeats")
    if (args.baseline_first_use or args.baseline_physical_cores) and args.route != "baseline":
        parser.error("baseline options require the baseline route")
    if args.baseline_physical_cores and args.cases < 12:
        parser.error("the physical-core screen requires at least 12 cases")
    if args.route == "ranges":
        if (
            len(args.histories) != 1
            or not 0 < (args.range_block or 0) <= args.histories[0] // 2
            or args.trace
            or os.environ.get("STREAM_GRID", "final") != "final"
        ):
            parser.error(
                "ranges requires one fixed population, >=2 blocks, final grid and no trace"
            )
    elif args.range_block is not None:
        parser.error("--range-block requires the ranges route")
    if args.delay < 0 or ((args.delay or args.nvtx) and not args.trace):
        parser.error("injected delay and NVTX require a trace pass")
    if args.width_screen and (args.contrast_block is None or args.cases < 8 or args.repeats < 7):
        parser.error("width screen requires --contrast-block, at least 8 cases and 7 repeats")
    if args.production_screen and (
        args.width_screen or args.contrast_block is None or args.cases < 8 or args.repeats < 7
    ):
        parser.error("production screen requires a CUDA contrast, at least 8 cases and 7 repeats")
    if (args.production_refusals or args.production_replay) and (
        args.route != "process" or args.backend != "cuda" or args.contrast_block is not None
    ):
        parser.error("production failure checks require CUDA and no contrast block")
    if args.producer_sweep and (
        args.route != "process"
        or args.backend != "cuda"
        or args.contrast_block is not None
        or args.trace
        or args.cases < 10
        or args.repeats % 10
    ):
        parser.error("producer sweep requires CUDA, at least 10 cases and batches of 10 rotations")
    if args.contrast_block is not None and (
        args.route != "process"
        or args.backend != "cuda"
        or args.trace
        or not 0 < 2 * args.contrast_block <= min(args.histories)
    ):
        parser.error("CUDA contrast requires the process route and at least two fixed CUDA blocks")
    build = runpy.run_path(str(ROOT / "checks/streamed_scoring_memory.py"))["_case"]
    cases = [
        build(
            "hopg",
            args.histories[i % len(args.histories)],
            30,
            1e4,
            i + 272 if args.route == "baseline" else i,
            point_spot=True,
            fixed_reflections=True,
        )
        for i in range(args.cases)
    ]
    device = _validate_device(args.backend)
    provenance = _environment(args.backend)
    provenance.update(
        lock_sha256=hashlib.sha256((ROOT / "pixi.lock").read_bytes()).hexdigest(),
        catalog=os.environ.get("PYRITE_CATALOG"),
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        cxr_source=cases[0].get("cxr_source", "mc"),
        reflection_count=len(cases[0]["hkl_list"]),
        precision="fp64" if os.environ.get("PYRITE_FP64") == "1" else "mixed",
        math_mode=os.environ.get("PYRITE_MATH"),
        node=os.uname().nodename,
    )
    report = dict(args=vars(args), provenance=provenance, samples=[])

    def record(sample):
        report["samples"].append(sample)
        args.output.write_text(
            json.dumps(
                report,
                indent=2,
                default=lambda value: asdict(value) if is_dataclass(value) else str(value),
            )
            + "\n"
        )
        print(
            sample["arm"],
            sample["cold"],
            sample["wall_ns"] / 1e9,
            len(sample["delivered"]),
            sample["error"],
            flush=True,
        )
        if args.width_screen and sample["error"]:
            raise RuntimeError(f"width-screen arm failed: {sample['arm']}: {sample['error']}")
        return sample

    if args.route == "ranges":
        _range_contrast(cases, args, device.cp, record)
        return
    if args.route == "baseline":
        _resident_baseline(cases, args, device.cp, record)
        return
    if args.production_refusals:
        _production_refusals(cases, args, device.cp, record)
        return
    if args.production_replay:
        _production_replay(cases, args, record)
        return
    if args.producer_sweep:
        _producer_sweep(cases, args, device.cp, record)
        return
    if args.contrast_block is not None:
        _contrast(cases, args, device.cp, record)
        return

    record(_run(cases, args, "open", None, device.cp, cold=True))
    with ExitStack() as scope:
        warm_pool = None
        if args.route == "process":
            warm_pool = _warm_process_pool(scope, dict(cases[0], Ne=64, Ne_brem=64), args.workers)
        warm = record(_run(cases, args, "open", warm_pool, device.cp))
        if warm["error"]:
            return
        for repeat in range(args.repeats):
            arms = ("open", "bounded") if repeat % 2 == 0 else ("bounded", "open")
            for arm in arms:
                record(_run(cases, args, arm, warm_pool, device.cp))
        if not args.trace:
            for fraction in (0.0, 0.25, 0.6, 1.1):
                record(
                    _run(
                        cases,
                        args,
                        "deadline",
                        warm_pool,
                        device.cp,
                        fraction * warm["wall_ns"] / 1e9,
                    )
                )
            record(_run(cases, args, "verify", warm_pool, device.cp))
            record(_run(cases, args, "verify-bounded", warm_pool, device.cp))


if __name__ == "__main__":
    main()
