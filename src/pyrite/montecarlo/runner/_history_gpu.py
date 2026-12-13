"""One-case CPU range producers feeding one GPU coordinator (#1962).

The outer scheduler owns admission, deadlines and publication. Only complete
electron ranges of the admitted case enter the thread feed. Range boundaries
are part of the numerical realization, independent of producer count, memory
pressure and the order in which workers finish.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from functools import cache, partial
from itertools import count, repeat
from os import getpid
from typing import Any

from ..._backend import BACKEND
from ..._device_access import guard_runner_entry, poison_exclusive_runner
from ..._device_constants import (
    CaseConstants,
    active_case_constants,
    adopt_case_constants,
    case_constants_scope,
)
from ..._util.env import env_value
from ..realization import case_reduction, require_scoring_backend
from ..spectrum.cxr._coverage import collect_line_data_coverage, publish_line_data_coverage
from ..transport._host_batch import _guarded_post_probe_sizing
from . import _TRANSPORT_PROGRESS, _case_progress_label, host_parallel
from ._lazy_device_imports import _complete_lazy_device_imports
from ._thread_feed import run_thread_feed, thread_feed_poisoned
from ._thread_pipeline import _CUDA_BUDGET, _synchronize_device, _validate_device
from ._thread_run import thread_run_scope
from ._thread_runtime import scorer_lanes
from .electron_blocks import block_device_capacity
from .history_shards import SHARD_TRANSPORT_CORE, refuse_unshardable, run_case_from_shards
from .oom import _ensure_pool_limit, _maybe_free_pool
from .pool import _pipeline_host_ledger
from .scheduling import _CaseRun, _device_budget_fallback
from .shard_scoring import (
    _finish_shard_spectra,
    _scorer,
    refuse_shard_scoring,
    resolve_shard_plan,
    score_history_shard,
    scoring_scope,
)
from .stream_checkpoint import SnapshotState, checkpoint_pass, checkpoint_run, current_pass
from .timing import phase_clock
from .transport_options import (
    _spectrum_work,
    captured_transport_tuning,
    report_transport_finished,
)


class _HistoryRun(_CaseRun):
    """Keep the ordinary serial case loop, including its stop and progress hooks."""

    def __init__(self, cases, workers, eager, scope, **options):
        super().__init__(cases, **options)
        self.workers = workers
        self.eager = eager
        self.lanes = scorer_lanes()
        self.scope = scope
        self.pool = None

    def serial_case(self, i, keep_segments_on_device):
        return _run_case(self, self.cases[i])

    @contextmanager
    def runtime(self, blocked):
        if not blocked or self.n == 1:
            with thread_run_scope(self.workers, self.lanes, free_threading=True) as check:
                yield check, None
            return
        # Acquire lazily, after the first stop check. Keep the lease until
        # every worker joins. Only idle threads cross a case boundary.
        if self.pool is None:
            self.check = self.scope.enter_context(
                thread_run_scope(self.workers, self.lanes, free_threading=True)
            )
            self.pool = self.scope.enter_context(
                ThreadPoolExecutor(self.workers, thread_name_prefix="pyrite-transport")
            )
        self.check()
        yield self.check, self.pool
        self.check()


@guard_runner_entry
def run_history_cases(cases, *, workers, eager, progress, **options):
    with ExitStack() as scope:
        return _HistoryRun(
            cases,
            workers,
            eager,
            scope,
            progress_label=_case_progress_label(cases),
            show_bars=progress and env_value("PYRITE_LOCAL_DASHBOARD") != "1",
            engine="gpu",
            use_gpu=True,
            transport_only=False,
            trajectory_capture=None,
            observation_directions=None,
            fallback_reason=None,
            **options,
        ).serial()


def _prepare_device(case):
    require_scoring_backend(case)
    backend = _validate_device(BACKEND.name)
    _device_budget_fallback([case], "gpu")
    _complete_lazy_device_imports()
    _ensure_pool_limit()
    _synchronize_device(backend)
    return partial(_synchronize_device, backend)


@cache
def _lane_stream(factory, pid, device_id, index):
    """One nonblocking stream per process, device and concurrent lane.

    CuPy reuses allocations within a stream arena. Only the exclusive runner
    opens lanes, in token order, and it joins and drains all of them before
    another feed can start. An unresolved drain poisons that runner. Retain
    just the streams (at most eight per device), never case or thread state.
    """
    return factory(non_blocking=True)


def _lane_opener(backend):
    """Bind each scoring lane to the coordinator's device and a private stream.

    When the coordinator keeps case constants (#2012), each lane keeps its
    own for the case, created and closed on the lane thread, so its blocks
    reuse staged inputs as the coordinator's do. Lanes never share one.
    """
    device = backend.cp.cuda.Device()
    per_case = active_case_constants() is not None
    indices = count()

    def open_lane():
        device.use()
        stream = _lane_stream(backend.cp.cuda.Stream, getpid(), device.id, next(indices))
        constants = CaseConstants() if per_case else None

        @contextmanager
        def task():
            with stream, ExitStack() as stack:
                if constants is not None:
                    stack.enter_context(adopt_case_constants(constants))
                yield

        def close():
            if constants is not None:
                constants.close()

        return task, stream.synchronize, close

    return open_lane


def _feed_depth(workers, lanes):
    """Live slots: a slot holds its reservation through scoring (#2013).

    With several lanes, finished-but-unscored ranges would otherwise stall
    producers; the King depth sweep recovered the lane gain at
    ``workers + lanes + 1``. One lane keeps the qualified ``workers + 1``.
    """
    return workers + 1 if lanes == 1 else workers + lanes + 1


#: Index span of outstanding ranges, as a multiple of the live-slot depth
#: (#2009). Out-of-order partials are spectrum-sized; rows stay bounded by
#: live slots and the ledger. Experimental: 1 keeps the #1962 window.
PENDING_WINDOW_FACTOR = 1

# As in the thread feed, never recycle a buffer when even the retry failed.
_UNRESOLVED_JOIN: list[Any] = []


def _drain_join(sync, transport, primary):
    try:
        sync()
    except BaseException as error:
        try:
            sync()
        except BaseException as retry:
            _UNRESOLVED_JOIN.append((transport, primary, error, retry))
            poison_exclusive_runner()
            error.add_note(f"GPU drain retry failed: {retry!r}")
        if primary is None:
            raise
        primary.add_note(f"GPU drain failed: {error!r}")


def _run_case(run, case):
    workers, record_timing = run.workers, run.record_timing
    core = refuse_unshardable(case)
    reduction = case_reduction(case)
    if reduction is None and run.lanes > 1:
        raise ValueError("PYRITE_MC_SCORER_LANES > 1 requires blocked history scoring")
    if reduction is not None:
        if case.get("line_grid_policy") is not None or case.get("reflection_selection") is not None:
            raise ValueError("history GPU blocks require fixed grids and fixed reflections")
        refuse_shard_scoring(case)
    clock = phase_clock(record_timing)
    started = clock()
    with run.runtime(reduction is not None) as (check, pool):
        sync = _prepare_device(case)
        if reduction is not None:
            size = reduction.shard_electrons
            assert size is not None
            with scoring_scope(case), checkpoint_run(case, size, core):
                output = _score_blocks(case, size, run, sync, check, pool)
                _maybe_free_pool()
                if record_timing:
                    output["_t_streamed"] = clock() - started
                return output

        budget = host_parallel.worker_budget_bytes(None)
        route = host_parallel._ThreadRoute(case, core, workers, budget, None)
        shards, _ = host_parallel._ordered_shards(case, route, budget)
        check()
        elapsed = clock() - started
        output = run_case_from_shards(
            case, shards, record_timing=record_timing, drain=partial(_drain_join, sync)
        )
        if record_timing:
            output["_t_transport"] = output.get("_t_transport", 0.0) + elapsed
        return output


class _BlockRun:
    """Score ready ranges, then fold and checkpoint only the contiguous prefix."""

    def __init__(self, case, size):
        self.case = case
        self.size = size
        self.total = max(int(case["Ne"]), int(case["Ne_brem"]))
        self.plan = resolve_shard_plan(case, lambda: ())
        self.scorer = _scorer(case, self.plan)
        self.counts: dict[str, int] = {}
        self.coverage: list[Any] = []
        self.pending: dict[int, dict[str, Any]] = {}
        self.next_index = 0
        self.tuning = captured_transport_tuning()
        self.report = _TRANSPORT_PROGRESS.get()
        self.pins = host_parallel._shard_table_pins(case)

    def snapshot(self):
        return self.scorer.snapshot(), self.coverage

    def restore(self, state):
        self.scorer.restore(state[0])
        self.coverage = state[1]

    def prepare(self, index, token):
        start = self.start + index * self.size
        stop = min(self.total, start + self.size)
        # Only producers see the sealed transport tables. The scorer can
        # independently request other tables for its spectrum inputs.
        with self.pins.activate(), _guarded_post_probe_sizing():
            context = copy_context()
        return partial(
            context.run,
            host_parallel._thread_shard,
            self.case,
            start,
            stop,
            SHARD_TRANSPORT_CORE,
            self.tuning,
            token,
        )

    def score(self, index, payload):
        rows, _ = payload
        _spectrum_work("block scoring", self.counts.get("Ne", 0), "histories")
        with block_device_capacity():
            return score_history_shard(self.case, rows, self.plan)

    def deliver(self, index, partial_spectrum):
        # The feed has drained every device reader. Only additive state may
        # outlive this slot, never rows or a transport reservation.
        self.pending[index] = partial_spectrum
        while self.next_index in self.pending:
            block = self.pending.pop(self.next_index)
            self.scorer.absorb(block)
            for key, value in block["counts"].items():
                self.counts[key] = self.counts.get(key, 0) + value
            self.coverage.extend(block["coverage"])
            self.next_index += 1
            stop = self.counts["Ne"]
            if (checkpoint := current_pass()) is not None:
                checkpoint.commit(stop, self.counts)
            if self.report is not None:
                self.report(stop, self.total)

    def run(self, run, sync, check, pool):
        checkpoint = current_pass()
        self.start = 0 if checkpoint is None else checkpoint.resume(self.counts)
        if self.report is not None:
            self.report(self.start, self.total)
        count = len(range(self.start, self.total, self.size))
        if count:
            # Immutable scoring inputs live for the case (#2012). Each
            # scoring lane keeps its own (_lane_opener); none is shared.
            with case_constants_scope():
                self.feed(count, run, sync, check, pool)
        if self.pending or self.counts.get("Ne") != self.total:
            raise RuntimeError("incomplete GPU history reduction")
        report_transport_finished(self.report, self.total)
        with collect_line_data_coverage() as coverage:
            for entry in self.coverage:
                publish_line_data_coverage(entry)
        return _finish_shard_spectra(
            self.scorer, self.plan, self.counts, coverage, len(range(0, self.total, self.size))
        )

    def feed(self, count, run, sync, check, pool):
        # A full queue blocks admission until the oldest outstanding range
        # retires. The shared ledger may further limit concurrent producers.
        sizes = repeat(host_parallel.worker_budget_bytes(None), count)
        lanes = run.lanes
        depth = _feed_depth(run.workers, lanes)
        ledger = _pipeline_host_ledger(
            resident_bytes=host_parallel._resident_bytes(),
            scorer_bytes=_CUDA_BUDGET.scorer_bytes,
            scorers=lanes,
        )
        try:
            run_thread_feed(
                ledger,
                sizes,
                workers=run.workers,
                depth=depth,
                prepare=self.prepare,
                score=self.score,
                deliver=self.deliver,
                synchronize=sync,
                check_environment=check,
                ready_first=run.eager,
                shared_pool=pool,
                window=depth * PENDING_WINDOW_FACTOR,
                open_lane=None if lanes == 1 else _lane_opener(BACKEND),
            )
        finally:
            if thread_feed_poisoned():
                poison_exclusive_runner()


def _score_blocks(case, size, run, sync, check, pool):
    blocks = _BlockRun(case, size)
    owner = SnapshotState(blocks.snapshot, blocks.restore)
    with checkpoint_pass((case, blocks.plan.digest), "GPU history scoring", owner):
        return blocks.run(run, sync, check, pool)
