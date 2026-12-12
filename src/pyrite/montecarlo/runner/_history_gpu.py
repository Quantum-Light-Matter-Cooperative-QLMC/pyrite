"""One-case CPU range producers feeding one GPU coordinator (#1962).

The outer scheduler owns admission, deadlines and publication. Only complete
electron ranges of the admitted case enter the thread feed. Range boundaries
are part of the numerical realization, independent of producer count, memory
pressure and the order in which workers finish.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from functools import partial
from itertools import repeat
from typing import Any

from ..._backend import BACKEND
from ..._device_access import guard_runner_entry, poison_exclusive_runner
from ..._util.env import env_value
from ..realization import case_reduction, require_scoring_backend
from ..spectrum.cxr._coverage import collect_line_data_coverage, publish_line_data_coverage
from . import _TRANSPORT_PROGRESS, _case_progress_label, host_parallel
from ._lazy_device_imports import _complete_lazy_device_imports
from ._thread_feed import run_thread_feed, thread_feed_poisoned
from ._thread_pipeline import _CUDA_BUDGET, _synchronize_device, _validate_device
from ._thread_run import thread_run_scope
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
        self.scope = scope
        self.pool = None

    def serial_case(self, i, keep_segments_on_device):
        return _run_case(self, self.cases[i])

    @contextmanager
    def runtime(self, blocked):
        if not blocked or self.n == 1:
            with thread_run_scope(self.workers) as check:
                yield check, None
            return
        # Acquire lazily, after the first stop check. Keep the lease until
        # every worker joins. Only idle threads cross a case boundary.
        if self.pool is None:
            self.check = self.scope.enter_context(thread_run_scope(self.workers))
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
        with self.pins.activate():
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
        ledger = _pipeline_host_ledger(
            resident_bytes=host_parallel._resident_bytes(), scorer_bytes=_CUDA_BUDGET.scorer_bytes
        )
        try:
            run_thread_feed(
                ledger,
                sizes,
                workers=run.workers,
                depth=run.workers + 1,
                prepare=self.prepare,
                score=self.score,
                deliver=self.deliver,
                synchronize=sync,
                check_environment=check,
                ready_first=run.eager,
                shared_pool=pool,
                window=(run.workers + 1) * PENDING_WINDOW_FACTOR,
            )
        finally:
            if thread_feed_poisoned():
                poison_exclusive_runner()


def _score_blocks(case, size, run, sync, check, pool):
    blocks = _BlockRun(case, size)
    owner = SnapshotState(blocks.snapshot, blocks.restore)
    with checkpoint_pass((case, blocks.plan.digest), "GPU history scoring", owner):
        return blocks.run(run, sync, check, pool)
