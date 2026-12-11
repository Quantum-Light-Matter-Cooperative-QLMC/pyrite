"""Bounded local CPU scheduling for shard-summed single-case spectra (#1960)."""

import pickle
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache, partial
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from ..._cxr_grid_policy import CxrGridToleranceError
from .._host_limits import native_threads, process_limit
from .._worker_bootstrap import CpuBackendSpawnContext
from ..progress_spans import active_root
from ..realization import case_reduction, case_scoring
from ..transport.host_memory import host_headroom_bytes
from . import _TRANSPORT_PROGRESS
from .history_shards import refuse_unshardable, shard_ranges, transport_history_shard
from .host_parallel import _shard_worker_init
from .shard_scoring import (
    extend_shard_plan,
    merge_shard_spectra,
    refuse_shard_scoring,
    resolve_shard_plan,
    score_history_shard,
    scoring_scope,
)
from .streamed_selection import automatic_selection
from .transport_options import _spectrum_stage_start


def _load(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def _save(path, data):
    with path.open("wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)


@lru_cache(maxsize=1)
def _load_plan(path):
    return _load(path)


def _transport(case, job, directory=None):
    index, (start, stop) = job
    rows = transport_history_shard(case, start, stop)
    if directory is None:
        return rows
    _save(directory / f"{index}.rows", rows)
    return None


def _score(case, plan_path, threads, job, *, retained):
    index, _ = job
    with native_threads(threads), scoring_scope(case):
        rows = _load(plan_path.parent / f"{index}.rows") if retained else _transport(case, job)
        return score_history_shard(case, rows, _load_plan(plan_path))


def _ordered_work(pool, work, ranges, workers):
    """Keep a bounded window of running and finished work, yielding in range order."""
    jobs = iter(enumerate(ranges))
    futures = deque(pool.submit(work, job) for job in islice(jobs, 2 * workers))
    try:
        while futures:
            result = futures.popleft().result()
            yield result
            del result
            job = next(jobs, None)
            if job is not None:
                futures.append(pool.submit(work, job))
    finally:
        for future in futures:
            future.cancel()


def _transport_progress(results, ranges):
    report = _TRANSPORT_PROGRESS.get()
    total = ranges[-1][1]
    for (_, stop), result in zip(ranges, results, strict=True):
        if report is not None:
            report(stop, total)
        yield result


def _merge_round(case, plan, pool, ranges, workers, worker_threads, directory, *, retained):
    # Send a small path in each job. A worker deserializes the plan only once
    # per digest, even when the scoring axis has millions of bins.
    plan_path = directory / f"{plan.digest}.plan"
    _save(plan_path, plan)
    work = partial(_score, case, plan_path, worker_threads, retained=retained)

    def report(results):
        root = active_root()
        if retained:
            _spectrum_stage_start("lines")
        else:
            results = _transport_progress(results, ranges)
        for index, result in enumerate(results, 1):
            if retained and root is not None:
                root.report(index / len(ranges), f"shard {index}/{len(ranges)}")
            yield result
        _spectrum_stage_start("reduction")

    with closing(_ordered_work(pool, work, ranges, workers)) as results:
        return merge_shard_spectra(case, plan, report(results))


def _population_plan(case, pool, ranges, workers, worker_threads, directory):
    work = partial(_transport, case, directory=directory)
    with closing(_ordered_work(pool, work, ranges, workers)) as results:
        for _ in _transport_progress(results, ranges):
            pass

    def read_shards():
        return (_load(directory / f"{index}.rows") for index in range(len(ranges)))

    _spectrum_stage_start("grid preparation")
    plan = resolve_shard_plan(case, read_shards)
    while True:
        try:
            return _merge_round(
                case, plan, pool, ranges, workers, worker_threads, directory, retained=True
            )
        except CxrGridToleranceError as refusal:
            refusal.__traceback__ = None
            _spectrum_stage_start("shard grid extension")
            plan = extend_shard_plan(case, read_shards, plan, refusal)


def run_local_shard_scored(case, *, workers, worker_bytes, memory_limit=None, worker_threads=1):
    """Score a CPU shard-sum realization on local workers with fixed scientific ranges."""
    realization = case_reduction(case)
    if realization is None or case_scoring(case) != "cpu":
        raise ValueError("local shard scoring requires a CPU shard-sum realization")
    refuse_unshardable(case)
    refuse_shard_scoring(case)
    size = realization.shard_electrons
    assert size is not None
    ranges = shard_ranges(case, size)
    if not ranges:
        raise ValueError("no shard spectra to merge")
    workers = min(workers, len(ranges))
    parent_limit = None if memory_limit is None else memory_limit - workers * worker_bytes
    population_plan = case.get("line_grid_policy") is not None or automatic_selection(case)
    with (
        TemporaryDirectory(prefix="pyrite-history-shards-") as scratch,
        process_limit(parent_limit),
        native_threads(1),
        scoring_scope(case),
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=CpuBackendSpawnContext(),
            initializer=_shard_worker_init,
            initargs=(worker_bytes, worker_threads),
        ) as pool,
    ):
        if parent_limit is not None and host_headroom_bytes() <= 0:
            raise ValueError(
                "memory_limit leaves no coordinator memory after reserving worker_memory"
            )
        directory = Path(scratch)
        if population_plan:
            output = _population_plan(case, pool, ranges, workers, worker_threads, directory)
        else:
            plan = resolve_shard_plan(case, tuple)
            output = _merge_round(
                case, plan, pool, ranges, workers, worker_threads, directory, retained=False
            )
    return output, {
        "cpu_workers": workers,
        "shards": len(ranges),
        "shard_electrons": realization.shard_electrons,
    }
