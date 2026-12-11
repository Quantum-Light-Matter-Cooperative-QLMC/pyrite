"""One case's histories transported on local CPU worker processes (#1956).

The in-process counterpart of :class:`pyrite.execution.dask_shards.ShardedDaskExecutor`
for :class:`pyrite.execution.HostResources`: the case is cut into contiguous
history shards (:mod:`.history_shards`), each shard is transported in a
CPU-backend worker process, and this process joins them in electron order and
scores the spectra. The join equals the single-process per-electron run bit
for bit, so the realization is the per-electron core's and case identity is
unchanged. Shards finish out of order; transport progress counts finished
electrons.
"""

import math
import os
import sys
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any

from .._host_limits import process_limit
from .._worker_bootstrap import CpuBackendSpawnContext
from .history_shards import refuse_unshardable, run_case_from_shards, shard_ranges

#: Shards per worker: enough for load balance and progress, few enough that
#: each shard's fixed per-process setup stays small next to its transport.
SHARDS_PER_WORKER = 4
_NATIVE_THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def worker_budget_bytes(worker_memory: int | None) -> int:
    """Per-worker host budget: the request, else the transport-worker policy budget."""
    from .chunking import _RESOURCE_POLICY

    if worker_memory is not None:
        return int(worker_memory)
    return int(_RESOURCE_POLICY.pipeline_worker_mem_mb) * 1_000_000


def admitted_workers(requested: int, worker_bytes: int, memory_limit: int | None) -> int:
    """Workers host memory admits, at most ``requested``; warn when it clamps.

    Bounded by available host memory (``pool._mem_worker_cap``) and, with a
    ``memory_limit``, by leaving this process at least one worker budget.
    """
    from .pool import _mem_worker_cap

    cap = _mem_worker_cap(max(1, worker_bytes // 1_000_000))
    reason = "available host memory"
    if memory_limit is not None and memory_limit // worker_bytes - 1 < cap:
        cap = memory_limit // worker_bytes - 1
        reason = f"memory_limit={memory_limit} B"
    workers = max(1, min(requested, cap))
    if workers < requested:
        warnings.warn(
            f"HostResources(cpu_workers={requested}) reduced to {workers}: {reason} admits "
            f"{max(cap, 0)} transport workers of {worker_bytes} B (worker_memory) each",
            RuntimeWarning,
            stacklevel=3,
        )
    return workers


def _shard_worker_init(limit_bytes: int) -> None:
    """One native thread and a process-RSS ceiling for a transport worker."""
    for name in _NATIVE_THREAD_ENV:
        os.environ[name] = "1"
    os.environ["PYRITE_MC_HOST_LIMIT_BYTES"] = str(int(limit_bytes))
    numba = sys.modules.get("numba")
    if numba is None:
        os.environ["NUMBA_NUM_THREADS"] = "1"
    else:
        numba.set_num_threads(1)
    # The BLAS/OpenMP pools of the already-imported stack read the variables at
    # load, so cap them in place as well.
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)


def _transport_shard(case, start: int, stop: int, core: str) -> dict[str, Any]:
    from .history_shards import transport_history_shard

    return transport_history_shard(case, start, stop, transport_core=core)


def run_case_parallel(
    case,
    *,
    transport_core: str,
    workers: int,
    worker_bytes: int,
    memory_limit: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """``run_case``'s output from ``workers`` local shard processes, and its record.

    Refuses an unshardable case (or a core other than per-electron) before any
    process starts. Returns ``(output, record)``; ``record`` names the worker
    and shard layout for provenance.
    """
    from . import _TRANSPORT_PROGRESS

    core = refuse_unshardable(case, transport_core)
    total = max(int(case["Ne"]), int(case["Ne_brem"]))
    shard_electrons = max(1, math.ceil(total / (workers * SHARDS_PER_WORKER)))
    ranges = shard_ranges(case, shard_electrons)
    report = _TRANSPORT_PROGRESS.get()
    parent_limit = None if memory_limit is None else memory_limit - workers * worker_bytes
    shards: list[dict[str, Any] | None] = [None] * len(ranges)
    with process_limit(parent_limit):
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=CpuBackendSpawnContext(),
            initializer=_shard_worker_init,
            initargs=(worker_bytes,),
        )
        try:
            pending = {
                pool.submit(_transport_shard, case, start, stop, core): index
                for index, (start, stop) in enumerate(ranges)
            }
            done = 0
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    index = pending.pop(future)
                    shards[index] = future.result()
                    done += ranges[index][1] - ranges[index][0]
                    if report is not None:
                        report(done, total)
        except BaseException:
            # Running shards finish their range and exit; queued ones never start.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
    with process_limit(memory_limit):
        joined = [shard for shard in shards if shard is not None]
        output = run_case_from_shards(case, joined, transport_core=core)
    record = {"cpu_workers": workers, "shards": len(ranges), "shard_electrons": shard_electrons}
    return output, record
