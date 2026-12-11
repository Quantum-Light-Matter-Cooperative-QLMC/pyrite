"""One case's histories transported on local CPU worker processes (#1956).

The in-process counterpart of :class:`pyrite.execution.dask_shards.ShardedDaskExecutor`
for :class:`pyrite.execution.HostResources`: the case is cut into contiguous
history shards (:mod:`.history_shards`), each shard is transported in a
CPU-backend worker process, and this process joins them in electron order and
scores the spectra. The join equals the single-process per-electron run bit
for bit, so the realization is the per-electron core's and case identity is
unchanged. Shards finish out of order; transport progress counts finished
electrons.

Shard size follows the worker budget (#1973). A first probe shard runs alone;
its worker reports its resident set and the shard's retained row bytes, and
each later shard is cut, contiguously, to fit ``worker_bytes`` at the largest
bytes-per-electron rate seen so far. Shard boundaries never change the join.
"""

import math
import os
import sys
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any

from .._host_limits import process_limit
from .._worker_bootstrap import CpuBackendSpawnContext
from ..transport.host_memory import HostMemoryResourceError
from .history_shards import refuse_unshardable, run_case_from_shards
from .stream_sizing import retained_nbytes

#: Shards per worker: enough for load balance and progress, few enough that
#: each shard's fixed per-process setup stays small next to its transport.
SHARDS_PER_WORKER = 4
#: Electrons in the probe shard, transported alone before the fan-out to
#: measure a worker's resident set and retained bytes per electron.
PROBE_ELECTRONS = 64
#: Peak worker bytes per retained row byte. Growing row buffers hold the old
#: and the 1.5x-grown copy while copying (2.5x the rows), and the returned
#: shard is pickled while its rows are live (2x); 3x covers both with margin.
SHARD_PEAK_FACTOR = 3.0
#: Shards queued per worker beyond the running one, so sizes follow new rates.
_QUEUED_PER_WORKER = 1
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


def _shard_worker_init(limit_bytes: int, threads: int) -> None:
    """Set the worker's native thread and process-RSS ceilings."""
    for name in _NATIVE_THREAD_ENV:
        os.environ[name] = str(threads)
    os.environ["PYRITE_MC_HOST_LIMIT_BYTES"] = str(int(limit_bytes))
    numba = sys.modules.get("numba")
    if numba is None:
        os.environ["NUMBA_NUM_THREADS"] = str(threads)
    else:
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    # The BLAS/OpenMP pools of the already-imported stack read the variables at
    # load, so cap them in place as well.
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=threads)


def _transport_shard(case, start: int, stop: int, core: str) -> tuple[dict[str, Any], int]:
    """A shard's raw rows and the worker's resident set after transporting it."""
    from .history_shards import transport_history_shard

    segments = transport_history_shard(case, start, stop, transport_core=core)
    return segments, _resident_bytes()


def _resident_bytes() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


def fitted_shard_electrons(
    default: int, worker_bytes: int, baseline_bytes: int, bytes_per_electron: float
) -> int:
    """Largest shard, at most ``default``, whose expected peak fits one worker; 0 if none.

    ``baseline_bytes`` is the worker's resident set without shard rows. The
    free budget keeps ``host_headroom_bytes``'s reserve (a tenth, at most
    2 GiB), and each electron is charged ``SHARD_PEAK_FACTOR`` times its
    retained row bytes.
    """
    if bytes_per_electron <= 0:
        return default
    free = int(worker_bytes) - int(baseline_bytes)
    if free <= 0:
        return 0
    free -= min(2 << 30, free // 10)
    return min(default, int(free / (SHARD_PEAK_FACTOR * bytes_per_electron)))


class ShardSizer:
    """Cut one case's population into contiguous shards that fit a worker (#1973).

    The first cut is the probe; every observed shard updates the largest
    retained bytes per electron and worker baseline, and later cuts follow
    :func:`fitted_shard_electrons`. Sizes only shrink, so the default
    ``workers * SHARDS_PER_WORKER`` shard count is a floor.
    """

    def __init__(self, total: int, default: int, worker_bytes: int):
        self.total = int(total)
        self.default = int(default)
        self.worker_bytes = int(worker_bytes)
        self.size = min(self.default, PROBE_ELECTRONS)
        self.fitted = self.default
        self.bytes_per_electron = 0.0
        self.baseline_bytes = 0
        self.ranges: list[tuple[int, int]] = []

    @property
    def exhausted(self) -> bool:
        return bool(self.ranges) and self.ranges[-1][1] >= self.total

    def cut(self) -> tuple[int, int]:
        """The next contiguous electron range."""
        start = self.ranges[-1][1] if self.ranges else 0
        stop = min(self.total, start + self.size)
        self.ranges.append((start, stop))
        return start, stop

    def observe(self, start: int, stop: int, segments: dict[str, Any], resident: int) -> None:
        """Fold one finished shard into the rates; refuse when no shard can fit."""
        rows = retained_nbytes(segments)
        self.bytes_per_electron = max(self.bytes_per_electron, rows / max(stop - start, 1))
        self.baseline_bytes = max(self.baseline_bytes, int(resident) - rows)
        fitted = fitted_shard_electrons(
            self.default, self.worker_bytes, self.baseline_bytes, self.bytes_per_electron
        )
        if fitted < 1:
            raise ValueError(
                f"HostResources worker_memory={self.worker_bytes} B cannot hold a history "
                f"shard: a transport worker holds {self.baseline_bytes} B before shard rows "
                f"and needs about {SHARD_PEAK_FACTOR * self.bytes_per_electron:.0f} B per "
                "electron. Raise worker_memory"
            )
        self.fitted = min(self.fitted, fitted)
        self.size = self.fitted


def _refuse_probe(error: HostMemoryResourceError, worker_bytes: int, electrons: int):
    return ValueError(
        f"HostResources worker_memory={worker_bytes} B cannot transport a "
        f"{electrons}-electron probe shard ({error.phase}: required {error.required_bytes} B, "
        f"available {error.available_bytes} B). Raise worker_memory"
    )


def _shard_pool(workers: int, worker_bytes: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=CpuBackendSpawnContext(),
        initializer=_shard_worker_init,
        initargs=(worker_bytes, 1),
    )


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
    and shard layout for provenance: worker and shard counts, the probe size
    and the smallest fitted ``shard_electrons``. Raises ``ValueError`` naming
    ``worker_memory`` when the probe shard does not fit one worker (before any
    other shard is submitted), or when a finished shard's measured baseline and
    row rate leave no room for one electron.
    """
    from . import _TRANSPORT_PROGRESS

    core = refuse_unshardable(case, transport_core)
    total = max(int(case["Ne"]), int(case["Ne_brem"]))
    default = max(1, math.ceil(total / (workers * SHARDS_PER_WORKER)))
    sizer = ShardSizer(total, default, worker_bytes)
    report = _TRANSPORT_PROGRESS.get()
    parent_limit = None if memory_limit is None else memory_limit - workers * worker_bytes
    shards: dict[int, dict[str, Any]] = {}
    with process_limit(parent_limit):
        pool = _shard_pool(workers, worker_bytes)
        try:
            # The probe runs alone; the fan-out waits for its measured rates.
            pending = {}
            if total > 0:
                pending[pool.submit(_transport_shard, case, *sizer.cut(), core)] = 0
            done = 0
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    index = pending.pop(future)
                    start, stop = sizer.ranges[index]
                    try:
                        segments, resident = future.result()
                    except HostMemoryResourceError as error:
                        if index:
                            raise
                        raise _refuse_probe(error, worker_bytes, stop - start) from error
                    sizer.observe(start, stop, segments, resident)
                    shards[index] = segments
                    done += stop - start
                    if report is not None:
                        report(done, total)
                while not sizer.exhausted and len(pending) < workers * (1 + _QUEUED_PER_WORKER):
                    start, stop = sizer.cut()
                    future = pool.submit(_transport_shard, case, start, stop, core)
                    pending[future] = len(sizer.ranges) - 1
        except BaseException:
            # Running shards finish their range and exit; queued ones never start.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
    with process_limit(memory_limit):
        joined = [shards.pop(index) for index in range(len(sizer.ranges))]
        output = run_case_from_shards(case, joined, transport_core=core)
    record = {
        "cpu_workers": workers,
        "shards": len(sizer.ranges),
        "shard_electrons": sizer.fitted,
        "probe_electrons": sizer.ranges[0][1] - sizer.ranges[0][0] if sizer.ranges else 0,
    }
    return output, record
