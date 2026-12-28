"""Optional Futures-based Dask scheduling over PyRITE's immutable case inbox.

Nothing in this module imports Dask at import time. Numerical kernels remain
inside the existing `run_cases` driver; Dask dispatches coarse case batches,
not arrays of electrons or photon grid chunks. Checkpoint ownership stays in
`runs.run.run_sweep`'s coordinating process.
"""

from __future__ import annotations

import os
import uuid
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Event, Lock
from typing import Any, Literal

from .._compute import allocation_backend, scheduled_request
from .._device_launch import device_provenance
from .._util.extras import install_hint
from . import _dask_slurm
from ._collection import ArtifactCollection
from ._memory import local_worker_memory
from ._scoring_policy import PLAN_KEY, requested_scoring_policy, require_scoring_policy
from ._worker_artifacts import publish_worker_case, recover_worker_case
from .artifacts import (
    CaseArtifactStore,
    directional_content_key,
    require_coordinator_store,
)
from .inspection import run_provenance
from .model import ResourceRequest, RetryPolicy
from .planning import iter_work_units
from .slurm import _atomic_json, _save_input


@contextmanager
def _native_thread_cap(count: int) -> Generator[None]:
    """Limit a Dask task's Numba team and keep BLAS pools at one (#1395/#1432)."""
    import numba
    from threadpoolctl import threadpool_limits

    previous = numba.get_num_threads()
    numba.set_num_threads(min(count, vars(numba.config)["NUMBA_NUM_THREADS"]))
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        numba.set_num_threads(previous)


def single_native_thread() -> AbstractContextManager[None]:
    """Run a history-shard task with one thread in each native pool."""
    return _native_thread_cap(1)


@dataclass(frozen=True, slots=True)
class DaskConfig:
    """A connected scheduler, local workers, or SLURM-provisioned Dask workers.

    `cluster='existing'` connects through exactly one of `scheduler_address`
    or `scheduler_file`. With `cluster='slurm'`, `workers`/`max_workers`
    count SLURM jobs; each CPU job packs one single-threaded Dask worker
    process per allocated core by default. Set `cpu_threads_per_worker` to
    divide a CPU allocation among fewer workers with wider Numba teams. Each
    process still has one Dask task slot. A GPU job runs one worker labelled
    `GPU=1`. Site settings come from dask-jobqueue configuration, selected
    by `config_name`, plus the `jobqueue` table of cluster keywords; PyRITE
    fields (resources, `partition`, `walltime`) override both. GPU jobs need
    the site's GPU directive there; PyRITE never writes GRES syntax.

    `max_in_flight` bounds outstanding Futures independently of worker count.
    When omitted, use twice the configured worker-process count (the maximum
    for adaptive clusters). Set it explicitly for borrowed/external clusters.
    """

    cluster: Literal["existing", "local", "slurm"] = "local"
    scheduler_address: str | None = None
    workers: int = 2
    cases_per_task: int = 1
    adaptive: bool = False
    max_workers: int | None = None
    partition: str | None = None
    walltime: str | None = None
    poll_seconds: float = 0.1
    max_in_flight: int | None = None
    scheduler_file: str | None = None
    config_name: str | None = None
    jobqueue: dict[str, Any] = field(default_factory=dict, hash=False)
    cpu_threads_per_worker: int = 1

    def __post_init__(self) -> None:
        from .slurm import _WALLTIME, _token

        if self.cluster not in ("existing", "local", "slurm"):
            raise ValueError("cluster must be existing, local, or slurm")
        if self.cluster != "slurm" and (self.config_name is not None or self.jobqueue):
            raise ValueError("config_name and jobqueue apply only to cluster='slurm'")
        object.__setattr__(self, "jobqueue", _dask_slurm.normalize_jobqueue(self.jobqueue))
        if self.cluster == "local" and (self.adaptive or self.partition is not None):
            raise ValueError("local Dask cluster does not support adaptive SLURM scaling")
        if self.cluster != "slurm" and self.adaptive:
            raise ValueError("adaptive scaling requires cluster='slurm'")
        limits = {
            "workers": (self.workers, 1),
            "cpu_threads_per_worker": (self.cpu_threads_per_worker, 1),
            "cases_per_task": (self.cases_per_task, 1),
            "max_workers": (
                self.workers if self.max_workers is None else self.max_workers,
                self.workers,
            ),
            "max_in_flight": (1 if self.max_in_flight is None else self.max_in_flight, 1),
        }
        for name, (value, minimum) in limits.items():
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        self._validate_connection()
        _token("partition", self.partition)
        _token("config_name", self.config_name)
        if self.walltime is not None and not _WALLTIME.fullmatch(self.walltime):
            raise ValueError("invalid Dask SLURM walltime")
        if not isinstance(self.poll_seconds, (int, float)) or self.poll_seconds <= 0:
            raise ValueError("poll_seconds must be positive")

    def _validate_connection(self) -> None:
        """Check the settings that depend on cluster ownership."""
        if self.cpu_threads_per_worker > 1 and self.cluster != "slurm":
            raise ValueError("cpu_threads_per_worker > 1 requires cluster='slurm'")
        given = [v for v in (self.scheduler_address, self.scheduler_file) if v is not None]
        if self.cluster != "existing":
            if given:
                raise ValueError("scheduler_address/scheduler_file apply only to existing clusters")
            return
        if len(given) != 1 or not all(isinstance(v, str) and v for v in given):
            raise ValueError(
                "existing Dask cluster requires exactly one of scheduler_address or scheduler_file"
            )


def _validate_worker_gpu(resources: Mapping[str, Any]) -> dict | None:
    """Check external workers too, before they can publish artifacts."""
    request = scheduled_request(resources.get("accelerator", "any"), resources["gpu_count"])
    if request == "cpu":
        return None
    expected = allocation_backend(
        request, os.environ, require_slurm=bool(os.environ.get("SLURM_JOB_ID"))
    )
    return device_provenance(expected)


def _partition_worker_records(
    store: CaseArtifactStore, records: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate committed artifacts and retain only incomplete records for dispatch."""
    pending = []
    refs = []
    for r in records:
        prior = recover_worker_case(store, r)
        if prior is not None:
            refs.append({"index": r["index"], "reference": asdict(prior)})
        else:
            pending.append(r)
    return pending, refs


def _worker_run_unit(run_dir: str, unit_index: int) -> list[dict[str, Any]]:
    """Dask worker entry point: only references cross the scheduler network.

    Stage case payloads on shared disk, not in Dask scheduler messages. If a
    worker crashes after publishing one case, its immutable output survives.
    """
    from ..checkpoints import _checkpoint_io

    root = Path(run_dir)
    plan = __import__("json").loads((root / "plan.json").read_text(encoding="utf-8"))
    if plan.get("format") != "pyrite.dask.v1" or not 0 <= unit_index < plan["tasks"]:
        raise ValueError("invalid Dask staged unit")
    require_scoring_policy(plan)
    records = _checkpoint_io.load(str(root / "inputs" / f"{unit_index}.h5"))["cases"]
    expected_start = unit_index * plan["cases_per_task"]
    if not records or [r["index"] for r in records] != list(
        range(expected_start, expected_start + len(records))
    ):
        raise ValueError("invalid Dask unit ordering")
    store = CaseArtifactStore(plan["artifact_root"])
    resources = plan["resources"]
    device = _validate_worker_gpu(resources)
    if device is not None:
        _atomic_json(root / "devices" / f"{unit_index}-{uuid.uuid4().hex}.json", device)
    from ..montecarlo import run_cases

    pending, refs = _partition_worker_records(store, records)

    def publish(i, case, out):
        if out is None:
            raise RuntimeError("Dask worker returned no scalar output")
        record = pending[i]
        ref = publish_worker_case(
            store,
            record,
            case,
            out,
            missing_directional_error="Dask worker omitted requested directional output",
        )
        refs.append({"index": record["index"], "reference": asdict(ref)})

    if pending:
        kwargs = {}
        if any(r.get("direction_key") is not None for r in pending):
            kwargs["observation_directions"] = [r.get("directions") for r in pending]
        # Prevent nested BLAS fan-out when a Dask worker already owns its
        # allocated CPU/GPU resources. PyRITE's usual local multiprocessing
        # stays untouched; distributed tasks use serial local dispatch.
        with _native_thread_cap(plan.get("numba_threads_per_task", 1)):
            run_cases(
                [r["case"] for r in pending],
                callback=publish,
                progress=False,
                keep_results=False,
                max_workers=0 if resources["gpu_count"] else plan["local_workers"],
                engine="gpu" if resources["gpu_count"] else "cpu",
                **kwargs,
            )
    if len(refs) != len(records):
        raise RuntimeError("Dask worker did not publish all cases")
    return refs


def _report_units(on_activity, completed, total, outstanding_cases, attempt):
    """Only receipt-validated work counts as complete, including after a retry."""
    if on_activity is not None:
        on_activity(
            {
                "phase": "dask_progress",
                "case": None,
                "completed_work_units": completed,
                "total_work_units": total,
                "in_flight_case_count": outstanding_cases,
                "attempt": attempt,
            }
        )


class DaskExecutor:
    """Coordinator-owned Dask Futures submission, retries, and cancellation.

    `client` may be supplied by notebooks or tests; in that case it is borrowed
    and never closed by the executor. Otherwise the configured cluster/client
    is created during `execute` and closed afterward.
    """

    def __init__(
        self,
        artifact_store: CaseArtifactStore,
        case_key: Callable[[Any], str],
        *,
        resources: ResourceRequest | None = None,
        config: DaskConfig | None = None,
        retry_policy: RetryPolicy | None = None,
        client: Any = None,
    ) -> None:
        self.store = artifact_store
        self.case_key = case_key
        self.resources = resources or ResourceRequest()
        self.config = config or DaskConfig()
        self.retry_policy = retry_policy or RetryPolicy()
        self._client = client
        self._cancelled = Event()
        self._running = Event()
        self._lock = Lock()
        self._futures: list[Any] = []
        self.last_run_dir: Path | None = None

    def cancel(self) -> bool:
        if not self._running.is_set():
            return False
        self._cancelled.set()
        with self._lock:
            futures = list(self._futures)
        if self._client is not None:
            self._client.cancel(futures)
        return True

    def _open_client(self):
        try:
            from distributed import Client, LocalCluster
        except ImportError as exc:
            raise RuntimeError(
                f"Dask scheduling needs distributed. {install_hint('dask')}"
            ) from exc
        cfg = self.config
        if cfg.cluster == "existing":
            if cfg.scheduler_file is not None:
                return Client(scheduler_file=str(Path(cfg.scheduler_file).expanduser())), None
            return Client(cfg.scheduler_address), None
        if cfg.cluster == "local":
            import dask

            # Dask's default splits the host's RAM, ignoring the batch job's limit.
            limit = local_worker_memory(cfg.workers, self.resources.memory_bytes)
            with dask.config.set(_dask_slurm.worker_malloc_override()):
                cluster = LocalCluster(
                    n_workers=cfg.workers,
                    threads_per_worker=1,
                    processes=True,
                    memory_limit=limit,
                    env={"PYRITE_MC_BACKEND": "cpu"},
                )
            return Client(cluster), cluster
        kwargs = self._slurm_cluster_kwargs()
        from dask_jobqueue import SLURMCluster

        cluster = SLURMCluster(**kwargs)
        # Fixed-size clusters adapt between equal bounds so jobs retired by
        # walltime/--lifetime are resubmitted instead of leaving work stranded.
        cluster.adapt(minimum_jobs=cfg.workers, maximum_jobs=self._max_jobs())
        return Client(cluster), cluster

    def _slurm_cluster_kwargs(self) -> dict[str, Any]:
        try:
            import dask_jobqueue  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                f"SLURM worker provisioning needs dask-jobqueue. {install_hint('dask')}"
            ) from exc
        return _dask_slurm.cluster_kwargs(self.config, self.resources)

    def _max_jobs(self) -> int:
        cfg = self.config
        return (cfg.max_workers or cfg.workers) if cfg.adaptive else cfg.workers

    def _processes_per_job(self) -> int:
        if self.config.cluster != "slurm":
            return 1
        return _dask_slurm.processes_per_job(self.resources, self.config.cpu_threads_per_worker)

    def topology(self) -> dict[str, Any]:
        """Requested worker layout: allocations and Dask worker processes in each."""
        per_job = self._processes_per_job()
        threads = {"slurm": self.resources.cpu_cores if self.resources.gpu_count else 1, "local": 1}
        return {
            "cluster": self.config.cluster,
            "max_allocations": self._max_jobs(),
            "worker_processes_per_allocation": per_job,
            "threads_per_worker_process": threads.get(self.config.cluster),
            "numba_threads_per_task": self.config.cpu_threads_per_worker,
            "max_worker_processes": self._max_jobs() * per_job,
        }

    def _completed_units(
        self, run_dir: Path, pending: Sequence[int], resources: dict[str, int]
    ) -> Generator[tuple[int, Any]]:
        """Refill a bounded Future window as results are consumed.

        Retire completed Futures immediately. Closing the iterator cancels
        outstanding submissions, including after a coordinator callback fails.
        """
        from distributed import as_completed

        cfg = self.config
        limit = cfg.max_in_flight or 2 * self._max_jobs() * self._processes_per_job()
        remaining = deque(pending)
        active: dict[Any, int] = {}
        completed = as_completed()
        assert self._client is not None
        try:
            while remaining or active:
                while remaining and len(active) < limit and not self._cancelled.is_set():
                    unit = remaining.popleft()
                    with self._lock:
                        if self._cancelled.is_set():
                            break
                        future = self._client.submit(
                            _worker_run_unit, str(run_dir), unit, pure=False, resources=resources
                        )
                        active[future] = unit
                        self._futures.append(future)
                    completed.add(future)
                if self._cancelled.is_set():
                    break
                future = next(completed)
                unit = active.pop(future)
                with self._lock:
                    self._futures.remove(future)
                try:
                    yield unit, future
                finally:
                    future.release()
        finally:
            if active:
                self._client.cancel(list(active))
                for future in active:
                    future.release()
            with self._lock:
                self._futures.clear()

    def validate_artifact_store(self, artifact_store: CaseArtifactStore | None) -> None:
        """Require the sweep to read the inbox this executor's workers publish to."""
        require_coordinator_store(self.store, artifact_store)

    def validate_run_options(self, options: Mapping[str, Any]) -> None:
        """Reject unsupported options or configuration before any sweep effect."""
        self._validate_options(options)
        self._validate_configuration()

    def _validate_configuration(self) -> None:
        if not self.store.root.is_absolute():
            raise ValueError("artifact_root must be an absolute shared filesystem path")
        if self.resources.gpu_count > 1:
            raise ValueError("Dask supports at most one GPU per worker")
        if self.resources.gpu_count and self.resources.accelerator not in ("any", "cuda", "rocm"):
            raise ValueError("Dask GPU requires any, cuda, or rocm accelerator")
        if self.resources.gpu_count and self.config.cluster == "local":
            raise ValueError("local Dask cluster has no GPU isolation; use existing scheduler")
        if self.config.cpu_threads_per_worker > 1 and self._client is not None:
            raise ValueError("cpu_threads_per_worker > 1 requires PyRITE-managed SLURM workers")
        if self.config.cluster == "local" and self._client is None:
            # A request above the job's memory allocation fails before staging.
            local_worker_memory(self.config.workers, self.resources.memory_bytes)
        if self.config.cluster == "slurm" and self._client is None:
            # Unknown keywords, a missing config_name section, or a GPU job
            # without a site GPU directive fail here, before staging.
            self._slurm_cluster_kwargs()

    def _validate_options(self, options: Mapping[str, Any]) -> None:
        supported = {
            "max_workers",
            "progress",
            "keep_results",
            "on_timing",
            "on_activity",
            "should_stop",
            "engine",
            "transport_only",
            "observation_directions",
            "trajectory_capture",
        }
        if set(options) - supported:
            raise ValueError(f"Dask unsupported run options: {sorted(set(options) - supported)}")
        if options.get("should_stop") is not None:
            raise ValueError("Dask executor does not yet support bounded execution")
        if options.get("transport_only") or options.get("trajectory_capture") is not None:
            raise ValueError("Dask executor does not support transport_only or trajectory_capture")
        if options.get("engine") not in (None, "auto"):
            raise ValueError("Dask work engine is derived from resource request")
        if options.get("max_workers") not in (None, 0):
            raise ValueError("Dask executor owns parallelism; do not set max_workers")

    def runtime_plan(self, cases: Sequence[Any], max_workers: int | None = None) -> dict[str, Any]:
        """Describe the configured cluster; coordinator devices play no part in it."""
        cfg = self.config
        topology = self.topology()
        return {
            "engine": "dask",
            "requested_workers": max_workers,
            "effective_workers": topology["max_worker_processes"],
            "worker_processes_per_allocation": topology["worker_processes_per_allocation"],
            "numba_threads_per_task": topology["numba_threads_per_task"],
            "cases_per_task": cfg.cases_per_task,
            "work_units": (len(cases) + cfg.cases_per_task - 1) // cfg.cases_per_task,
            "cpu_cores_per_task": self.resources.cpu_cores,
            "gpu_count_per_task": self.resources.gpu_count,
        }

    def _stage_inputs(
        self, run_dir: Path, cases: Sequence[Any], directions: Sequence[Any] | None
    ) -> tuple[list[str], list[Any]]:
        """Freeze ordered case inputs and the identity expected from each worker."""
        cfg = self.config
        n = len(cases)
        units = iter_work_units(
            cases,
            cases_per_unit=cfg.cases_per_task,
            resources=self.resources,
            case_key=self.case_key,
        )
        keys: list[str] = [""] * n
        expected_directions: list[Any] = [None] * n
        for ui, unit in enumerate(units):
            batch = []
            assert unit.case_keys is not None
            for index, key in zip(range(unit.start, unit.stop), unit.case_keys, strict=True):
                self.store.path_for(cases[index]["crystal"], key)
                keys[index] = key
                row = {"index": index, "case": dict(cases[index]), "content_key": key}
                if directions is not None and directions[index] is not None:
                    row["direction_key"] = directional_content_key(key, directions[index])
                    row["directions"] = directions[index]
                    expected_directions[index] = directions[index]
                batch.append(row)
            _save_input(run_dir / "inputs" / f"{ui}.h5", batch)
        return keys, expected_directions

    def execute(self, cases: Sequence[Any], *, callback=None, **options: Any) -> list[Any]:
        self._validate_options(options)
        directions = options.get("observation_directions")
        if directions is not None and len(directions) != len(cases):
            raise ValueError("observation_directions must align with cases")
        n = len(cases)
        if n == 0:
            return []
        if self._running.is_set():
            raise RuntimeError("Dask executor already running")
        self._validate_configuration()
        cfg = self.config
        unit_count = (n + cfg.cases_per_task - 1) // cfg.cases_per_task
        run_dir = self.store.root / ".execution-jobs" / f"dask-{uuid.uuid4().hex}"
        self.last_run_dir = run_dir
        keys, expected_directions = self._stage_inputs(run_dir, cases, directions)
        scoring_policy = {PLAN_KEY: requested_scoring_policy()}
        _atomic_json(
            run_dir / "plan.json",
            {
                "format": "pyrite.dask.v1",
                "cases_per_task": cfg.cases_per_task,
                "tasks": unit_count,
                "artifact_root": str(self.store.root),
                "resources": asdict(self.resources),
                "local_workers": 0,
                "numba_threads_per_task": cfg.cpu_threads_per_worker,
                **scoring_policy,
            },
        )
        _atomic_json(
            run_dir / "execution.json",
            run_provenance("dask", resources=self.resources, config=cfg, topology=self.topology())
            | scoring_policy,
        )
        self._cancelled.clear()
        self._running.set()
        managed_client = self._client is None
        cluster = None
        state = "failed"
        try:
            _report_units(options.get("on_activity"), 0, unit_count, n, 1)
            if managed_client:
                self._client, cluster = self._open_client()
            assert self._client is not None
            results = self._collect_results(
                run_dir,
                cases,
                keys,
                expected_directions,
                unit_count,
                callback=callback,
                options=options,
            )
            state = "completed"
            return results
        finally:
            with self._lock:
                self._futures.clear()
            self._running.clear()
            _atomic_json(
                run_dir / "execution.json",
                run_provenance(
                    "dask",
                    resources=self.resources,
                    config=cfg,
                    topology=self.topology(),
                    state="cancelled" if self._cancelled.is_set() else state,
                )
                | scoring_policy,
            )
            if managed_client and self._client is not None:
                self._client.close()
                self._client = None
            if cluster is not None:
                cluster.close()

    def _collect_results(
        self,
        run_dir: Path,
        cases: Sequence[Any],
        keys: list[str],
        expected_directions: list[Any],
        unit_count: int,
        *,
        callback,
        options: Mapping[str, Any],
    ) -> list[Any]:
        """Submit pending units and deliver verified artifacts, including partial successes."""
        collection = ArtifactCollection(
            self.store,
            cases,
            keys,
            self.config.cases_per_task,
            unit_count,
            callback=callback,
            expected_directions=expected_directions,
            keep_results=options.get("keep_results", True),
        )
        on_activity = options.get("on_activity")
        # Dask resource constraints are *in addition* to actual device
        # visibility/affinity; GPU scheduling requires explicit annotations.
        dask_resources = {"GPU": self.resources.gpu_count} if self.resources.gpu_count else {}

        for attempt in range(1, self.retry_policy.max_attempts + 1):
            if self._cancelled.is_set():
                break
            with closing(
                self._completed_units(run_dir, collection.pending_units(), dask_resources)
            ) as completed:
                for unit, fut in completed:
                    try:
                        fut.result()
                    except Exception as exc:
                        collection.failures[unit] = f"work unit {unit}: {type(exc).__name__}: {exc}"
                    # Even a worker that failed before returning may have
                    # published valid case artifacts on shared disk.
                    collection.deliver(unit)
                    _report_units(
                        on_activity,
                        collection.completed_units,
                        unit_count,
                        collection.in_flight,
                        attempt,
                    )
            for unit in collection.pending_units():
                collection.deliver(unit)
            if self._cancelled.is_set() or collection.complete:
                break
            if on_activity is not None and attempt < self.retry_policy.max_attempts:
                on_activity(
                    {
                        "phase": "dask_retry",
                        "case": None,
                        "attempt": attempt + 1,
                        "pending_work_units": collection.pending_units(),
                    }
                )
        if self._cancelled.is_set():
            raise RuntimeError(
                f"Dask execution cancelled; {len(collection.delivered)}/{len(cases)} cases committed"
            )
        if not collection.complete:
            raise RuntimeError(
                f"Dask exhausted retries: {collection.pending_units()}; errors={collection.failures}"
            )
        if on_activity is not None:
            on_activity({"phase": "idle", "case": None, "in_flight_case_count": 0})
        return collection.results
