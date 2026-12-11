"""dask-jobqueue site configuration for SLURM-provisioned Dask workers.

PyRITE owns scheduling semantics: worker packing, resources, partition,
walltime, worker lifetime and GPU resource labels. Everything site-specific
(account, QoS, constraints, GRES, prologue, interface, local disk, Python)
comes from dask-jobqueue's own configuration (``~/.config/dask/*.yaml``,
``/etc/dask/*.yaml``, selected by ``config_name``) or from a profile's
``jobqueue`` table, which is forwarded to the cluster constructor verbatim.
Nothing here imports Dask at import time.
"""

from __future__ import annotations

import inspect
import re
import shlex
import sys
from collections.abc import Mapping
from typing import Any

from .._compute import AUTO_GPU, scheduled_request
from ._launch import gpu_launch

# The cluster/job constructors take these from PyRITE fields or internals; a
# ``jobqueue`` table that sets them would silently disagree with the plan.
RESERVED_KEYS = frozenset(
    {
        "cores",
        "processes",
        "n_workers",
        "job_cls",
        "config_name",
        "scheduler",
        "scheduler_cls",
        "loop",
        "asynchronous",
    }
)
#: Dask's nanny spawns workers with ``MALLOC_TRIM_THRESHOLD_=65536``
#: (``distributed.nanny.pre-spawn-environ``). Setting any glibc ``M_*`` threshold
#: freezes its mmap threshold at 128 KiB, so every multi-MiB NumPy temporary of
#: spectrum scoring is a fresh mapping, faulted and zeroed on each pass: one
#: process scored a shard 3.5x slower with 400x the kernel time (#1395).
_TRIM_KEY = "distributed.nanny.pre-spawn-environ.MALLOC_TRIM_THRESHOLD_"
_DASK_TRIM_DEFAULT = "65536"
_INHERIT = "DASK_INTERNAL_INHERIT_CONFIG"
_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_WALLTIME = re.compile(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?\Z")
_GPU_DIRECTIVE = re.compile(r"(?:^|\s)(?:--gres|--gpus(?:-per-[a-z]+)?|-G)(?:[=\s]|$)")
_GPU_ERROR = (
    "Dask SLURM GPU provisioning requires site-specific device isolation; add the "
    "site's GPU directive (for example '--gres=gpu:1') to job_extra_directives in the "
    "profile's jobqueue table or dask config section, or connect to a preconfigured "
    "GPU scheduler instead"
)


def _plain(value: Any, path: str) -> Any:
    """Deep-copy a TOML value, refusing types JSON provenance cannot record."""
    if isinstance(value, str):
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValueError(f"jobqueue.{path} must not contain control characters")
        return value
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item, f"{path}[]") for item in value]
    if isinstance(value, Mapping):
        return {str(k): _plain(v, f"{path}.{k}") for k, v in value.items()}
    raise ValueError(f"jobqueue.{path} has unsupported type {type(value).__name__}")


def normalize_jobqueue(table: Any) -> dict[str, Any]:
    """Return constructor keywords: hyphenated dask-config spellings become underscores."""
    if not isinstance(table, Mapping):
        raise ValueError("jobqueue must be a table of dask-jobqueue cluster keywords")
    normalized: dict[str, Any] = {}
    for key, value in table.items():
        if not isinstance(key, str) or _KEY.fullmatch(key) is None:
            raise ValueError(f"invalid jobqueue key {key!r}")
        name = key.replace("-", "_")
        if name in normalized:
            raise ValueError(f"duplicate jobqueue key {key!r}")
        if name in RESERVED_KEYS:
            raise ValueError(
                f"jobqueue.{key} is set by PyRITE "
                "(cores/processes from resources; config_name is a dask field)"
            )
        normalized[name] = _plain(value, key)
    return normalized


def walltime_seconds(text: Any) -> int | None:
    """SLURM time limit in seconds, or None when absent or not a SLURM duration."""
    if not isinstance(text, str) or (match := _WALLTIME.fullmatch(text.strip())) is None:
        return None
    days, first, second, third = match.groups()
    if days is not None:  # D-H[:M[:S]]
        return ((int(days) * 24 + int(first)) * 60 + int(second or 0)) * 60 + int(third or 0)
    if third is not None:  # H:M:S
        return (int(first) * 60 + int(second)) * 60 + int(third)
    if second is not None:  # M:S
        return int(first) * 60 + int(second)
    return int(first) * 60  # M


def lifetime_args(walltime: Any) -> list[str]:
    """Retire workers gracefully before SLURM kills them at walltime.

    The stagger is 5 % of walltime (at most 5 min) so packed workers do not
    all leave at once; the margin before walltime is 10 % (1-15 min) plus the
    stagger. Short or unparseable walltimes get no lifetime.
    """
    seconds = walltime_seconds(walltime)
    if seconds is None:
        return []
    stagger = min(300, seconds // 20)
    lifetime = seconds - min(900, max(60, seconds // 10)) - stagger
    if lifetime < 60:
        return []
    return ["--lifetime", f"{lifetime}s", "--lifetime-stagger", f"{stagger}s"]


def processes_per_job(resources: Any, cpu_threads_per_worker: int = 1) -> int:
    """Dask worker processes in one SLURM allocation."""
    if resources.gpu_count:
        if cpu_threads_per_worker != 1:
            raise ValueError("cpu_threads_per_worker > 1 requires a CPU allocation")
        return 1
    processes, remainder = divmod(resources.cpu_cores, cpu_threads_per_worker)
    if remainder:
        raise ValueError("cpu_threads_per_worker must divide the allocation's cpu_cores")
    return processes


def _accepted_keywords() -> set[str]:
    from dask_jobqueue.core import Job, JobQueueCluster
    from dask_jobqueue.slurm import SLURMJob

    names: set[str] = set()
    for function in (JobQueueCluster.__init__, SLURMJob.__init__, Job.__init__):
        names.update(
            name
            for name, parameter in inspect.signature(function).parameters.items()
            if name != "self"
            and parameter.kind not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL)
        )
    return names - RESERVED_KEYS


def worker_malloc_override() -> dict[str, Any]:
    """Dask config that spawns nanny workers without Dask's stock malloc trim (#1395).

    Empty when the value is not Dask's default, so a deliberate site or user
    setting is kept. ``None`` drops the variable; glibc then keeps its dynamic
    mmap threshold.
    """
    import dask

    value = dask.config.get(_TRIM_KEY, None)
    return {_TRIM_KEY: None} if str(value) == _DASK_TRIM_DEFAULT else {}


def worker_malloc_prologue() -> list[str]:
    """Job-script lines applying :func:`worker_malloc_override` to remote nannies.

    A SLURM worker reads its own node's Dask config, so the override travels as
    inherited config, which keeps the variable's case (``DASK_*`` keys do not).
    """
    import dask

    if not worker_malloc_override():
        return []
    nested = {"distributed": {"nanny": {"pre-spawn-environ": {"MALLOC_TRIM_THRESHOLD_": None}}}}
    return [f"export {_INHERIT}={shlex.quote(dask.config.serialize(nested))}"]


def _flag_present(args: list[Any], flag: str) -> bool:
    return any(str(arg) == flag or str(arg).startswith(f"{flag}=") for arg in args)


def _worker_packing(config: Any, resources: Any, worker_args: list[Any]) -> dict[str, int]:
    """Keep one Dask slot per CPU process and reserve space for native teams."""
    threads = config.cpu_threads_per_worker
    processes = processes_per_job(resources, threads)
    if threads == 1:
        return {"cores": resources.cpu_cores, "processes": processes}
    if any(_flag_present(worker_args, flag) for flag in ("--nthreads", "--nworkers", "--nprocs")):
        raise ValueError("cpu_threads_per_worker owns the Dask worker count and task slots")
    return {"cores": processes, "processes": processes, "job_cpu": resources.cpu_cores}


def cluster_kwargs(config: Any, resources: Any) -> dict[str, Any]:
    """Keywords for ``SLURMCluster``: site table/config, then PyRITE fields on top.

    Raises ``ValueError`` before any job is submitted for keywords the installed
    cluster class does not accept, a missing ``config_name`` section, or a GPU
    request without a site GPU directive.
    """
    import dask
    from dask_jobqueue.slurm import SLURMJob

    unknown = set(config.jobqueue) - _accepted_keywords()
    if unknown:
        raise ValueError(f"jobqueue keys not accepted by SLURMCluster: {sorted(unknown)}")
    section = config.config_name or SLURMJob.default_config_name()
    if dask.config.get(f"jobqueue.{section}", None) is None:
        raise ValueError(f"dask config has no jobqueue.{section} section (config_name)")

    def effective(key: str) -> Any:
        if key in config.jobqueue:
            return config.jobqueue[key]
        return dask.config.get(f"jobqueue.{section}.{key.replace('_', '-')}", None)

    kwargs = dict(config.jobqueue)
    if config.config_name:
        kwargs["config_name"] = config.config_name
    if resources.memory_bytes:
        kwargs["memory"] = f"{max(1, resources.memory_bytes // 1024**2)}MiB"
    elif effective("memory") is None:
        kwargs["memory"] = "4GiB"
    if config.partition:
        kwargs["queue"] = config.partition
    if config.walltime:
        kwargs["walltime"] = config.walltime
    worker_args = list(effective("worker_extra_args") or [])
    kwargs.update(_worker_packing(config, resources, worker_args))
    if resources.gpu_count:
        directives = [*(effective("job_extra_directives") or []), *(effective("job_extra") or [])]
        if not any(_GPU_DIRECTIVE.search(str(d)) for d in directives):
            raise ValueError(_GPU_ERROR)
        if not _flag_present(worker_args, "--resources"):
            worker_args += ["--resources", f"GPU={resources.gpu_count}"]
    if not _flag_present(worker_args, "--lifetime"):
        worker_args += lifetime_args(kwargs.get("walltime") or effective("walltime"))
    kwargs["worker_extra_args"] = worker_args
    _add_malloc_prologue(kwargs, effective)
    _add_compute_prologue(kwargs, effective, resources)
    return kwargs


def _add_malloc_prologue(kwargs: dict[str, Any], effective) -> None:
    """Append :func:`worker_malloc_prologue` to the site prologue, unless it sets its own."""
    key = "env_extra" if effective("env_extra") is not None else "job_script_prologue"
    site = list(effective(key) or [])
    if any(_INHERIT in str(line) for line in site):
        return
    extra = worker_malloc_prologue()
    if extra:
        kwargs[key] = [*site, *extra]


def _add_compute_prologue(kwargs: dict[str, Any], effective, resources: Any) -> None:
    """Validate the job before the nanny can advertise GPU resources."""
    key = "env_extra" if effective("env_extra") is not None else "job_script_prologue"
    site = kwargs.get(key, effective(key) or [])
    request = scheduled_request(resources.accelerator, resources.gpu_count)
    if request == "cpu":
        kwargs[key] = [*site, "export PYRITE_MC_BACKEND=cpu"]
        return
    python = effective("python") or sys.executable
    launch = gpu_launch(request, python)
    worker_python = '"$pyrite_python"' if request == AUTO_GPU else shlex.quote(python)
    if request == AUTO_GPU:
        kwargs["python"] = worker_python
    kwargs[key] = [
        *site,
        *launch,
        f'{worker_python} -m pyrite._device_launch "$pyrite_backend" || exit 1',
    ]
