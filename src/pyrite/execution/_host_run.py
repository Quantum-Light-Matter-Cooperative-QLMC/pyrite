"""Apply :class:`.host.HostResources` to one in-process ``simulate`` call (#1956)."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from .host import HostResources

_OPT_IN = (
    "HostResources(cpu_workers > 1 or shard_electrons set) splits histories, which needs the "
    "per-electron transport core: pass Numerics(execution=KernelTuning("
    "transport_core='per-electron')). It is a different Monte Carlo realization than the "
    "automatic CPU (lockstep) core, so it is never selected implicitly"
)


def check_host_resources(
    resources: HostResources | None,
    *,
    executor: object,
    planar: bool,
    transport_core: str,
    streaming: bool,
) -> None:
    """Refuse an inapplicable request before any transport."""
    if resources is None:
        return
    if not isinstance(resources, HostResources):
        raise TypeError("resources must be a pyrite.execution.HostResources or None")
    if executor is not None:
        raise ValueError("resources= applies to in-process runs; an executor sizes its own workers")
    _check_memory_limit(resources.memory_limit)
    if resources.cpu_workers == 1 and resources.shard_electrons is None:
        return
    if planar:
        raise ValueError("host history shards support scalar Detector runs only")
    if streaming:
        raise ValueError("host history shards cannot combine with streamed scoring")
    if transport_core != "per-electron":
        raise ValueError(f"{_OPT_IN}; got transport_core={transport_core!r}")


def _check_memory_limit(limit: int | None) -> None:
    """A limit at or below this process's resident memory admits nothing: refuse now."""
    if limit is None:
        return
    import psutil

    resident = int(psutil.Process().memory_info().rss)
    if limit <= resident:
        raise ValueError(
            f"memory_limit {limit / 2**20:.0f} MiB is at or below this process's resident "
            f"{resident / 2**20:.0f} MiB; at least that much is required before any run"
        )


@contextmanager
def host_scope(resources: HostResources | None) -> Generator[None]:
    """Thread cap and total memory limit around the whole call."""
    if resources is None:
        yield
        return
    from ..montecarlo._host_limits import native_threads, process_limit

    threads = 1 if resources.shard_electrons is not None else resources.threads
    with native_threads(threads), process_limit(resources.memory_limit):
        yield


def bind_host_realization(resources: HostResources, case: Any) -> Any:
    """Bind the numerical layout before simulation or result identity."""
    if resources.shard_electrons is None:
        return case
    from ..montecarlo.realization import TransportRealization, bind_realization

    return bind_realization(
        case, TransportRealization(reduction="shard-sum", shard_electrons=resources.shard_electrons)
    )


def run_parallel_case(resources: HostResources, case: Any) -> dict[str, Any]:
    """``run_case`` output on admitted workers, with its ``host_execution`` record."""
    from ..montecarlo import run_case
    from ..montecarlo.runner.host_parallel import (
        admitted_workers,
        run_case_parallel,
        worker_budget_bytes,
    )

    worker_bytes = worker_budget_bytes(resources.worker_memory)
    workers = admitted_workers(resources.cpu_workers, worker_bytes, resources.memory_limit)
    if resources.shard_electrons is not None:
        from ..montecarlo.runner.host_shard_scoring import run_local_shard_scored

        output, layout = run_local_shard_scored(
            case, workers=workers, worker_bytes=worker_bytes, memory_limit=resources.memory_limit
        )
        layout["worker_threads"] = 1
    elif workers < 2:
        output = run_case(case, transport_core="per-electron")
        layout = {"cpu_workers": 1, "shards": 1}
    else:
        output, layout = run_case_parallel(
            case,
            transport_core="per-electron",
            workers=workers,
            worker_bytes=worker_bytes,
            memory_limit=resources.memory_limit,
        )
    return {**output, "host_execution": host_record(resources, layout, worker_bytes)}


def host_record(
    resources: HostResources, layout: dict[str, Any] | None = None, worker_bytes: int | None = None
) -> dict[str, Any]:
    """Requested and resolved host settings for result provenance."""
    return {
        "requested_cpu_workers": resources.cpu_workers,
        **(layout or {"cpu_workers": 1, "shards": 1}),
        "threads": 1 if resources.shard_electrons is not None else resources.threads,
        "memory_limit_bytes": resources.memory_limit,
        "worker_memory_bytes": worker_bytes,
    }
