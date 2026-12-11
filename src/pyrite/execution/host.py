"""Host CPU and memory settings for one in-process :func:`pyrite.simulate` call (#1956).

:class:`HostResources` is a local scheduling setting, separate from
:class:`pyrite.Numerics`. Opting into shard-summed scoring also binds a
numerical realization that records the shard size in case identity.
Remote and cluster scheduling stay with :class:`pyrite.execution.Executor`.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

from ..units import ureg


def _count(value: Any, name: str, suffix: str = "") -> int:
    """``value`` as a positive ``int`` (NumPy integers allowed, ``bool`` refused)."""
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer{suffix}")
    return int(value)


def _byte_count(value: Any, name: str) -> int | None:
    """``None``, positive ``int`` bytes, ``"8GiB"``-style text or a Pint information quantity."""
    if value is None:
        return None
    if isinstance(value, Integral) and not isinstance(value, bool):
        count = int(value)
    elif isinstance(value, str):
        try:
            count = int(ureg.Quantity(value.replace(" ", "")).to("B").magnitude)
        except Exception as error:
            raise ValueError(
                f"{name} must be bytes or a size like '8GiB'; got {value!r}"
            ) from error
    elif isinstance(value, ureg.Quantity):
        if not value.is_compatible_with("B"):
            raise ValueError(f"{name} must have information units (B, MiB, GiB, ...)")
        count = int(value.to("B").magnitude)
    else:
        raise TypeError(f"{name} must be int bytes, a size string or a pint Quantity")
    if count <= 0:
        raise ValueError(f"{name} must be positive")
    return count


@dataclass(frozen=True, slots=True)
class HostResources:
    """CPU and host-memory use of one in-process :func:`pyrite.simulate` call (experimental).

    Parameters
    ----------
    cpu_workers
        Processes that transport electron histories in parallel. ``1`` (the
        default) is today's single-process run. Above one, the case's histories
        are split into contiguous electron ranges ("history shards", #1387),
        transported in that many CPU-backend worker processes, and joined in
        electron order before spectral scoring in this process. This requires
        an explicit ``Numerics(execution=KernelTuning(transport_core="per-electron"))``:
        the automatic CPU core (lockstep) cannot be split, and per-electron is
        a different Monte Carlo realization of the same physics. The joined
        result equals the single-process per-electron run bit for bit on the
        CPU backend. Fixed-count, scalar-detector cases only.
    threads
        Native threads for this process's parallel kernels (Numba ``prange``
        spectral scoring, BLAS/OpenMP pools, BremsLib). ``None`` keeps the
        process setting (Numba's default is every CPU). Transport workers
        always run one thread each. Shard-summed scoring uses one thread
        per process, including the coordinator.
    memory_limit
        Total host memory this run may admit, in bytes, a ``"16GiB"`` string
        or a Pint quantity. While workers run, this process is held to
        ``memory_limit - cpu_workers * worker_memory`` and each worker to
        ``worker_memory``; afterwards this process gets all of it. The worker
        count is reduced (with a warning) when the limit, or the host's
        available memory, cannot hold the requested workers. ``None``: system
        and cgroup headroom only.
    worker_memory
        Host memory admitted per transport worker. ``None``: the runner's
        transport-worker budget (``PYRITE_MC_PIPELINE_WORKER_MEM_MB``, default
        1536 MiB).
    shard_electrons
        Enable CPU shard-summed scoring using this fixed positive history
        count per shard. Workers score as well as transport. ``None`` uses
        joined scoring. Shard-summed scoring requires the explicit per-electron
        core and an eligible fixed-count, scalar, incoherent case. The shard
        size enters case identity, and each process uses one native thread.

    Notes
    -----
    Limits are admission bounds that PyRITE checks before large host
    allocations and when sizing workers; they make a run fail early, before
    transport, instead of swapping. They are not operating-system limits: for
    a hard cap run under a cgroup (``systemd-run --scope -p MemoryMax=...``),
    which PyRITE also reads. The
    resolved values are recorded in ``Result.provenance["host_execution"]``.
    """

    cpu_workers: int = 1
    threads: int | None = None
    memory_limit: Any = None
    worker_memory: Any = None
    shard_electrons: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "cpu_workers", _count(self.cpu_workers, "cpu_workers"))
        if self.threads is not None:
            object.__setattr__(self, "threads", _count(self.threads, "threads", " or None"))
        object.__setattr__(self, "memory_limit", _byte_count(self.memory_limit, "memory_limit"))
        object.__setattr__(self, "worker_memory", _byte_count(self.worker_memory, "worker_memory"))
        if self.shard_electrons is not None:
            object.__setattr__(
                self, "shard_electrons", _count(self.shard_electrons, "shard_electrons")
            )
        elif self.worker_memory is not None and self.cpu_workers == 1:
            raise ValueError("worker_memory requires cpu_workers > 1 or shard_electrons")
