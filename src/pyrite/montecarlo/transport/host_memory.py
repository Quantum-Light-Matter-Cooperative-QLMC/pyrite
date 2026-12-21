"""Admission and demand-sized host output buffers for charged-particle transport.

The per-electron transport drivers know the number of *emitted* rows only after
running a batch/round. ``max_steps`` is a termination ceiling, not a reasonable
allocation size. Grow physical host output from emitted rows instead of reserving
``Ne * max_steps`` in a potentially overcommitted Linux process.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import psutil

from ..._backend import BackendResourceError
from ..._util.env import env_value
from .._host_limits import scoped_limit_bytes

#: ``reserve_or_raise`` phase of lockstep's fixed ``Ne * max_steps`` row buffers.
LOCKSTEP_RESERVATION_PHASE = "lockstep retained transport output"


class HostMemoryResourceError(BackendResourceError):
    """A retained transport allocation cannot fit the effective host budget."""

    def __init__(self, phase: str, required_bytes: int, available_bytes: int):
        self.phase = phase
        self.required_bytes = int(required_bytes)
        self.available_bytes = int(available_bytes)
        super().__init__(
            f"host memory admission: phase={phase}; required={required_bytes} bytes "
            f"({required_bytes / 2**20:.2f} MiB, {required_bytes / 2**30:.2f} GiB), "
            f"available={available_bytes} bytes "
            f"({available_bytes / 2**20:.2f} MiB, {available_bytes / 2**30:.2f} GiB). "
            "Reduce histories or retained "
            "trajectory output, use bounded consumption when supported (#611), "
            "or request a larger enforced memory limit. No histories were truncated."
        )

    def __reduce__(self):
        # Worker processes raise this; the default reduction replays only the message.
        return type(self), (self.phase, self.required_bytes, self.available_bytes)


#: cgroup v2 mount and this process's membership file; test seams.
_CGROUP_ROOT = "/sys/fs/cgroup"
_PROC_SELF_CGROUP = "/proc/self/cgroup"
_PROC_MEMINFO = "/proc/meminfo"
_PROC_SELF_STATM = "/proc/self/statm"

# Threaded admission samples headroom on every array claim, under the ledger
# lock (#1602). Opening a file and decoding it through ``pathlib``/``psutil``
# cost 70-150 us of GIL-held Python per sample; reusing one descriptor per
# file and re-reading it from offset 0 still returns fresh kernel values.
_FDS: dict[str, int] = {}
_FDS_LOCK = Lock()


def _forget_descriptors() -> None:
    # A forked child must neither share nor close the parent's descriptors.
    global _FDS_LOCK
    _FDS.clear()
    _FDS_LOCK = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_descriptors)


def _read_bytes(path: str) -> bytes:
    """Fresh contents of a small procfs/cgroupfs file through a cached descriptor.

    procfs and kernfs regenerate a file at offset 0, so ``pread`` sees current
    values. Raise ``OSError`` like ``open`` when the file cannot be read.
    """
    if not hasattr(os, "pread"):
        raise OSError(f"procfs descriptor reads are unavailable: {path}")
    fd = _FDS.get(path)
    if fd is None:
        opened = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        with _FDS_LOCK:
            fd = _FDS.setdefault(path, opened)
        if fd != opened:
            os.close(opened)
    chunks = []
    offset = 0
    while chunk := os.pread(fd, 65536, offset):
        chunks.append(chunk)
        offset += len(chunk)
    return b"".join(chunks)


def _keyed_int(text: bytes, key: bytes) -> int | None:
    """The first integer after ``key`` at the start of a line, or ``None``."""
    at = (b"\n" + text).find(b"\n" + key)
    if at < 0:
        return None
    return int(text[at + len(key) :].split(None, 1)[0])


def _mem_available_bytes() -> int:
    """``MemAvailable``; psutil off Linux or on an unexpected ``/proc``."""
    try:
        kib = _keyed_int(_read_bytes(_PROC_MEMINFO), b"MemAvailable:")
    except (OSError, ValueError):
        kib = None
    if kib is None:
        return int(psutil.virtual_memory().available)
    return kib * 1024


def _process_rss_bytes() -> int:
    """Resident set size from ``statm``; psutil off Linux."""
    try:
        pages = int(_read_bytes(_PROC_SELF_STATM).split(None, 2)[1])
    except (OSError, ValueError, IndexError):
        return int(psutil.Process().memory_info().rss)
    return pages * os.sysconf("SC_PAGE_SIZE")


@lru_cache(maxsize=8)
def _cgroup_candidate_dirs(root: str, membership: str) -> tuple[tuple[Path, str], ...]:
    """Root and ancestors of this cgroup with their ``memory.max`` paths, cached.

    The topology walk is pure-Python ``pathlib`` work that dominated each
    headroom sample, and threaded admission samples headroom on every claim.
    Only the topology is cached: limits and usage are re-read every call.
    """
    top = Path(root)
    # Most containerized/HPC processes see their current cgroup mounted at
    # /sys/fs/cgroup; on other hosts the /proc/self/cgroup suffix is visible.
    bases = [top]
    for line in membership.splitlines():
        if line.startswith("0::"):
            child = top / line.split("::", 1)[1].lstrip("/")
            if child.is_dir():
                bases.insert(0, child)
    candidate_dirs = set()
    for base in bases:
        current = base
        while current == top or top in current.parents:
            candidate_dirs.add(current)
            if current == top:
                break
            current = current.parent
    return tuple((folder, str(folder / "memory.max")) for folder in candidate_dirs)


def _cgroup_limits() -> list[tuple[int, Path]]:
    """``(memory.max, folder)`` for each limited visible cgroup v2 ancestor."""
    root = Path(_CGROUP_ROOT)
    if not root.exists():
        return []
    try:
        membership = _read_bytes(_PROC_SELF_CGROUP).decode()
    except (OSError, UnicodeDecodeError):
        membership = ""
    limits = []
    for folder, max_file in _cgroup_candidate_dirs(str(root), membership):
        try:
            raw = _read_bytes(max_file).strip()
            if raw != b"max":
                limits.append((int(raw), folder))
        except (OSError, ValueError):
            continue
    return limits


def _cgroup_limit_bytes() -> int | None:
    """Tightest visible cgroup v2 ``memory.max`` (``None`` when unlimited)."""
    limits = _cgroup_limits()
    return min(maximum for maximum, _ in limits) if limits else None


def _reclaimable_file_bytes(folder: Path) -> int:
    """``inactive_file`` from ``memory.stat``: page cache the kernel reclaims first."""
    try:
        value = _keyed_int(_read_bytes(f"{folder}/memory.stat"), b"inactive_file ")
    except (OSError, ValueError):
        return 0
    return 0 if value is None else value


def _after_host_reserve(available: int) -> int:
    # Leave room for Python/CUDA housekeeping and unrelated workers.
    reserve = min(2 * (1 << 30), available // 10)
    return max(0, available - reserve)


def _cgroup_headroom_bytes(
    required: int | None = None, limits: list[tuple[int, Path]] | None = None
) -> int | None:
    """Free space under the tightest visible cgroup v2 ancestor (if any).

    ``memory.current`` counts page cache, which a cgroup keeps until it nears
    ``memory.max``; like kubelet's working set, inactive file pages are
    subtracted so cached catalog/checkpoint reads do not read as exhaustion.

    For a single admission decision, an ancestor that already fits the full
    request after reserve needs no page-cache credit. Every tighter ancestor
    still gets its exact credit, so a refusal reports the same available bytes.
    Omit `required` for exact sizing, including the initial ledger budget.
    `limits` is a caller's earlier `_cgroup_limits()` snapshot; usage and
    page cache are still read fresh.
    """
    remaining = []
    for maximum, folder in _cgroup_limits() if limits is None else limits:
        try:
            used = int(_read_bytes(f"{folder}/memory.current").strip())
        except (OSError, ValueError):
            continue
        if required is None or _after_host_reserve(maximum - used) < required:
            used = max(0, used - _reclaimable_file_bytes(folder))
        remaining.append(max(0, maximum - used))
    return min(remaining) if remaining else None


def host_headroom_bytes() -> int:
    """Conservative allocatable RAM, considering MemAvailable and cgroup v2.

    ``PYRITE_MC_HOST_LIMIT_BYTES`` is an optional process-RSS ceiling for
    reproducible small-budget checks; a :class:`pyrite.execution.HostResources`
    run scopes another (#1956). Each can only *reduce* system headroom.
    """
    return _sample_headroom()


def _sample_headroom(
    required: int | None = None, limits: list[tuple[int, Path]] | None = None
) -> int:
    """Return exact headroom, or a sufficient lower bound for one request.

    Pass `limits` (a `_cgroup_limits()` snapshot) to skip re-reading every
    ancestor's ``memory.max``; the caller owns refreshing it (#2013).
    """
    available = _mem_available_bytes()
    cgroup = _cgroup_headroom_bytes(required, limits)
    if cgroup is not None:
        available = min(available, cgroup)
    raw = env_value("PYRITE_MC_HOST_LIMIT_BYTES", "").strip()
    if raw:
        try:
            limit = int(raw)
            if limit < 0:
                raise ValueError
        except ValueError as error:
            raise HostMemoryResourceError("invalid PYRITE_MC_HOST_LIMIT_BYTES", 1, 0) from error
        available = min(available, max(0, limit - _process_rss_bytes()))
    scoped = scoped_limit_bytes()
    if scoped is not None:
        available = min(available, max(0, scoped - _process_rss_bytes()))
    return _after_host_reserve(available)


def admit_host_allocation(required_bytes: int, phase: str) -> None:
    """Fail *before* materializing a host allocation/copy, never retry unchanged."""
    required = int(required_bytes)
    available = host_headroom_bytes()
    if required > available:
        raise HostMemoryResourceError(phase, required, available)


@contextmanager
def reserve_or_raise(phase: str):
    """Turn a failed lazy ``np.empty`` reservation into the typed resource error."""
    try:
        yield
    except MemoryError as error:
        raise HostMemoryResourceError(phase, 0, host_headroom_bytes()) from error


def admit_batch_download(out_bufs, slots, nseg: int, total: int) -> None:
    """Admit a per-electron batch's compact/download copy before any transfer.

    The compacted selection is another live copy beyond the destination arrays,
    so grow the destination first, then charge the copy itself.
    """
    if out_bufs and hasattr(out_bufs[0], "reserve"):
        out_bufs[0].reserve(nseg + total)
    admit_host_allocation(
        sum(total * a.dtype.itemsize * int(np.prod(a.shape[2:])) for a in slots if a is not None),
        "transport batch compact/download",
    )


class _GrowingColumn:
    """Minimal ndarray-like destination used only by the per-electron drivers."""

    def __init__(self, owner: GrowingHostRows, name: str):
        self.owner = owner
        self.name = name

    @property
    def shape(self):
        return self.owner.arrays[self.name].shape

    @property
    def dtype(self):
        return self.owner.arrays[self.name].dtype

    def reserve(self, rows: int) -> None:
        self.owner.reserve(rows)

    def __getitem__(self, index):
        return self.owner.arrays[self.name][index]

    def __setitem__(self, index, value):
        if isinstance(index, slice):
            if index.stop is None or index.stop < 0:
                raise IndexError("growing output requires a nonnegative bounded slice")
            required = index.stop
        else:
            positions = np.asarray(index)
            required = int(positions.max()) + 1 if positions.size else 0
        self.reserve(required)
        self.owner.arrays[self.name][index] = value


class GrowingHostRows:
    """Keep all enabled columns at equal capacity; old+new copies are admitted.

    The transport drivers always write completed contiguous batches, or
    continuation scatter indices after the final count is known. Resizing
    happens only at these host-side boundaries, never inside compiled kernels.
    """

    def __init__(self, specs: dict[str, tuple[tuple[int, ...], Any]]):
        from ._host_array_claims import active_transport_reservation

        self._reservation = active_transport_reservation()
        self.specs = specs
        self.capacity = 0
        self.arrays = {
            name: np.empty((0, *tail), dtype=dtype) for name, (tail, dtype) in specs.items()
        }

    def column(self, name: str) -> _GrowingColumn:
        return _GrowingColumn(self, name)

    def growth_size(self, rows: int) -> tuple[int, int]:
        """Capacity and replacement bytes needed to hold this many rows."""
        if rows <= self.capacity:
            return self.capacity, 0
        capacity = max(int(rows), self.capacity + max(1, self.capacity // 2))
        new_bytes = sum(
            capacity * int(np.prod(tail)) * np.dtype(dtype).itemsize
            for tail, dtype in self.specs.values()
        )
        return capacity, new_bytes

    def reserve(self, rows: int) -> None:
        from ._host_array_claims import host_array_claims, require_transport_reservation

        require_transport_reservation(self._reservation)
        if rows <= self.capacity:
            return
        capacity, new_bytes = self.growth_size(rows)
        # All old arrays and staged rounds are *still live* while new buffers
        # are allocated and copied. Charge their entire replacement payload.
        phase = "retained transport output grow/assembly"
        admit_host_allocation(new_bytes, phase)
        arrays = {}
        try:
            with host_array_claims(new_bytes, phase) as track:
                for name, (tail, dtype) in self.specs.items():
                    new = track(np.empty((capacity, *tail), dtype=dtype))
                    if self.capacity:
                        new[: self.capacity] = self.arrays[name]
                    arrays[name] = new
        except MemoryError as error:
            # Do not replay the same impossible allocation. Any staged arrays
            # are dropped as the local mapping goes out of scope.
            raise HostMemoryResourceError(
                "retained transport output allocation", new_bytes, host_headroom_bytes()
            ) from error
        self.arrays = arrays
        self.capacity = capacity
