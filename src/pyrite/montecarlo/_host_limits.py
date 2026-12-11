"""Scoped host CPU-thread and memory limits for one in-process run (#1956).

:class:`pyrite.execution.HostResources` lowers to these context variables for
the duration of one :func:`pyrite.simulate` call. Readers consult them where a
thread count or host-memory headroom is chosen; ``None`` keeps each reader's
historical default. They are admission bounds, not operating-system limits:
an allocation PyRITE admits against them fails before it is made, but foreign
code (NumPy temporaries, Numba internals) is not metered.
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

#: Native threads for in-process parallel kernels; ``None``: kernel default.
THREAD_LIMIT: ContextVar[int | None] = ContextVar("pyrite_host_thread_limit", default=None)
#: This process's RSS ceiling in bytes; ``None``: system/cgroup headroom only.
PROCESS_LIMIT_BYTES: ContextVar[int | None] = ContextVar(
    "pyrite_host_process_limit_bytes", default=None
)


def thread_limit(default: int) -> int:
    """``default`` capped by the scoped thread limit (never below one)."""
    limit = THREAD_LIMIT.get()
    return max(1, default if limit is None else min(default, limit))


def scoped_limit_bytes() -> int | None:
    """The scoped process ceiling, or ``None`` outside a limited run."""
    return PROCESS_LIMIT_BYTES.get()


@contextmanager
def process_limit(limit_bytes: int | None) -> Generator[None]:
    """Bound this process's admitted host memory to ``limit_bytes`` (``None``: unchanged)."""
    if limit_bytes is None:
        yield
        return
    outer = PROCESS_LIMIT_BYTES.get()
    token = PROCESS_LIMIT_BYTES.set(limit_bytes if outer is None else min(outer, limit_bytes))
    try:
        yield
    finally:
        PROCESS_LIMIT_BYTES.reset(token)


@contextmanager
def native_threads(threads: int | None) -> Generator[None]:
    """Cap Numba's team and BLAS/OpenMP pools at ``threads``; restore on exit."""
    if threads is None:
        yield
        return
    import numba
    from threadpoolctl import threadpool_limits

    previous = numba.get_num_threads()
    token = THREAD_LIMIT.set(threads)
    numba.set_num_threads(min(threads, vars(numba.config)["NUMBA_NUM_THREADS"]))
    try:
        with threadpool_limits(limits=threads):
            yield
    finally:
        numba.set_num_threads(previous)
        THREAD_LIMIT.reset(token)
