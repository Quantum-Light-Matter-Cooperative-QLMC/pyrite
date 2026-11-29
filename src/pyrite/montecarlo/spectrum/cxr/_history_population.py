"""Call-local host population reuse, never device or scored-state retention."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_CACHE: ContextVar[dict | None] = ContextVar("fiber_history_population", default=None)
_MAX_ENTRIES = 4
_MAX_ENTRY_BYTES = 8 << 20


@contextmanager
def history_population_scope():
    """Share only immutable host orientation inputs across reflection batches."""
    from ._history_geometry_gpu import history_geometry_route

    active = history_geometry_route() in ("cuda-fused-reuse-v1", "cuda-fused-batch-v1")
    token = _CACHE.set({} if active else None)
    try:
        yield
    finally:
        _CACHE.reset(token)


def memo_population(kind, ids, settings, build, *, bytes_per_id):
    """Exact content key, bounded to 32 MiB of estimated host entries per call.

    Include row order, dtype, seed and all draw parameters. A changed/clipped
    retry population cannot hit an entry from a different set of rows.
    """
    cache = _CACHE.get()
    if cache is None or ids.nbytes + ids.size * bytes_per_id > _MAX_ENTRY_BYTES:
        return build()
    ids = np.ascontiguousarray(ids)
    key = (kind, ids.dtype.str, ids.shape, ids.tobytes(), settings)
    if key in cache:
        return cache[key]
    result = build()
    if len(cache) >= _MAX_ENTRIES:
        del cache[next(iter(cache))]
    cache[key] = result
    return result
