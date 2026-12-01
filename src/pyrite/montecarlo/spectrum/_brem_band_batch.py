"""Execution-only incident-state batch experiment for BremsLib (#1567).

The default remains 65,536. An override is deliberately context-local,
not a scientific case field or an automatically selected memory policy.
The existing outer device OOM/retry route still owns resource recovery.
"""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar

DEFAULT_BAND_ROWS = 65_536
_ACTIVE: ContextVar[tuple[int, dict, Callable[[], int] | None] | None] = ContextVar(
    "bremslib_band_batch", default=None
)


@contextmanager
def band_batch_override(rows: int, *, pool_bytes: Callable[[], int] | None = None):
    """Force a positive row cap for per-primary band scoring only.

    ``pool_bytes`` (zero-argument callable, e.g. the device pool's used
    bytes) is sampled on entry and at every band launch, after the batch's
    table state is staged; ``peak_pool_bytes`` is the largest launch sample.
    It bounds the live batch footprint, not kernel-internal scratch.
    """
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("BremsLib band rows must be a positive integer")
    stats = {
        "preparations": 0,
        "rows": 0,
        "max_rows": 0,
        "launches": 0,
        "entry_pool_bytes": None if pool_bytes is None else int(pool_bytes()),
        "peak_pool_bytes": None,
    }
    token = _ACTIVE.set((rows, stats, pool_bytes))
    try:
        yield stats
    finally:
        _ACTIVE.reset(token)


def band_batch_rows() -> int:
    active = _ACTIVE.get()
    return DEFAULT_BAND_ROWS if active is None else active[0]


def record_band_preparation(rows, band_weights):
    active = _ACTIVE.get()
    if active is not None and band_weights is not None:
        stats = active[1]
        stats["preparations"] += 1
        stats["rows"] += int(rows)
        stats["max_rows"] = max(stats["max_rows"], int(rows))


def record_band_launch(band_weights):
    active = _ACTIVE.get()
    if active is not None and band_weights is not None:
        _rows, stats, pool_bytes = active
        stats["launches"] += 1
        if pool_bytes is not None:
            sample = int(pool_bytes())
            peak = stats["peak_pool_bytes"]
            stats["peak_pool_bytes"] = sample if peak is None else max(peak, sample)
