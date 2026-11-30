"""Execution-only incident-state batch experiment for BremsLib (#1567).

The default remains 65,536. An override is deliberately context-local,
not a scientific case field or an automatically selected memory policy.
The existing outer device OOM/retry route still owns resource recovery.
"""

from contextlib import contextmanager
from contextvars import ContextVar

DEFAULT_BAND_ROWS = 65_536
_ACTIVE: ContextVar[tuple[int, dict[str, int]] | None] = ContextVar(
    "bremslib_band_batch", default=None
)


@contextmanager
def band_batch_override(rows: int):
    """Force a positive row cap for per-primary band scoring only."""
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError("BremsLib band rows must be a positive integer")
    stats = {"preparations": 0, "rows": 0, "max_rows": 0, "launches": 0}
    token = _ACTIVE.set((rows, stats))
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
        active[1]["launches"] += 1
