"""Bounded, trial-only continuum setup reuse for one retained selection.

Only coordinates and geometry are reused, never shell-specific DDCS values.
The selection owns an immutable trajectory population for its lifetime.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

_TRIAL: ContextVar[dict | None] = ContextVar("selection_setup_trial", default=None)
_ACTIVE: ContextVar[SelectionSetupCache | None] = ContextVar("selection_setup_cache", default=None)


@contextmanager
def selection_setup_trial(*, max_bytes=64 * 1024**2):
    """Enable bounded reuse and collect cache diagnostics for a replay."""
    if max_bytes < 0:
        raise ValueError("selection setup cache budget must be nonnegative")
    stats = dict(max_bytes=int(max_bytes), hits={}, misses={}, refused={}, peak_bytes=0)
    token = _TRIAL.set(stats)
    try:
        yield stats
    finally:
        _TRIAL.reset(token)


def _count(stats, field, label):
    counts = stats[field]
    counts[label] = counts.get(label, 0) + 1


@dataclass
class SelectionSetupCache:
    """One selection object's cache; never retained by a global table cache."""

    source: Any
    stats: dict
    entries: dict = field(default_factory=dict)
    used_bytes: int = 0

    def get(self, key, inputs, evaluate, xp):
        label = key[0]
        entry = self.entries.get(key)
        if entry is not None:
            old, values = entry
            if all(
                a.shape == b.shape and a.dtype == b.dtype for a, b in zip(old, inputs, strict=True)
            ):
                if bool(
                    xp.all(
                        xp.stack([xp.array_equal(a, b) for a, b in zip(old, inputs, strict=True)])
                    )
                ):
                    _count(self.stats, "hits", label)
                    return values
        _count(self.stats, "misses", label)
        result = evaluate()
        # Do not replace a mismatched slot: a different tile partition (e.g.
        # retry) can still run safely without displacing a useful cache entry.
        size = sum(int(a.nbytes) for a in (*inputs, *result))
        if entry is not None or self.used_bytes + size > self.stats["max_bytes"]:
            _count(self.stats, "refused", label)
            return result
        self.entries[key] = tuple(a.copy() for a in inputs), tuple(a.copy() for a in result)
        self.used_bytes += size
        self.stats["peak_bytes"] = max(self.stats["peak_bytes"], self.used_bytes)
        return result


def new_selection_cache(segments, *, parts, groove, abs_layers):
    """Retained single-slab selection only; do not pin streamed shards."""
    stats = _TRIAL.get()
    if stats is None or parts is not None or groove is not None or abs_layers is not None:
        return None
    if segments.get("cone_split") is not None or int(segments.get("n_layers", 1)) != 1:
        return None
    return SelectionSetupCache(segments, stats)


@contextmanager
def selection_setup_scope(cache):
    token = _ACTIVE.set(cache)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def geometry_reuse(evaluate, segments, rows, n_hat, layers, groove, xp):
    """Reuse exact row geometry only for the original frozen array population."""

    def calculate():
        return evaluate(segments, rows, n_hat, layers=layers, groove=groove, xp=xp)

    cache = _ACTIVE.get()
    if cache is None or layers is not None or groove is not None:
        return calculate()
    if segments.get("_stream_escape_recovery") is not None or any(
        segments.get(k) is not cache.source.get(k) for k in ("r_mid", "v_hat", "L_ang")
    ):
        return calculate()
    key = (
        "geometry", xp.__name__, tuple(float(x) for x in n_hat),
        *(segments.get(k) for k in ("thickness_ang", "crystal_width_ang", "crystal_height_ang")),
    )  # fmt: skip
    return cache.get(key, (rows,), calculate, xp)


def bracket_reuse(staged, energy, cosine, slot, calculate, xp):
    """Reuse interpolation coordinates only with identical staged axes and rows."""
    cache = _ACTIVE.get()
    if cache is None or slot is None:
        return calculate()
    table = staged.table
    key = (
        "brackets", xp.__name__, slot, table.atomic_number,
        table.minimum_incident_energy_keV, table.maximum_incident_energy_keV,
    )  # fmt: skip
    inputs = (energy, cosine, staged.log_incident_energy, staged.theta_rad)
    return cache.get(key, inputs, calculate, xp)
