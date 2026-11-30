"""Experimental sweep-local reuse of photon-independent continuum setup.

A scope is opened only by the photon-block dispatcher, which guarantees that
all non-photon arguments are identical. No cache persists across a scoring
call, electron block, direction, layer, retry or trajectory population.
"""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any


@dataclass(slots=True)
class BremSetupStats:
    reuse: bool
    synchronize: Callable[[], Any] | None
    calls: dict[str, int] = field(default_factory=dict)
    hits: dict[str, int] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


_POLICY: ContextVar[BremSetupStats | None] = ContextVar("brem_setup_policy", default=None)
_CACHE: ContextVar[dict[str, Any] | None] = ContextVar("brem_setup_cache", default=None)


@contextmanager
def brem_setup_override(*, reuse: bool = True, synchronize: Callable[[], Any] | None = None):
    """Opt in; optionally synchronize around stages for a separate timing replay."""
    stats = BremSetupStats(reuse, synchronize)
    token = _POLICY.set(stats)
    try:
        yield stats
    finally:
        _POLICY.reset(token)


@contextmanager
def brem_block_scope():
    policy = _POLICY.get()
    token = _CACHE.set({} if policy is not None and policy.reuse else None)
    try:
        yield
    finally:
        _CACHE.reset(token)


def timed_brem_setup(label, evaluate, *args, **kwargs):
    policy = _POLICY.get()
    if policy is None:
        return evaluate(*args, **kwargs)
    policy.calls[label] = policy.calls.get(label, 0) + 1
    synchronize = policy.synchronize
    if synchronize is None:
        return evaluate(*args, **kwargs)
    synchronize()
    start = perf_counter()
    result = evaluate(*args, **kwargs)
    synchronize()
    policy.seconds[label] = policy.seconds.get(label, 0.0) + perf_counter() - start
    return result


def cached_brem_setup(label, evaluate, *args, **kwargs):
    cache = _CACHE.get()
    policy = _POLICY.get()
    if cache is None or policy is None:
        return timed_brem_setup(label, evaluate, *args, **kwargs)
    if label in cache:
        policy.hits[label] = policy.hits.get(label, 0) + 1
        return cache[label]
    result = timed_brem_setup(label, evaluate, *args, **kwargs)
    cache[label] = result
    return result


def prepare_brem_rows(segments, n_electrons, *, xp, real):
    """Select the original rows once, before photon-dependent escape pruning."""
    ids = xp.asarray(segments["elec_id"])
    rows = xp.flatnonzero(ids < n_electrons)
    lengths = xp.asarray(segments["L_ang"], dtype=real)[rows]
    field = "E_repr_keV" if segments.get("E_repr_keV") is not None else "E_keV"
    energy = xp.asarray(segments[field], dtype=real)[rows]
    return ids, rows, lengths, energy


def cached_escape_geometry(evaluate, segments, rows, n_hat, layers, groove, xp):
    """Reuse escape geometry within a photon sweep or qualified retained selection."""
    from ._selection_setup_reuse import geometry_reuse

    return cached_brem_setup(
        "geometry", geometry_reuse, evaluate, segments, rows, n_hat, layers, groove, xp
    )
