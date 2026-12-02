"""Two-shell FP64 selection scoring on a retained population (#1576)."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

import numpy as np

from ._selection_zero_share import zero_share_spectrum

_OBSERVED: ContextVar[dict | None] = ContextVar("shell_share_observed", default=None)
_SCALAR: ContextVar[bool] = ContextVar("shell_share_scalar", default=False)
_ACTIVE: ContextVar[ShareBatch | None] = ContextVar("shell_share_batch", default=None)
_MAX_EXTRA_TABLE_BYTES = 32 * 1024**2


class ShareBatchRefused(Exception):
    """An admitted batch could not score a later block; restart the current shell."""


def new_share_stats():
    return dict(launches=0, gather_launches=0, batches=0, retries=0)


@contextmanager
def shell_share_observe():
    """Count paired launches, batches and scalar retries inside this scope."""
    stats = new_share_stats()
    token = _OBSERVED.set(stats)
    try:
        yield stats
    finally:
        _OBSERVED.reset(token)


@contextmanager
def scalar_shell_shares():
    """Score every shell share alone, as before pairing (benchmark baseline)."""
    token = _SCALAR.set(True)
    try:
        yield
    finally:
        _SCALAR.reset(token)


def pairing_enabled():
    return not _SCALAR.get()


def share_stats():
    """Observed counters, or a fresh unobserved set."""
    stats = _OBSERVED.get()
    return new_share_stats() if stats is None else stats


@contextmanager
def share_batch_scope(extra_tables, stats=None):
    token = _ACTIVE.set(ShareBatch(extra_tables, stats))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active_share_batch():
    return _ACTIVE.get()


def _matching_axes(first, second):
    return (
        first.atomic_number == second.atomic_number
        and first.key == second.key
        and first.digest == second.digest
        and first.minimum_incident_energy_keV == second.minimum_incident_energy_keV
        and first.maximum_incident_energy_keV == second.maximum_incident_energy_keV
        and all(
            np.array_equal(getattr(first, name), getattr(second, name))
            for name in (
                "incident_energy_keV",
                "theta_rad",
                "nominal_reduced_energy",
                "top_reduced_energy",
            )
        )
        and first.scaled_ddcs_mb_sr.shape == second.scaled_ddcs_mb_sr.shape
    )


class ShareBatch:
    def __init__(self, extra_tables, stats=None):
        self.extra_tables = extra_tables
        self.stats = share_stats() if stats is None else stats
        self.resolved = False
        self.tables = None

    def disallow(self):
        if self.tables is not None:
            raise ShareBatchRefused
        self.resolved = True

    def _resolve_tables(self, staged):
        tables = self.extra_tables()
        if tables is None or tables.keys() != staged.keys():
            return None
        if any(not _matching_axes(staged[el].table, table) for el, table in tables.items()):
            return None
        size = sum(table.scaled_ddcs_mb_sr.size * 8 for table in tables.values())
        return tables if size <= _MAX_EXTRA_TABLE_BYTES else None

    def candidate(self, comp, staged, covers, *, rows, photons, options, xp):
        tables = self.tables if self.resolved else self._resolve_tables(staged)
        if tables is not None:
            # Use the same support test as for the current shell, before staging
            # the extra DDCS. A later block may span different incident rows.
            extra = {el: replace(staged[el], table=table) for el, table in tables.items()}
            if (
                zero_share_spectrum(
                    comp, extra, covers, rows=rows, photons=photons, options=options, xp=xp
                )
                is not None
            ):
                self.disallow()
                tables = None
        self.resolved = True
        self.tables = tables
        return tables
