"""Trial scope for two-shell FP64 selection scoring on a retained population."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

import numpy as np

from ._selection_zero_share import zero_share_spectrum

_TRIAL: ContextVar[dict | None] = ContextVar("shell_share_trial", default=None)
_ACTIVE: ContextVar[ShareBatch | None] = ContextVar("shell_share_batch", default=None)
_MAX_EXTRA_TABLE_BYTES = 32 * 1024**2


class ShareBatchRefused(Exception):
    """An admitted batch could not score a later block; restart the current shell."""


@contextmanager
def shell_share_trial():
    """Enable bounded lookahead and count successful launches and scalar retries."""
    stats = dict(launches=0, gather_launches=0, batches=0, retries=0)
    token = _TRIAL.set(stats)
    try:
        yield stats
    finally:
        _TRIAL.reset(token)


def trial_stats():
    return _TRIAL.get()


@contextmanager
def share_batch_scope(extra_tables):
    token = _ACTIVE.set(ShareBatch(extra_tables))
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
    def __init__(self, extra_tables):
        self.extra_tables = extra_tables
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
