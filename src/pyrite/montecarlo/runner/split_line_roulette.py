"""One conditional CXR roulette draw per weighted incident primary (#1535).

Validation: line-scoring-roulette
Validation: detector-cone-variance-reduction
"""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..._backend import _to_cpu
from .cone_split_strata import copy_strata
from .electron_blocks import _electron_ids
from .line_roulette import _AUDIT_SUMS, _rows_of


@dataclass(frozen=True, slots=True)
class _Population:
    segments: dict[str, Any]
    n: int
    weight: float
    parent: np.ndarray

    @property
    def row_parents(self):
        return self.parent[_electron_ids(self.segments)]


def _populations(batch, n):
    """Preserve copy IDs for native scoring; map them to global parents separately."""
    from .. import runner

    segments = batch.segments
    record = segments.get("cone_split")
    ids = _electron_ids(segments)
    rows = np.flatnonzero((ids >= 0) & (ids < n))
    if rows.size:
        primary = _rows_of(segments, rows)
        primary.pop("cone_split", None)
        yield _Population(primary, n, 1.0, np.arange(n))
    if record is None:
        raise ValueError("split-primary line roulette needs the transport copy record")
    parent = int(record["electron_start"]) + np.asarray(record["parent"], dtype=np.int64)
    for scale, view, count in copy_strata(segments, n):
        weight = scale * n / count
        yield _Population(runner._segments_on_device(view), count, weight, parent)


def _screen_population(screen, batch, population, band, caller, *, screen_grid=None):
    """Mass-only scoring in the native population's ID space."""
    return screen._screen(
        replace(batch, segments=population.segments),
        band,
        caller,
        table_cache={},
        screen_grid=screen_grid,
        n_electrons=population.n,
    )


def _fold_mass(audit, population, n):
    """Fold unnormalized masses onto incident primaries before squaring."""
    masses = audit.get("electron_mass")
    if masses is None:
        return np.zeros(n)
    ids = np.unique(_electron_ids(population.segments))
    values = np.asarray(_to_cpu(masses), dtype=float)[ids]
    return np.bincount(population.parent[ids], weights=population.weight * values, minlength=n)


def _measure(screen, batch, populations, band, caller, *, screen_grid=None):
    audit = {"electron_mass": np.zeros(screen.n)}
    counts = np.zeros(screen.n, dtype=np.int64)
    for population in populations:
        part = _screen_population(screen, batch, population, band, caller, screen_grid=screen_grid)
        audit["electron_mass"] += _fold_mass(part, population, screen.n)
        counts += np.bincount(population.row_parents, minlength=screen.n)
        for key in _AUDIT_SUMS:
            if key != "electron_mass" and key in part:
                audit[key] = audit.get(key, 0.0) + population.weight * part[key]
    return audit, counts


def _score_population(screen, batch, population):
    from .. import runner

    result = np.zeros(batch.energy_eV.shape)
    parents = population.row_parents
    for probability in sorted({1.0, screen.policy.floor}):
        rows = np.flatnonzero(screen.kept[parents] & (screen.probability[parents] == probability))
        if not rows.size:
            continue
        values = runner._cxr_for_segments(
            _rows_of(population.segments, rows),
            batch.energy_eV,
            batch.case,
            batch.n_hat,
            batch.abs_layers,
            batch.groove,
            coherent=False,
            Ne=population.n,
            table_cache={},
            **screen._scoring_audit(batch),
        )
        result += values * (population.weight * population.n / (screen.n * probability))
    return result


def _production_batch(screen, batch, grid):
    """Preserve the measured keep window even on a reline call without an audit."""
    if screen.reference_band is None:
        return batch
    from .cxr_grid import cxr_truncation_audit

    caller = batch.truncation_audit
    if caller is None:
        caller = cxr_truncation_audit(batch.case, grid, n_electrons=screen.n)
        batch = replace(batch, truncation_audit=caller)
    if caller is None or caller.get("ceiling_eV") != screen.reference_band[1]:
        raise ValueError("split-primary line roulette needs the measured ceiling audit")
    if (caller["start_eV"], caller["stop_eV"]) != (float(grid[0]), float(grid[-1])):
        raise ValueError("split-primary line roulette audit must match the production axis")
    return batch


def _measure_domains(screen, batch, band, caller):
    """Fold reference and production masses separately before any selection."""
    if screen.reference_band is None:
        audit, counts = _measure(screen, batch, _populations(batch, screen.n), band, caller)
        screen.mass[counts > 0] = audit["electron_mass"][counts > 0]
        return audit, counts

    if screen._production_grid is None:
        screen._production_grid = np.array(band, dtype=float)
    elif tuple(screen._production_grid) != tuple(band):
        raise ValueError("split-primary line roulette needs a fresh screen after axis extension")
    # The reference deliberately has no ceiling/extension audit settings from
    # the production axis. A zero reference mass is not a zero-production proof.
    reference, counts = _measure(
        screen, batch, _populations(batch, screen.n), screen.reference_band, None
    )
    audit, _ = _measure(
        screen,
        batch,
        _populations(batch, screen.n),
        band,
        caller,
        screen_grid=screen._production_grid,
    )
    parents = np.flatnonzero(counts)
    screen.mass[parents] = reference["electron_mass"][parents]
    screen.production_mass[parents] = audit["electron_mass"][parents]
    return audit, counts


def score_split_block(screen, batch):
    """Score all weight strata with a single inverse-probability factor per parent."""
    grid = np.asarray(_to_cpu(batch.energy_eV), dtype=float)
    batch = _production_batch(screen, batch, grid)
    caller = batch.truncation_audit
    band = (float(grid[0]), float(grid[-1]))
    if caller is not None:
        band = (caller["start_eV"], caller["stop_eV"])
    audit, counts = _measure_domains(screen, batch, band, caller)
    parents = np.flatnonzero(counts)
    screen.rows[parents] = counts[parents]
    screen._select(parents)
    result = np.zeros(grid.shape)
    for population in _populations(batch, screen.n):
        result += _score_population(screen, batch, population)
    # A failed score cannot partially commit the unthinned physical audit.
    if caller is not None:
        for key in _AUDIT_SUMS:
            if key in audit and (key != "electron_mass" or "n_electrons" in caller):
                caller[key] = caller.get(key, 0.0) + audit[key]
    return result


@contextmanager
def split_stream_transaction(scorer, segments):
    """Roll back a failed live block, including its pilot and unthinned audit.

    Live transport supplies disjoint, contiguous global primary ranges and
    may replay a failed scoring attempt on host rows. Only the active primary
    span is copied, not the population-wide roulette arrays. No transport
    rows or copy populations are retained by this transaction.
    """
    screen = scorer.line_screen
    record = segments.get("cone_split")
    if record is None:
        raise ValueError("split-primary streaming needs the transport copy record")
    start = int(record["electron_start"])
    span = slice(start, min(screen.n, start + int(segments["Ne"])))
    arrays = [screen.mass, screen.probability, screen.kept, screen.rows]
    if screen.production_mass is not None:
        arrays.append(screen.production_mass)
    previous = [array[span].copy() for array in arrays]
    threshold, grid, production_grid = screen.threshold, screen._grid, screen._production_grid
    state = scorer.snapshot()
    try:
        yield
    except BaseException:
        scorer.restore(state)
        for array, saved in zip(arrays, previous, strict=True):
            array[span] = saved
        screen.threshold, screen._grid, screen._production_grid = threshold, grid, production_grid
        raise
