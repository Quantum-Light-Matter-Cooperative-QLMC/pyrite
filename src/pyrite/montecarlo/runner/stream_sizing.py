"""Size live streamed blocks from a device-memory target (#868).

``KernelTuning.stream_memory_mib`` caps the CuPy pool under the target, which is
what bounds peak device memory: scoring adapts its chunks to the pool, so its
peak does not follow row count (#907). The block size only decides how much of
that budget retained rows may take. A small first block measures rows per
electron and bytes per row for this scene, and later blocks follow the largest
rate seen, so a denser stretch of the population shrinks them. The lockstep
core groups complete RNG blocks. Other cores address individual electrons.
"""

from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from numbers import Integral
from statistics import median
from typing import Any

import numpy as np

from ..._backend import BACKEND, CUPY_BACKENDS, REAL
from ..._precision import Precision
from .._lockstep import LOCKSTEP_BLOCK_SIZE
from .transport_options import override_transport_tuning

#: Electrons in the measuring first block.
PROBE_ELECTRONS = 1_024
#: Share of the target retained block rows may take; the rest is scoring scratch.
RETAINED_FRACTION = 0.25
#: Continuation scratch per block electron: holds the whole block as one
#: population (#907: 8 GiB for 65,536 electrons on the RTX PRO 6000).
SCRATCH_BYTES_PER_ELECTRON = 8 * 1024**3 / 65_536
#: Share of the target continuation scratch may take.
SCRATCH_FRACTION = 0.125
#: Share of the target the pool may reserve at most.
POOL_FRACTION = 0.95
#: Target kept for allocations made outside the pool after the run starts: 0.10
#: to 0.43 GiB on the RTX 5080 and RTX PRO 6000 (#868). Memory already in use
#: outside the pool at the start (CUDA context, other processes) is read per run.
POOL_HEADROOM_BYTES = 1024**3 // 2
#: Smallest share of the target left to the pool, so small targets still run.
#: Those targets are best effort: the reserve may not fit under them.
MIN_POOL_FRACTION = 0.5
_MIB = 1024**2


def retained_nbytes(block: Mapping[str, Any]) -> int:
    """Bytes of a block result's top-level row arrays (scalars and metadata excluded)."""
    return sum(
        int(value.nbytes)
        for value in block.values()
        if hasattr(value, "nbytes") and getattr(value, "ndim", 0) >= 1
    )


def lockstep_limit(limit: int, remaining: int) -> int:
    """Round a transport ceiling down to whole RNG blocks, allowing the final tail."""
    if limit >= remaining:
        return remaining
    if limit < LOCKSTEP_BLOCK_SIZE:
        raise ValueError(
            f"lockstep needs a block of at least {min(remaining, LOCKSTEP_BLOCK_SIZE)} "
            f"electrons, but the limit admits {limit}. Increase the block or memory "
            "limit, or explicitly select the per-electron core."
        )
    return limit - limit % LOCKSTEP_BLOCK_SIZE


class MemoryBlockSizer:
    """Choose whole-electron blocks for one streamed run from ``target_mib``."""

    def __init__(self, target_mib: int, transport: Any):
        self.target_bytes = int(target_mib) * _MIB
        self.transport = transport
        self.bytes_per_electron = 0.0
        self.spans: list[tuple[int, int]] = []

    def next_stop(self, start: int, n_electrons: int) -> int:
        """End of the block starting at ``start``."""
        if not self.spans:
            size = PROBE_ELECTRONS
        elif self.bytes_per_electron > 0:
            budget = RETAINED_FRACTION * self.target_bytes
            size = max(1, int(budget / self.bytes_per_electron))
        else:
            size = n_electrons  # no rows so far: nothing to retain
        return min(start + size, n_electrons)

    def blocks(
        self, n_electrons: int, *, start: int = 0, lockstep: bool = False
    ) -> Iterator[tuple[int, int]]:
        """Half-open electron ranges; each is sized after the previous was observed."""
        if lockstep and start < n_electrons and start % LOCKSTEP_BLOCK_SIZE:
            raise ValueError("lockstep restart must begin at a canonical block boundary")
        while start < n_electrons:
            stop = self.next_stop(start, n_electrons)
            if lockstep:
                # Probe the smallest schedulable unit before estimating how many fit.
                limit = stop - start if self.spans else LOCKSTEP_BLOCK_SIZE
                stop = start + lockstep_limit(limit, n_electrons - start)
            self.spans.append((start, stop))
            yield start, stop
            start = stop

    def observe(self, start: int, stop: int, block: Mapping[str, Any]) -> None:
        """Keep the largest retained bytes per electron seen."""
        size = retained_nbytes(block)
        self.bytes_per_electron = max(self.bytes_per_electron, size / max(stop - start, 1))

    @contextmanager
    def block_tuning(self, electrons: int) -> Generator[None]:
        """Run one block as one population, keeping any explicit user control."""
        scratch = min(SCRATCH_BYTES_PER_ELECTRON * electrons, SCRATCH_FRACTION * self.target_bytes)
        tuning = replace(
            self.transport,
            scratch_mib=self.transport.scratch_mib or max(512, int(scratch / _MIB)),
            electron_batch=self.transport.electron_batch or electrons,
        )
        with override_transport_tuning(tuning):
            yield

    @contextmanager
    def pool_limit(self) -> Generator[None]:
        """Cap the device pool under the target for this run, never above an existing cap."""
        previous = BACKEND.memory_limit_bytes()
        outside = BACKEND.device_bytes_outside_pool()
        if previous is None or outside is None:  # no device pool
            yield
            return
        pool_bytes = int(
            max(
                min(
                    POOL_FRACTION * self.target_bytes,
                    self.target_bytes - outside - POOL_HEADROOM_BYTES,
                ),
                MIN_POOL_FRACTION * self.target_bytes,
            )
        )
        limit = pool_bytes if previous == 0 else min(previous, pool_bytes)
        BACKEND.set_memory_limit_bytes(limit)
        try:
            yield
        finally:
            BACKEND.set_memory_limit_bytes(previous)


#: Histories one CUDA transport launch holds (#1252, RTX 5080: scratch-limited
#: fill of 7 131, #889); smaller adaptive chunks add launches without adding fill.
CUDA_FILL_HISTORIES = 7_168
#: Usual host chunk floor. A retained CPU run can cut its first chunk short
#: at a possible stop to save transport and measurement of a discarded suffix.
HOST_MIN_CHUNK = 1_024
#: Device or host bytes per transported row while an adaptive chunk is measured.
#: #1253 job 13569 (RTX 5080, per-chunk pool window): 0.8--1.6 KiB per row on
#: 160k--410k-row chunks; 4 KiB keeps a 2.5x margin and caps the densest
#: cleo_sub scene (37.7 rows/electron) near 1M rows, half the 1.8M-row #1252
#: block that filled the card. (#1252's 7--12 KiB included retained phases.)
MEASURE_BYTES_PER_ROW = 4 * 1024
#: Memory one adaptive chunk's rows may take while measured (#1253).
ADAPTIVE_CHUNK_BUDGET_BYTES = 4 * 1024**3
#: Short line-only restarts saved time for 245k skipped rows. At 77k a
#: missed stop cost more than the original full launch (GPU audit).
MIN_RESTART_SAVINGS = 131_072


def _first_stop(settings: Precision, floor: int) -> int:
    """First possible stop or independent brem freeze, bounded by the chunk floor.

    Stability needs k prior decisions and effective sample size cannot exceed
    the history count. The maximum always ends a population, even if it fails
    these guards. This hint never consumes a point of the live monitor.

    Validation: adaptive-sample-size-stopping
    """
    from .adaptive import decision_points

    if settings.pilot_histories is not None:
        return floor  # the pilot inserts extra points and a data-dependent projection
    if settings.brem_target_rse is not None:
        settings = settings.brem_policy()
    upper = min(floor, settings.max_histories)
    if max(settings.min_histories, settings.min_effective_histories) >= upper:
        return upper
    points = decision_points(settings.min_histories, upper, settings.decision_growth)
    for prior, count in enumerate(points):
        if prior >= settings.stability_checks and count >= settings.min_effective_histories:
            return count
    return upper


def _device_prefix_safe(case, settings: Precision) -> bool:
    """Restrict shorter launches to the qualified monitor arithmetic.

    Changing the row count can regroup characteristic lines (Si and Mo)
    or switch kernels (Au and W). Carbon has one ionized shell and two
    lines. Require both to fit in one group even at the widest chunk.
    """
    from ..spectrum.characteristic import _AUTO_CHUNK_ROWS, _LINE_BATCH_ELEMENTS
    from .chunking import _RESOURCE_POLICY

    composition = case.get("composition")
    rows = (
        case.get("characteristic_chunk")
        or _RESOURCE_POLICY.characteristic_chunk
        or _AUTO_CHUNK_ROWS
    )
    return (
        settings.spectral_bands_eV is None
        and case.get("bremsstrahlung_model") == "bremslib"
        and case.get("shell_ionization_model", "eedl") == "eedl"
        and case.get("abs_layers") is None
        and composition is not None
        and len(composition) == 1
        and composition[0][0] == "C"
        and 2 * rows <= _LINE_BATCH_ELEMENTS
    )


def _probe_fp64_freeze(case, settings: Precision, first: int) -> int | None:
    """Consider a prefix measurement for an early independent, wide-band freeze.

    Grid size and the unit-CV RSE of a probe only predict cost. The driver
    must still verify the actual fused tiles and observe the freeze.
    """
    if (
        settings.brem_target_rse is None
        or settings.brem_target_rse < 1 / PROBE_ELECTRONS**0.5
        or first > PROBE_ELECTRONS // 2
        or case.get("radiative_model") != "bremslib-soft-hard"
        or case.get("pair_production_model") is not None
        or "E_grid_brem" not in case
        or "E_grid_line" not in case
    ):
        return None
    from ..._energy_grid_encoding import decode_energy_grid
    from ..spectrum._brem_fp64_fused import _fused_mode
    from .adaptive import _cxr_band, band_weights

    grid = decode_energy_grid(case["E_grid_brem"])
    if grid.size < 1024 or _fused_mode() == "portable":
        return None
    band = settings.band_eV or _cxr_band(case, decode_energy_grid(case["E_grid_line"]))
    return first if np.count_nonzero(band_weights(grid, *band)) >= 1024 else None


def _device_first_stop(settings: Precision, floor: int) -> int:
    """Shorten only a likely early GPU continuum measurement.

    A small first launch costs another full setup if the run goes to its
    maximum. Line-only and tight-RSE trials paid that cost. For planning,
    compare the requested continuum RSE with that of a unit-CV sample over
    the first block. This estimate never enters the stopping test. Even a
    tight independent prefix cannot use transport past its hard maximum.
    """
    if "brem" not in settings.observables or settings.pilot_histories is not None:
        return floor
    upper = min(floor, settings.brem_max_histories or settings.max_histories)
    target = settings.brem_target_rse or settings.target_rse
    if target < 1.0 / upper**0.5:
        return upper
    return _first_stop(settings, floor)


def _after_early_brem(settings: Precision, first: int, floor: int) -> int | None:
    """One shorter launch after freezing a small independent prefix.

    Variance and stability guards often need many more histories than a
    projection from the first RSE. Allow at least half a device fill before
    checking the chunk boundary. Keep a full launch for tight line targets
    and whenever it could already cover the rest of the population.
    """
    half = floor // 2
    if (
        settings.brem_target_rse is None
        or first > half
        or settings.max_histories <= first + floor
        or settings.target_rse < 1.0 / half**0.5
        or max(settings.min_histories, settings.min_effective_histories) > first + half
    ):
        return None
    from .adaptive import decision_points

    points = decision_points(settings.min_histories, first + floor, settings.decision_growth)
    return next(n for n in points if n >= first + half)


class AdaptiveChunkPlan:
    """Transport chunks for an adaptive run: fill, memory and decision points (#1253).

    A chunk reaches the next decision point when that is at least ``floor``
    electrons away, else it takes ``floor`` electrons, which may span several
    points. Above the floor it never exceeds ``budget / (rows per electron x
    bytes per row)``, with rows per electron the largest rate seen so far (the
    first chunk normally uses ``floor``); the floor wins when the cap is smaller.
    A retained run may end its first chunk earlier to avoid discarding
    and replaying an entire block at an early stop or brem freeze.
    An optional streamed ``block_limit`` overrides that floor and memory cap.
    Chunk boundaries never change decisions, counts or output;
    the stopping monitor folds values at decision points and the driver keeps
    exactly the realized prefix.
    """

    def __init__(
        self,
        floor: int,
        budget_bytes: int = ADAPTIVE_CHUNK_BUDGET_BYTES,
        *,
        block_limit: int | MemoryBlockSizer | None = None,
        monitor_limit: int | None = None,
    ):
        if type(floor) is not int or floor < 1:
            raise ValueError("chunk floor must be a positive integer")
        self.floor = floor
        self.first_limit = floor
        self.device_first: int | None = None
        self.probe_freeze: int | None = None
        self.after_brem: int | None = None
        self.budget_bytes = int(budget_bytes)
        self.rows_per_electron = 0.0
        self.block_limit = block_limit
        self.monitor_limit = monitor_limit

    @classmethod
    def for_core(cls, core: str, *, block_limit=None, monitor_limit=None) -> "AdaptiveChunkPlan":
        """The plan for a transport core, with that core's chunk floor."""
        floor = CUDA_FILL_HISTORIES if core == "cuda" else HOST_MIN_CHUNK
        return cls(floor, block_limit=block_limit, monitor_limit=monitor_limit)

    @classmethod
    def for_case(
        cls,
        core: str,
        case: Mapping[str, Any],
        settings: Precision,
        *,
        block_limit: int | MemoryBlockSizer | None,
        retained: bool,
    ) -> "AdaptiveChunkPlan":
        """Apply the monitor memory limit and any retained first-block hint."""
        # Spectral monitors hold up to 256 rows of FP64 scores per primary.
        plan = cls.for_core(
            core,
            block_limit=block_limit,
            monitor_limit=16_384 if settings.spectral_bands_eV is not None else None,
        )
        if (
            retained
            and block_limit is None
            and case.get("secondary_threshold_eV") is None
            and case.get("cone_split") is None
        ):
            if core == "per-electron" and BACKEND.name == "cpu":
                plan.first_limit = _first_stop(settings, plan.floor)
            elif (
                core == "cuda"
                and BACKEND.name in CUPY_BACKENDS
                and _device_prefix_safe(case, settings)
            ):
                first = _device_first_stop(settings, plan.floor)
                if REAL == np.float32:
                    plan.device_first = first
                else:
                    plan.probe_freeze = _probe_fp64_freeze(case, settings, first)
                if case.get("line_roulette") is None and (plan.device_first or plan.probe_freeze):
                    plan.after_brem = _after_early_brem(settings, first, plan.floor)
        return plan

    def device_stop(self, start: int, stop: int, brem_count: int | None) -> int:
        """Try an early stop without moving the ordinary reduction boundaries."""
        if start == 0 and self.device_first is not None:
            return min(stop, self.device_first)
        if start and start == brem_count and self.after_brem is not None:
            if (stop - self.after_brem) * self.rows_per_electron >= MIN_RESTART_SAVINGS:
                return self.after_brem
        return stop

    def next_stop(self, start: int, next_point: int | None, limit: int) -> int:
        """End of the chunk starting at ``start``, within ``(start, limit]``."""
        size = self.first_limit if start == 0 else self.floor
        if self.rows_per_electron > 0.0:
            fits = int(self.budget_bytes / (self.rows_per_electron * MEASURE_BYTES_PER_ROW))
            size = max(self.floor, fits)
        target = start + self.floor
        if next_point is not None and next_point - start >= self.floor:
            target = next_point
        stop = max(start + 1, min(target, start + size, limit))
        if self.monitor_limit is not None:
            stop = min(stop, start + self.monitor_limit)
        # A streamed route's bound wins even over a legacy chunk-floor hint.
        if isinstance(self.block_limit, Integral):
            stop = min(stop, start + max(1, int(self.block_limit)))
        elif isinstance(self.block_limit, MemoryBlockSizer):
            stop = self.block_limit.next_stop(start, stop)
            self.block_limit.spans.append((start, stop))
        return stop

    def observe(
        self, start: int, stop: int, block: Mapping[str, Any], *, cut: int | None = None
    ) -> None:
        """Size from the full launch. Only the predicted freeze can shorten its restart."""
        # FP64 may have measured just a prefix of a full transport block.
        realized = stop if cut is None else cut
        if start or realized != (self.device_first or self.probe_freeze):
            self.after_brem = None
        self.first_limit = self.floor  # including a later realized-range replay
        self.device_first = None
        self.probe_freeze = None
        ids = block.get("electron_id")
        rows = 0 if ids is None else int(ids.shape[0])
        self.rows_per_electron = max(self.rows_per_electron, rows / max(stop - start, 1))
        if isinstance(self.block_limit, MemoryBlockSizer):
            self.block_limit.observe(start, stop, block)


@dataclass(frozen=True)
class ScoringBatchTuner:
    """Learn scoring throughput on useful work, independently of transport.

    The seed comes from the CPU and RTX 5080 probes in #2069. Interleave
    three sizes so changes in history cost are less likely to favor one.
    Immutable state lets a block retry or checkpoint restore the exact search.
    """

    seed: int
    warmed: bool = False
    costs: tuple[float, ...] = ()
    chosen: int | None = None

    @classmethod
    def for_backend(cls):
        return cls(5_000 if BACKEND.name == "cpu" else 524_288)

    @property
    def candidates(self) -> tuple[int, int, int]:
        return self.seed, self.seed * 2, self.seed // 2

    @property
    def target(self) -> int:
        return self.chosen or self.candidates[len(self.costs) % 3]

    def observe(self, rows: int, seconds: float) -> "ScoringBatchTuner":
        """Skip warm-up, short tails and oversized single histories."""
        if self.chosen or not 0.9 * self.target <= rows <= self.target or seconds <= 0:
            return self
        if not self.warmed:
            return replace(self, warmed=True)
        costs = (*self.costs, seconds / rows)
        if len(costs) < 9:
            return replace(self, costs=costs)
        rates = [median(costs[i::3]) for i in range(3)]
        best = min(range(3), key=rates.__getitem__)
        # Keep the measured starting point when the difference is small.
        chosen = self.candidates[best] if rates[best] < 0.95 * rates[0] else self.seed
        return replace(self, costs=costs, chosen=chosen)
