"""Electron-block transport driver for adaptive electron counts (#361).

Transports electrons ``[0, N)`` as consecutive blocks ``[kB, (k+1)B)`` on the
per-electron/CUDA cores or in whole canonical lockstep blocks. Joins the block
results into the result one call over ``[0, N)`` returns, bit for bit.

The equivalence rests on three properties:

* the per-electron cores address random inputs by ``(seed, electron, draw)`` -- transport,
  hard-collision, radiative and straggling keys through ``stream_keys(...,
  start=)``, and spot, Twiss and energy-spread draws through the per-electron
  counter streams inside their child namespaces -- so a block draws exactly its
  slice of the larger run;
* lockstep uses one shared generator per canonical block. Preserving its
  boundaries and step-major order inside it also preserves the single call's
  row order, just as concatenating electron-major per-electron blocks does;
* the two population-wide host steps are redone once over the joined result:
  the bunch centroid subtraction (a property of the realized population) and
  the hard-photon direction completion (one sequential generator over rows).

Only fixed-count runs may use lockstep. An arbitrary monitored stop needs
the counter-addressed streams.
This is internal API: the stopping rule, estimators, and the public ``"auto"``
electron count build on it, and so do history shards (#1387): an
:class:`ElectronShard` transports one range ``[start, stop)`` in another
process and hands its unfinalized join to the block consumer; a
:class:`ShardJoin` joins those shard results in electron order and finalizes
once, as one call over ``[0, N)`` would. Both travel as ``block_electrons``.
"""

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial, wraps
from typing import Any

import numpy as np

from ..._backend import BACKEND, CUPY_BACKENDS
from .._lockstep import LOCKSTEP_BLOCK_SIZE
from ..transport.beam_entry import bunch_front_delay_ang, face_arrival_delay_ang
from ..transport.beam_prefetch import BeamEntryPrefetch
from ..transport.kinematics import _sample_bunch_offsets
from .case_tables import _case_radiative_kwargs
from .cutoffs import cutoff_floor
from .step_budget import retry_step_budget

#: Integer result fields that add across disjoint electron blocks.
_ADDITIVE_COUNTS = (
    "Ne",
    "n_backscattered",
    "n_transmitted",
    "n_side_exited",
    "n_missed",
    "n_cutoff_stopped",
    "n_step_limited",
    "n_stopped",
)
#: Fields holding a block-local electron index, shifted to the global one.
_ELECTRON_INDEX_FIELDS = ("electron_id", "elec_id", "vacuum_elec_id")
_PRIMARY_FIELDS = (
    "initial_r_ang",
    "initial_v_hat",
    "initial_E_keV",
    "initial_t0_ang",
    "straggle_dE_keV",
)
#: Bunch keyword arguments withheld from blocks and applied after the join.
BUNCH_KWARGS = ("bunch_length_fs", "long_shape", "long_offsets_fs", "longitudinal_distribution")


def electron_blocks(n_electrons: int, block_electrons: int) -> list[tuple[int, int]]:
    """Half-open ``[start, stop)`` electron ranges of size ``block_electrons``.

    The last block is short when ``block_electrons`` does not divide
    ``n_electrons``; ``n_electrons == 0`` gives no blocks.
    """
    n, b = int(n_electrons), int(block_electrons)
    if n < 0:
        raise ValueError("n_electrons must be non-negative")
    if b < 1:
        raise ValueError("block_electrons must be a positive integer")
    return [(start, min(start + b, n)) for start in range(0, n, b)]


@dataclass(frozen=True, slots=True)
class ElectronShard:
    """Transport only electrons ``[start, stop)``, ``block_electrons`` at a time (#1387).

    Passed as ``block_electrons`` with a block consumer: the consumer receives
    the range's unfinalized join once -- global electron indices, the range's
    additive counts, no population-wide fields (bunch timing, completed
    hard-photon vectors) -- and only the counts return. :class:`ShardJoin`
    redoes the population-wide fields once.
    """

    start: int
    stop: int
    block_electrons: int


@dataclass(frozen=True, slots=True)
class ShardJoin:
    """Join :class:`ElectronShard` results in electron order instead of transporting (#1387).

    ``shards`` must cover ``[0, N)`` contiguously in order; the join is then
    the result one call over ``[0, N)`` returns, bit for bit.
    """

    shards: tuple[dict[str, Any], ...]


def guard_transport_phase(function):
    """A ShardJoin completes existing rows on the scorer. It never transports."""
    from ..._device_access import runner_entry_scope

    @wraps(function)
    def guarded(*args, **kwargs):
        blocks = args[5] if len(args) > 5 else kwargs.get("block_electrons")
        with runner_entry_scope("scoring" if isinstance(blocks, ShardJoin) else "transport"):
            return function(*args, **kwargs)

    return guarded


def _is_array(value) -> bool:
    return hasattr(value, "shape") and hasattr(value, "dtype") and len(value.shape) >= 1


def block_transport_core(case, requested, core, blocks, monitor):
    """Preserve fixed lockstep histories, including on memory refusal.

    Only monitored prefixes and streamed cascades still require individual
    electron streams. Respect explicit or inherited lockstep pins there.
    """
    from ..realization import effective_core_pin

    if blocks is None or core != "lockstep":
        return core
    if monitor is None and case.get("secondary_threshold_eV") is None:
        return core
    if requested != "auto" or effective_core_pin():
        raise ValueError("monitored or cascade blocks need per-electron or CUDA transport")
    return "per-electron"


def _lockstep_shard(shard, total):
    """Admit only complete canonical blocks and the population's final tail."""
    from .stream_sizing import lockstep_limit

    def check(start, stop):
        if start % LOCKSTEP_BLOCK_SIZE or (stop != total and stop % LOCKSTEP_BLOCK_SIZE):
            raise ValueError(
                f"lockstep shard [{start}, {stop}) must align to {LOCKSTEP_BLOCK_SIZE} "
                f"electrons except at the population end ({total})"
            )

    if isinstance(shard, ElectronShard):
        check(shard.start, shard.stop)
        size = lockstep_limit(shard.block_electrons, shard.stop - shard.start)
        return ElectronShard(shard.start, shard.stop, size)
    start = 0
    for rows in shard.shards:
        stop = start + int(rows["Ne"])
        check(start, stop)
        start = stop
    return shard


def _xp_of(value):
    return np if isinstance(value, np.ndarray) else BACKEND.xp


def _concatenate(parts: list[Any]):
    """Join ``parts`` in their shared namespace, or on the host when they mix."""
    on_host = [isinstance(part, np.ndarray) for part in parts]
    if all(on_host):
        return np.concatenate(parts)
    if any(on_host):
        return np.concatenate([BACKEND.to_cpu(part) for part in parts])
    return BACKEND.xp.concatenate(parts)


# Population-wide hard-photon vectors; finalize_population_fields rebuilds them.
_RECOMPLETED_FIELDS = ("hard_radiative_direction", "hard_radiative_target_momentum_eV_c")


def _globalize(block: dict[str, Any], start: int) -> dict[str, Any]:
    """Shift a block result's electron indices by ``start``, keeping aliases."""
    if not start:
        return block
    shifted: dict[int, Any] = {}
    for key in _ELECTRON_INDEX_FIELDS:
        value = block.get(key)
        if value is None:
            continue
        if id(value) not in shifted:
            shifted[id(value)] = value + start
        block[key] = shifted[id(value)]
    return block


def merge_electron_blocks(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Join globalized block results in electron order.

    Arrays concatenate (per-electron and per-row alike, since both are
    electron-major), counts add, and metadata is taken from the first block.
    A field that aliases another in the first block aliases it in the join.
    A field whose parts mix device and host arrays (blocks completed after a
    transport OOM fail-over come back on the host) joins host copies.
    """
    if not blocks:
        raise ValueError("no electron blocks to merge")
    first = blocks[0]
    merged: dict[str, Any] = {}
    joined: dict[int, Any] = {}
    for key, value in first.items():
        if key == "cone_split" and value is not None:
            from .cone_split_strata import merge_split_records

            merged[key] = merge_split_records([b[key] for b in blocks])
        elif key in _ADDITIVE_COUNTS:
            merged[key] = sum(int(b[key]) for b in blocks)
        elif _is_array(value):
            if id(value) not in joined:
                joined[id(value)] = _concatenate([b[key] for b in blocks])
            merged[key] = joined[id(value)]
        else:
            merged[key] = value
    return merged


def finalize_population_fields(
    result: dict[str, Any],
    *,
    seed: int,
    bunch: Mapping[str, Any],
    bremslib_tables=None,
) -> dict[str, Any]:
    """Redo the two population-wide host steps over the joined result.

    Bunch offsets are re-sampled for all ``result["Ne"]`` electrons (each raw
    draw is counter-addressed; only the centroid needs the population) and
    gathered onto rows exactly as ``simulate_trajectories`` does. Hard-photon
    directions are re-completed over the joined rows in their final order.

    Validation: longitudinal-bunch-sampling
    """
    n_electrons = int(result["Ne"])
    t0_electron = _sample_bunch_offsets(
        n_electrons,
        bunch.get("bunch_length_fs"),
        bunch.get("long_shape", "gaussian"),
        bunch.get("long_offsets_fs"),
        seed,
        bunch.get("longitudinal_distribution"),
    )
    # Blocks ran without bunch arguments; restore imposed front and geometric
    # face-arrival delays exactly as in a single call.
    t0_electron = t0_electron + bunch_front_delay_ang(
        result.get("beam_entry"), result["initial_r_ang"]
    )
    t0_electron = t0_electron + face_arrival_delay_ang(
        result.get("beam_entry"), result["initial_r_ang"], result["initial_E_keV"]
    )
    elec_id = result["electron_id"]
    xp = _xp_of(elec_id)
    t0_by_electron = t0_electron if xp is np else xp.asarray(t0_electron)
    result["initial_t0_ang"] = t0_electron.copy()
    result["t0_ang"] = t0_by_electron[elec_id] if elec_id.size else xp.empty(0, dtype=float)
    vac_id = result["vacuum_elec_id"]
    result["vacuum_t0_ang"] = t0_electron[vac_id] if vac_id.size else np.empty(0, dtype=float)
    if "hard_radiative_k_eV" in result:
        from ..transport.hard_radiative import complete_hard_radiative_events

        complete_hard_radiative_events(result, bremslib_tables, seed)
    return result


def transport_shard_range(
    simulate_block: Callable[[int, int], dict[str, Any]],
    start: int,
    stop: int,
    block_electrons: int,
) -> dict[str, Any]:
    """Unfinalized join of electrons ``[start, stop)`` run in blocks (#1387).

    Exactly the blocks :func:`transport_electron_blocks` keeps for that range:
    globalized, with the population-wide hard-photon vectors cleared, merged
    without :func:`finalize_population_fields`. Merging such shard joins in
    electron order equals merging all their blocks, since arrays concatenate
    and counts add.
    """
    if not 0 <= start < stop:
        raise ValueError("an electron shard must cover a nonempty [start, stop) range")
    blocks = []
    for lo, hi in electron_blocks(stop - start, block_electrons):
        block = _globalize(simulate_block(start + lo, start + hi), start + lo)
        if "hard_radiative_k_eV" in block:
            block.update(dict.fromkeys(_RECOMPLETED_FIELDS))
        blocks.append(block)
        del block
    return merge_electron_blocks(blocks)


def _shard_transport(shard, simulate_block, case, beam_kw, n_electrons, monitor, consume):
    """Run one :class:`ElectronShard`, or join and finalize a :class:`ShardJoin` (#1387)."""
    if monitor is not None:
        raise ValueError("history shards are fixed-count transport only")
    if isinstance(shard, ElectronShard):
        if shard.stop > n_electrons or consume is None:
            raise ValueError(f"electron shard {shard} needs a consumer and a range within N")
        rows = transport_shard_range(simulate_block, shard.start, shard.stop, shard.block_electrons)
        consume(rows)
        return {key: int(rows[key]) for key in _ADDITIVE_COUNTS}
    if consume is not None:
        raise ValueError("a shard join returns the joined rows; it takes no consumer")
    merged = merge_electron_blocks(list(shard.shards))
    if int(merged["Ne"]) != n_electrons:
        raise ValueError(f"shards hold {merged['Ne']} electrons; the case has {n_electrons}")
    return finalize_population_fields(
        merged,
        seed=case["seed"],
        bunch={k: beam_kw[k] for k in BUNCH_KWARGS},
        bremslib_tables=_case_radiative_kwargs(case).get("bremslib_tables"),
    )


def _stream_electron_blocks(
    simulate_block,
    n_electrons,
    block_electrons,
    consume,
    replay_block,
    on_block,
    should_stop,
    *,
    lockstep=False,
):
    """Commit each scored block once; replay only its failed resident attempt."""
    from ..spectrum.cxr._coverage import collect_line_data_coverage
    from .recovery import transport_with_recovery
    from .stream_checkpoint import current_pass

    counts: dict[str, Any] = dict.fromkeys(_ADDITIVE_COUNTS, 0)
    checkpoint = current_pass()
    resumed = (
        0
        if checkpoint is None
        else checkpoint.resume(
            counts, None if isinstance(block_electrons, int) else block_electrons
        )
    )
    retries, events = 0, []
    sizer = None if isinstance(block_electrons, int) else block_electrons
    spans = (
        electron_blocks(n_electrons, block_electrons)
        if sizer is None
        else sizer.blocks(n_electrons, start=resumed, lockstep=lockstep)
    )
    spans = ((start, stop) for start, stop in spans if stop > resumed)
    from .stream_overlap import overlap_requested, stream_overlapped

    if checkpoint is None and overlap_requested(
        sizer, should_stop, n_electrons, block_electrons if sizer is None else 0
    ):
        # Uncommitted spans after a device OOM continue serially below.
        spans = stream_overlapped(spans, simulate_block, consume, on_block, _globalize, counts)
    for start, stop in spans:

        def score_block(resident, start=start, stop=stop):
            simulate = simulate_block if resident or replay_block is None else replay_block
            with nullcontext() if sizer is None else sizer.block_tuning(stop - start):
                block = simulate(start, stop)
            if sizer is not None:
                sizer.observe(start, stop, block)
            if on_block is not None:
                on_block(start, stop, block)
            block = _globalize(block, start)
            with collect_line_data_coverage():
                consume(block)
            return {key: int(block.get(key, 0)) for key in _ADDITIVE_COUNTS}

        try:
            block_counts, recovery = transport_with_recovery(score_block, replay_block is not None)
            for key in counts:
                counts[key] += block_counts[key]
            retries += recovery.get("_transport_gpu_oom_retries", 0)
            events.extend(recovery.get("_recovery_events", []))
            if checkpoint is not None:
                checkpoint.commit(stop, counts, sizer)
        finally:
            # score_block has returned: both raw rows and staged rows are dead.
            BACKEND.release_memory()
        if should_stop is not None and should_stop(stop):
            break
    if retries:
        counts.update(
            _transport_gpu_oom_retries=retries,
            _recovery_path="host_segments",
            _recovery_events=events,
        )
    return counts


def transport_electron_blocks(
    simulate_block: Callable[[int, int], dict[str, Any]],
    n_electrons: int,
    block_electrons: int,
    *,
    seed: int,
    bunch: Mapping[str, Any],
    bremslib_tables=None,
    on_block: Callable[[int, int, dict[str, Any]], None] | None = None,
    should_stop: Callable[[int], bool] | None = None,
    consume: Callable[[dict[str, Any]], None] | None = None,
    replay_block: Callable[[int, int], dict[str, Any]] | None = None,
    lockstep: bool = False,
) -> dict[str, Any]:
    """Transport ``[0, n_electrons)`` block by block and join the blocks.

    ``simulate_block(start, stop)`` must run ``simulate_trajectories`` for
    ``stop - start`` electrons with ``_electron_start=start``, the matching
    slice of any per-electron cutoffs, and no bunch arguments. ``on_block``
    (optional) sees each block's result as ``on_block(start, stop, block)``
    before the join, with block-local electron indices ``[0, stop - start)``
    exactly as ``simulate_block`` returned it -- the hook accumulators attach
    to; it must not mutate the block. ``should_stop(stop)`` (optional) is asked
    after each block's hook; ``True`` ends the run at ``stop`` electrons.

    Returns the result a single ``[0, n)`` call returns, bit for bit, where
    ``n`` is ``n_electrons`` or the earlier stop.

    With ``lockstep``, each block holds as many whole RNG groups as fit,
    including a possible short group at the end of the population.
    With ``consume``, ``block_electrons`` may be a
    :class:`.stream_sizing.MemoryBlockSizer` instead of a count (#868).

    ``consume`` (optional, #611) takes each globalized block instead of the
    join: no block is retained, the population-wide host steps are skipped,
    and only the additive counts are returned (see :mod:`.streamed_scoring`).
    With ``replay_block``, an allocator OOM replays only the failed block with
    host rows. The consumer must commit its state only after successful scoring.
    """
    if lockstep and isinstance(block_electrons, int):
        from .stream_sizing import lockstep_limit

        block_electrons = lockstep_limit(block_electrons, n_electrons)
    if consume is not None:
        return _stream_electron_blocks(
            simulate_block,
            n_electrons,
            block_electrons,
            consume,
            replay_block,
            on_block,
            should_stop,
            lockstep=lockstep,
        )
    blocks = []
    for start, stop in electron_blocks(n_electrons, block_electrons):
        block = simulate_block(start, stop)
        if on_block is not None:
            on_block(start, stop, block)
        block = _globalize(block, start)
        # The join re-completes these over its own rows.
        if "hard_radiative_k_eV" in block:
            block.update(dict.fromkeys(_RECOMPLETED_FIELDS))
        blocks.append(block)
        del block
        if should_stop is not None and should_stop(stop):
            break
    merged = merge_electron_blocks(blocks)
    blocks.clear()  # the join owns copies; release the blocks before finalizing
    return finalize_population_fields(
        merged, seed=seed, bunch=bunch, bremslib_tables=bremslib_tables
    )


def _primary_prefix(block, count, *, copy=True):
    """Recover an exact prefix from contiguous, complete midpoint histories.

    A replay also supplies the exit counts. Derive them only if *every*
    primary has a contiguous run ending in a recognized terminal event and
    the totals agree with the transport tallies. A miss or a zero-row
    electron invalidates this shortcut. Validation: adaptive-sample-size-stopping
    """
    from ..transport.events import SegmentEvent

    n = int(block["Ne"])
    ids = block["electron_id"]
    kinds = block.get("event_kind")
    if (
        not 0 < count < n
        or kinds is None
        or ids.size < n
        or kinds.shape != ids.shape
        or block.get("n_missed") != 0
        or block.get("n_step_limited") != 0
        or block.get("n_stopped") != block.get("n_cutoff_stopped")
        or "transport_diagnostics" in block
    ):
        return None
    xp = _xp_of(ids)
    ends = xp.flatnonzero(ids[1:] != ids[:-1])
    if ends.size != n - 1:
        return None
    ends = xp.concatenate((ends, xp.asarray([ids.size - 1])))
    # One small download, independent of the number of segment rows.
    last, primaries, events = BACKEND.to_cpu(xp.stack((ends, ids[ends], kinds[ends])))
    if not np.array_equal(primaries, np.arange(n)):
        return None
    result = dict(block, Ne=count)
    exits = (
        (SegmentEvent.EXIT_TOP, "n_backscattered"),
        (SegmentEvent.EXIT_BOTTOM, "n_transmitted"),
        (SegmentEvent.EXIT_SIDE, "n_side_exited"),
        (SegmentEvent.CUTOFF, "n_cutoff_stopped"),
    )
    for code, field in exits:
        matches = events == code
        if np.count_nonzero(matches) != block.get(field):
            return None
        result[field] = int(np.count_nonzero(matches[:count]))
    if sum(block[k] for _, k in exits) != n:
        return None
    result["n_stopped"] = result["n_cutoff_stopped"]
    return _prefix_columns(block, result, int(last[count - 1]) + 1, copy=copy)


def _prefix_columns(block, result, rows, *, copy):
    """Keep aliases. Only a transient monitor input may view the full allocation."""
    from ..spectrum.cxr._kernels import _SEG_ARRAYS

    segment_fields = (*_SEG_ARRAYS, "hard_radiative_k_eV", "hard_radiative_Z")
    total_rows = len(block["electron_id"])
    copied = {}
    for key, value in block.items():
        if not _is_array(value) or not len(value):
            continue
        if key in _PRIMARY_FIELDS and len(value) == block["Ne"]:
            size = result["Ne"]
        elif key in segment_fields and len(value) == total_rows:
            size = rows
        else:
            # E.g. vacuum flights or a new, separately indexed column.
            return None
        if id(value) not in copied:
            copied[id(value)] = value[:size].copy() if copy else value[:size]
        result[key] = copied[id(value)]
    return result


def _retained_device_prefix(block, count, deferred, consume):
    """Try trimming a retained device block. Replay on memory pressure."""
    if (
        not deferred
        or consume is not None
        or BACKEND.name not in CUPY_BACKENDS
        or not BACKEND.is_array(block.get("electron_id"))
    ):
        return None
    try:
        return _primary_prefix(block, count)
    except Exception as error:
        from . import _is_gpu_oom
        from .oom import _drop_traceback_locals

        if not _is_gpu_oom(error):
            raise
        _drop_traceback_locals(error)
        return None


def _probe_first_freeze(block, monitor, first):
    """Measure just the first complete FP64 band tile when it can decide.

    The coupled slab uses the same covered table over the entire transport
    range. Extending a fused band call preserves its row and cell thresholds
    but can change the depth mask of its last tile. Verify the actual rows
    before letting either monitor decide. If the prefix fails to qualify or
    does not freeze, on_block(0, ...) resets both monitors for the full call.
    Validation: adaptive-sample-size-stopping
    """
    from ..spectrum._brem_fp64_fused import _ROW_TILE, observe_band_prefix

    ids = block.get("electron_id")
    if not BACKEND.is_array(ids) or ids.size < 2 * _ROW_TILE:
        return None
    # Include the whole history containing the tile's last row. The band
    # scorer checks the actual emitting pieces, including any subdivisions.
    count = int(ids[_ROW_TILE - 1]) + 1
    if count <= first:
        return None
    sample = _primary_prefix(block, count, copy=False)
    if sample is None:
        return None
    # The last history can straddle two tiles. Let all earlier, verified
    # histories participate, including decisions after the first estimate.
    safe = count - 1
    with observe_band_prefix(safe) as checks:
        monitor.on_block(0, count, sample)
    if checks != [True]:
        return None
    stopped = monitor.should_stop(safe)
    if monitor.brem_count is None:
        return None
    return stopped, monitor.brem_count


def transport_monitored_blocks(
    simulate_block: Callable[[int, int], dict[str, Any]],
    plan,
    monitor,
    limit: int,
    *,
    seed: int,
    bunch: Mapping[str, Any],
    bremslib_tables=None,
    recheck: bool = False,
    consume: Callable[[dict[str, Any]], None] | None = None,
    recovery=None,
    stream_route: bool = False,
    cap_brem_prefix: bool = False,
    deferred_photons: bool = False,
) -> dict[str, Any]:
    """Transport ``[0, n)`` in chunks under a stopping monitor; return the fixed-``n`` join.

    ``plan`` (:class:`.stream_sizing.AdaptiveChunkPlan`) sizes each chunk from
    the monitor's next decision point. After each chunk the monitor visits
    its decision points; when it stops at ``d`` inside the chunk, or freezes
    the brem prefix there (``cut_at``), keep only ``[start, d)``. A plain
    retained GPU block with deferred photon completion can supply its own
    prefix and exit counts. Otherwise discard it and transport the prefix
    again. Streams are counter-addressed, so that prefix is
    the same electrons the chunk held, and the join over the kept chunks is
    the fixed-``n`` result bit for bit, whatever the chunk sizes.

    With ``recheck`` (realized-range replay) the run covers all of
    ``[0, limit)`` and the rule is applied at ``limit`` only. With
    ``consume`` each kept chunk is streamed and only the additive counts are
    returned, as in :func:`transport_electron_blocks`. A ``consume`` with a
    ``chunk_bound(start)`` method (> ``start``) caps each chunk's end there.

    ``recovery`` (optional, :class:`.recovery.ResidentBlockRecovery`) runs
    each chunk and the join, so a resident allocator OOM moves the kept chunks
    to the host and reruns only the failed chunk (#1269).

    ``stream_route`` (#1280): when the kept-bytes projection exceeds host
    headroom, or resident rows would overflow device headroom at the join or
    spectrum staging (#1274), raise
    :class:`.host_admission.StreamedAdaptiveRoute` instead of refusing.

    Validation: adaptive-sample-size-stopping
    """
    from . import _TRANSPORT_PROGRESS
    from .host_admission import AdaptiveHostAdmission
    from .stream_checkpoint import CheckpointCursor

    report = getattr(_TRANSPORT_PROGRESS.get(), "adaptive", None)
    admission = AdaptiveHostAdmission(limit, stream=stream_route and consume is None)
    blocks: list[dict[str, Any]] = []

    def simulate(start, stop):
        if recovery is None:
            return simulate_block(start, stop)
        return recovery.simulate(
            start,
            stop,
            blocks,
            admit_host=lambda: admission.check(blocks, start, force=True, phase="download"),
        )

    def measure(start, stop, block, first):
        if first is not None and deferred_photons and consume is None and not recheck:
            trial = _probe_first_freeze(block, monitor, first)
            if trial is not None:
                return trial
        monitor.on_block(start, stop, block)
        stopped = monitor.should_stop(stop, limit if recheck else None)
        return stopped, monitor.realized if stopped else monitor.cut_at

    def launch(start, stop):
        """Commit a shorter launch only at a real stop or independent freeze.

        Cutting a continuing block in two changes which electrons straddle
        CXR reduction units. On a miss measure the ordinary block from its
        original start. At zero the monitors reset themselves. Just after
        a freeze only the line monitor can advance.
        """
        trial = plan.device_stop(start, stop, getattr(monitor, "brem_count", None))
        if trial < stop and not recheck and consume is None:
            saved = monitor.cxr.fork() if start else None
            block = simulate(start, trial)
            stopped, cut = measure(start, trial, block, None)
            if stopped or (not start and getattr(monitor, "brem_count", None) is not None):
                return block, trial, stopped, cut
            if saved is not None:
                monitor.cxr = saved
            del block
        block = simulate(start, stop)
        first = plan.probe_freeze if start == 0 else None
        stopped, cut = measure(start, stop, block, first)
        return block, stop, stopped, cut

    def measured_block(start, stop):
        """Observe the launch, then commit only its realized prefix."""
        block, stop, stopped, cut = launch(start, stop)
        plan.observe(start, stop, block, cut=cut)
        if cut is not None and cut < stop:
            monitor.truncate(cut)
            block = _retained_device_prefix(block, cut - start, deferred_photons, consume)
            if block is None:
                block = simulate(start, cut)
            stop = cut
        return _globalize(block, start), stop, stopped

    counts: dict[str, Any] = dict.fromkeys(_ADDITIVE_COUNTS, 0)
    cursor = CheckpointCursor(counts, plan, monitor, enabled=consume is not None)
    start = cursor.start
    if cursor.finished:
        return counts
    while start < limit:
        point = monitor.next_point()
        stop = _chunk_stop(
            plan, consume, start, point, limit, monitor=monitor, cap_brem_prefix=cap_brem_prefix
        )
        if consume is None:
            admission.check(blocks, start)
        block, stop, stopped = measured_block(start, stop)
        if consume is not None:
            consume(block)
            for key in counts:
                counts[key] += int(block.get(key, 0))
        else:
            if "hard_radiative_k_eV" in block:
                block.update(dict.fromkeys(_RECOMPLETED_FIELDS))
            admission.check([*blocks, block], stop)
            blocks.append(block)
        del block
        if report is not None and (start == 0 or stopped or point != monitor.next_point()):
            report(monitor, plan, start, stop, limit, force=stopped or start == 0)
        start = stop
        cursor.commit(stop)
        if stopped:
            break
    if consume is not None:
        return counts
    admission.check(blocks, start, phase="join")
    if recovery is None:
        merged = merge_electron_blocks(blocks)
    else:
        merged = recovery.join(
            merge_electron_blocks,
            blocks,
            start,
            admit_host=lambda: admission.check(blocks, start, force=True, phase="download/join"),
        )
    blocks.clear()
    return finalize_population_fields(
        merged, seed=seed, bunch=bunch, bremslib_tables=bremslib_tables
    )


def _chunk_stop(plan, consume, start, point, limit, *, monitor=None, cap_brem_prefix=False):
    """Apply the live brem ceiling before the plan records a memory-sized span."""
    if cap_brem_prefix:
        cap = getattr(monitor, "brem_chunk_limit", None)
        if cap is not None:
            limit = cap(start, limit)
    stop = plan.next_stop(start, point, limit)
    # A sink may also need chunks aligned with fixed-route scoring blocks (#1461).
    bound = getattr(consume, "chunk_bound", None)
    return stop if bound is None else min(stop, bound(start))


class _TrackBudget:
    """Run-wide secondary-track budget over committed primary blocks (#923).

    The joined cascade fails iff its total descendant count exceeds
    ``DEFAULT_SECONDARY_TRACKS_PER_PRIMARY * N``. Each block may launch only
    what earlier *committed* blocks left, so a block run fails iff the joined
    run does, whatever the block size; a replayed block never counts twice.
    """

    def __init__(self, n_electrons):
        from ..transport.secondaries import DEFAULT_SECONDARY_TRACKS_PER_PRIMARY

        self.remaining = DEFAULT_SECONDARY_TRACKS_PER_PRIMARY * int(n_electrons)

    def wrap(self, consume):
        def consume_block(block):
            launched = sum(block["secondaries"]["tracks_per_generation"][1:])
            consume(block)
            self.remaining -= int(launched)

        return consume_block


def _prefix_max_energy(E0_keV, seed, beam_kw):
    """``max_energy(n)``: the table ``hi`` [keV] of electrons ``[0, n)``.

    The beam's strict upper bound :func:`.beam_entry.upper_beam_energy_keV`
    for every ``n`` (#1461), as a single beam-sampled call takes it: the
    tables do not depend on which energies a prefix realized, so an adaptive
    stop needs no energy-range replay for the beam. ``seed`` is unused, kept
    for the replay hook's signature.
    """
    from ..transport.beam_entry import upper_beam_energy_keV

    del seed
    upper = upper_beam_energy_keV(E0_keV, beam_kw.get("energy_spread_frac"))
    return lambda n: upper


def transport_case_blocks(
    keep,
    *,
    simulate,
    case,
    E_cut_by_electrons,
    block_electrons,
    beam_kw,
    lockstep=False,
    progress=None,
    monitor=None,
    consume=None,
):
    """Own the host entry worker for one block run, including recovery/stop.

    Contract and stopping behavior: :func:`_transport_case_blocks`.

    Validation: adaptive-sample-size-stopping
    """
    if lockstep and isinstance(block_electrons, ElectronShard | ShardJoin):
        block_electrons = _lockstep_shard(block_electrons, int(E_cut_by_electrons.size))
    limit = (
        block_electrons.stop
        if isinstance(block_electrons, ElectronShard)
        else int(E_cut_by_electrons.size)
    )
    with BeamEntryPrefetch(limit) as entries:
        return _transport_case_blocks(
            keep,
            simulate=partial(entries.run, simulate),
            case=case,
            E_cut_by_electrons=E_cut_by_electrons,
            block_electrons=block_electrons,
            beam_kw=beam_kw,
            lockstep=lockstep,
            progress=progress,
            monitor=monitor,
            consume=consume,
        )


def _defer_block_photons(case, monitor, consume):
    """Avoid sampling directions that would be discarded before the join."""
    if case.get("pair_production_model") is not None or case.get("positron_transport"):
        return False
    if consume is not None:
        # Streamed estimators never read completed photon directions (#864).
        return True
    # Plain retained blocks replace both vector fields in final row order.
    # Descendants and split copies may instead carry their own event records.
    return (
        case.get("secondary_threshold_eV") is None
        and case.get("cone_split") is None
        and (monitor is None or getattr(monitor, "defer_photon_completion", False))
    )


def _transport_case_blocks(
    keep,
    *,
    simulate,
    case,
    E_cut_by_electrons,
    block_electrons,
    beam_kw,
    lockstep=False,
    progress=None,
    monitor=None,
    consume=None,
):
    """The runner's block path: ``_transport_case``'s transport in electron blocks.

    ``simulate(keep, max_steps, start=, stop=, block_kw=)`` is the case's own
    ``simulate_trajectories`` closure; each block runs under the step-budget
    retry, without bunch arguments, and over the population's table energy
    range, so the joined result equals the single-call transport bit for bit.

    ``monitor`` (optional, :class:`.adaptive.StoppingMonitor`) runs the
    chunks of ``block_electrons``, then an
    :class:`.stream_sizing.AdaptiveChunkPlan`, through
    :func:`transport_monitored_blocks`. The chunks run over the table
    energy range of all ``E_cut_by_electrons.size`` electrons, the most the
    run may transport. When that range differs from the range of the realized
    population (an energy spread whose largest draw lies past the stop), the
    realized ``[0, n)`` is replayed over its own range -- the streams are
    counter-addressed, so the replay is the fixed-``n`` transport -- and the
    monitor recomputes its statistics. If the replay fails the stopping rule,
    grow to the next decision point and replay again until convergence or
    the maximum.

    ``consume`` (optional) streams blocks without joining them; see
    :func:`transport_electron_blocks`. With a ``monitor`` every monitored pass
    is measure-only (#1280): kept chunks go to ``consume`` and are released,
    and only the realized additive counts return. An energy-range replay
    restarts at electron 0, so ``consume`` must not keep state across passes:
    a sink with ``begin_pass(monitor)`` (#1397) is told before every pass and
    reads the monitor (its brem freeze) as each kept chunk arrives.

    A cascade (#1240) never joins blocks: the monitor reads streamed blocks
    (each primary's whole lineage-addressed cascade, descendants keyed to their
    root primary) and keeps none, and the realized ``[0, n)`` then runs as the
    fixed-``n`` transport, a single call (:func:`_fixed_cascade`).

    ``block_electrons`` may be a history shard (#1387): an
    :class:`ElectronShard` transports only its range and streams the
    unfinalized join to ``consume``; a :class:`ShardJoin` transports nothing
    and joins and finalizes published shards. Neither takes a monitor.

    Validation: adaptive-sample-size-stopping
    """
    n_electrons = int(E_cut_by_electrons.size)
    cascade = case.get("secondary_threshold_eV") is not None
    # Only a retained (kept-chunk) monitored run may switch route (#1280).
    stream_route = consume is None and getattr(monitor, "stream_route", False)
    if cascade and consume is None and monitor is None:
        # A joined block cascade would need nested metadata, cross-references
        # and generation ordering merged across blocks; only streaming exists.
        raise ValueError("secondary cascades run in electron blocks only for live streamed scoring")
    budget = _TrackBudget(n_electrons) if cascade else None
    # The budget the current streamed pass draws on; a cascade monitor pass
    # pushes a fresh one per pass (#1240).
    budgets = [] if budget is None else [budget]
    no_bunch = {"bunch_length_fs": None, "long_shape": "gaussian"}
    no_bunch |= {"long_offsets_fs": None, "longitudinal_distribution": None}
    max_energy_of = _prefix_max_energy(case["E0_keV"], case["seed"], beam_kw)

    def energy_range_of(n):
        return (cutoff_floor(E_cut_by_electrons, n), max_energy_of(n))

    energy_range = energy_range_of(n_electrons)
    defer_photons = _defer_block_photons(case, monitor, consume)

    def simulate_block(start, stop, keep=keep):
        block_kw: dict[str, Any] = {"_electron_start": start, "_energy_range_keV": energy_range}
        block_kw |= no_bunch
        if defer_photons:
            block_kw["_complete_hard_photons"] = False
        if budgets:
            block_kw["max_secondary_tracks"] = budgets[-1].remaining
        if progress is not None:

            def block_progress(done, _n, start=start):
                report = getattr(progress, "boundary", progress) if done >= _n else progress
                report(start + done, n_electrons)

            block_kw["transport_progress"] = block_progress
        return retry_step_budget(simulate, keep, start=start, stop=stop, block_kw=block_kw)

    run = partial(
        transport_electron_blocks,
        simulate_block,
        block_electrons=block_electrons,
        lockstep=lockstep,
        seed=case["seed"],
        bunch={k: beam_kw[k] for k in BUNCH_KWARGS},
        bremslib_tables=_case_radiative_kwargs(case).get("bremslib_tables"),
    )
    if isinstance(block_electrons, ElectronShard | ShardJoin):
        return _shard_transport(
            block_electrons, simulate_block, case, beam_kw, n_electrons, monitor, consume
        )
    if budget is not None and monitor is None:
        consume = budget.wrap(consume)
    if monitor is None:
        return run(
            n_electrons,
            consume=consume,
            replay_block=partial(simulate_block, keep=False) if keep and consume else None,
        )

    from .independent import experimental_brem_prefix_cap
    from .recovery import ResidentBlockRecovery
    from .stream_sizing import AdaptiveChunkPlan

    plan = (
        block_electrons
        if isinstance(block_electrons, AdaptiveChunkPlan)
        else AdaptiveChunkPlan(int(block_electrons))
    )

    # Kept chunks fail over to host rows per chunk, never as a whole-case replay;
    # a cascade keeps no chunks.
    recovery = ResidentBlockRecovery(simulate_block, keep)

    measure_only = consume is not None
    cap_brem_prefix = experimental_brem_prefix_cap(case)

    def monitored(n, recheck=False):
        from . import _announce_transport_pass
        from .stream_checkpoint import checkpoint_segment

        _announce_transport_pass("energy-range replay" if recheck else "stopping")
        sink = consume
        begin = getattr(consume, "begin_pass", None)
        if begin is not None:
            # Every pass restarts at electron 0: a stateful sink starts afresh (#1397).
            begin(monitor)
        if cascade:
            # Measure-only streamed pass on a fresh run-wide track budget (#1240).
            budgets.append(_TrackBudget(n_electrons))
            sink = budgets[-1].wrap(consume or _discard)
        # The cap flag joins the key only when set, so existing checkpoints still resume.
        segment = (n, recheck, energy_range) + ((True,) if cap_brem_prefix else ())
        with checkpoint_segment(segment):
            return transport_monitored_blocks(
                simulate_block,
                plan,
                monitor,
                n,
                seed=case["seed"],
                bunch={k: beam_kw[k] for k in BUNCH_KWARGS},
                bremslib_tables=_case_radiative_kwargs(case).get("bremslib_tables"),
                recheck=recheck,
                consume=sink,
                recovery=None if cascade else recovery,
                stream_route=stream_route,
                cap_brem_prefix=cap_brem_prefix,
                deferred_photons=defer_photons,
            )

    result = monitored(n_electrons)
    realized = int(result["Ne"])
    if energy_range_of(realized) != energy_range:
        monitor.replayed_transport = True
        while True:
            energy_range = energy_range_of(realized)
            # Replay changes interpolation tables and hence the measured
            # contributions. Recompute the moments and guards from the exact
            # transport we return; a stale pre-replay decision is insufficient.
            result = monitored(realized, recheck=True)
            if monitor.realized == realized:
                break
            realized = min(monitor.next_point() or n_electrons, n_electrons)
    if cascade and not measure_only:
        from . import _announce_transport_pass

        _announce_transport_pass("cascade")
        return _fixed_cascade(simulate, keep, monitor, realized, E_cut_by_electrons, case)
    result.update(recovery.metrics())
    return result


def _discard(_block) -> None:
    """A streamed pass that only measures keeps no block."""


def _fixed_cascade(simulate, keep, monitor, realized, E_cut_by_electrons, case):
    """The fixed-count cascade at the realized primaries, as one call (#1240).

    Blocks never join a cascade, so the monitor's streamed passes keep no rows;
    the returned transport is the fixed-``n`` run itself: bunch, table range
    and run-wide track cap of ``n`` primaries. Under an independent brem stop
    primaries past the brem prefix run to the line cutoff, as in the fixed
    case at the realized pair; their descendants keep the cascade threshold
    and, carrying their root primary's id, stay out of the brem population.

    Validation: adaptive-sample-size-stopping
    """
    cut = np.array(E_cut_by_electrons[:realized], dtype=np.float64)
    brem = getattr(monitor, "brem_count", None)
    if brem is not None:
        cut[brem:] = case.get("E_cut_lines_keV", 5.0)
    return retry_step_budget(simulate, keep, start=0, stop=realized, cut=cut)
