"""Replayable fixed-width CPU lockstep blocks (#1964).

Split after sampling the entire incident population. Only a block's mutable
state, generator and scratch rows are private. Its immutable tables and
counter keys remain views of the population. This also handles GDF records
and the primary pass of a cascade without resampling either.
"""

from dataclasses import replace

import numpy as np

from .._lockstep import LOCKSTEP_BLOCK_SIZE
from . import fixed_buffers
from ._host_array_claims import copy_host_arrays
from .events import TransportStepLimitError
from .host_memory import admit_host_allocation, reserve_or_raise


def lockstep_rng(seed, start):
    """Keep the legacy generator in block 0; reserve a separate child tree thereafter."""
    if start == 0:
        return np.random.default_rng(seed)
    child = np.random.SeedSequence(seed, spawn_key=(0x1964, start // LOCKSTEP_BLOCK_SIZE))
    return np.random.default_rng(child)


def _block_entry(entry, sl):
    """Every attempt starts from the same unmodified incident state."""
    alive, clock, pos, dirs, energy = copy_host_arrays(
        (entry.alive[sl], entry.clock[sl], entry.pos[sl], entry.dirs[sl], entry.E_keV[sl]),
        "lockstep entry state",
    )
    return replace(entry, alive=alive, clock=clock, pos=pos, dirs=dirs, E_keV=energy)


def _keyed_args(args, sl):
    # Both the hard-inelastic and radiative kernels take the keys first.
    return None if args is None else (args[0][sl], *args[1:])


def _detach(rows, vacuum, lo):
    """Return a block's emitted prefixes with absolute electron IDs.

    A pool task copies them out of its full fixed reservation: the copies are
    the coordinator's retained output, not worker scratch, so they outlive the
    task token and are admitted against host headroom only. Charging them to
    ``worker_memory`` refused blocks the serial path completes (#1964, Queen
    job 22675: W 1 MeV, 513 MiB of rows against 146 MiB left in a token).

    A block on the coordinator returns views instead: the coordinator appends
    them before it starts the next block, so each row is copied once (#1964,
    Queen job 22694: a copy here plus a final join cost more than blocking
    saved in the kernel).
    """
    from ._lockstep_pool import in_pool_worker

    if in_pool_worker():
        phase = "lockstep compacted rows"
        size = sum(a.nbytes for a in rows.values()) + sum(a.nbytes for a in vacuum)
        admit_host_allocation(size, phase)
        with reserve_or_raise(phase):
            rows = {key: a.copy() for key, a in rows.items()}
            vacuum = tuple(a.copy() for a in vacuum)
    if lo:
        # Private scratch or private copies: shifting in place is safe.
        rows["seg_id"] += lo
        if vacuum[-1].size:
            vacuum[-1][:] += lo
    return rows, vacuum


def _run_block(t, lo, hi, allocate, dispatch):
    sl = slice(lo, hi)
    start = int(t.inputs._electron_start) + lo
    p = replace(t.inputs, Ne=hi - lo, _electron_start=start, transport_progress=None)
    c = replace(t.controls, E_cut=t.controls.E_cut[sl])

    def attempt(inputs, _launch, offset, controls):
        # The parent owns this disjoint output slice. A failed attempt may
        # already have added loss to it, so reset before every replay.
        loss = t.stragg_dE[sl]
        loss.fill(0)
        block = replace(
            t,
            inputs=inputs,
            controls=controls,
            entry=_block_entry(t.entry, sl),
            rng=lockstep_rng(inputs.seed, offset),
            buffers=allocate(inputs, controls, t.sec_on),
            transport_keys=t.transport_keys[sl],
            stragg_dE=loss,
            stragg_stream_keys=t.stragg_stream_keys[sl] if t.straggle_on else t.stragg_stream_keys,
            inelastic_args=_keyed_args(t.inelastic_args, sl),
            radiative_args=_keyed_args(t.radiative_args, sl),
        )
        outcome = dispatch(block)
        if outcome.n_step_limited:
            raise TransportStepLimitError(outcome.n_step_limited, inputs.Ne, inputs.max_steps)
        rows, vacuum = _detach(
            {key: a[: outcome.nseg] for key, a in block.buffers.items()},
            outcome.vacuum,
            lo,
        )
        return rows, replace(outcome, vacuum=vacuum)

    return fixed_buffers.replay_fixed_buffers(p, None, start, c, attempt)


def _append(columns, key, part):
    """Grow one ordered output column in place and copy a block's rows into it.

    Large NumPy buffers are ``realloc``-ed, so growth remaps the rows already
    written instead of copying them, and no second full-size join is needed.
    """
    phase = "lockstep ordered rows"
    admit_host_allocation(part.nbytes, phase)
    head = columns.get(key)
    with reserve_or_raise(phase):
        if head is None:
            columns[key] = part.copy(order="C")
            return
        n = len(head)
        head.resize((n + len(part), *head.shape[1:]), refcheck=False)
    head[n:] = part


def run_lockstep_blocks(t, allocate, dispatch):
    """Return one prepared pass and one outcome in canonical block order."""
    from ._lockstep_pool import in_pool_worker, map_lockstep_blocks

    p = t.inputs
    width = LOCKSTEP_BLOCK_SIZE
    steps = min(p.max_steps, fixed_buffers.FIXED_BUFFER_INITIAL_STEPS)
    # A task token also holds its private copy of the block's entry state.
    e = t.entry
    entry = sum(a[:width].nbytes for a in (e.alive, e.clock, e.pos, e.dirs, e.E_keV))
    required = fixed_buffers.fixed_bytes(p, t.controls, width * steps) + entry
    columns, legs = {}, {}
    totals = dict.fromkeys(("nseg", "n_back", "n_trans", "n_side", "n_cutoff"), 0)

    reuse = {}

    def scratch(inputs, controls, sec_on):
        """Blocks on the coordinator share one reservation whose pages are already resident.

        Each block's views are appended before the next block starts, so
        reuse never overwrites rows still being read. Pool tasks own theirs.
        """
        if in_pool_worker():
            return allocate(inputs, controls, sec_on)
        n = inputs.Ne * inputs.max_steps
        if reuse.get("rows", 0) < n:
            reuse.clear()  # Release the smaller rows before a replay reserves more.
            reuse["buffers"], reuse["rows"] = allocate(inputs, controls, sec_on), n
        return {key: a[:n] if len(a) else a for key, a in reuse["buffers"].items()}

    def run_block(lo, hi):
        return _run_block(t, lo, hi, scratch, dispatch)

    with map_lockstep_blocks(run_block, p.Ne, required) as results:
        for _lo, hi, value in results:
            rows, outcome = value
            for key, part in rows.items():
                _append(columns, key, part)
            for index, part in enumerate(outcome.vacuum):
                _append(legs, index, part)
            for key in totals:
                totals[key] += getattr(outcome, key)
            if p.transport_progress is not None:
                p.transport_progress(hi, p.Ne)
            # Release a serial block's scratch before the next one reserves.
            del value, rows, part
    vacuum = tuple(legs[index] for index in range(len(legs)))
    return replace(t, buffers=columns), replace(
        outcome, **totals, stragg_dE=t.stragg_dE, vacuum=vacuum
    )
