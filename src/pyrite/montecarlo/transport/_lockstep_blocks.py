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
from ._host_array_claims import active_transport_reservation, copy_host_arrays
from .events import TransportStepLimitError
from .host_memory import HostMemoryResourceError, admit_host_allocation, reserve_or_raise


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


def _detach(rows, vacuum, lo, fixed_size):
    """Copy the emitted prefixes out of the worker's full fixed reservation."""
    phase = "lockstep compacted rows"
    size = sum(a.nbytes for a in rows.values()) + sum(a.nbytes for a in vacuum)
    token = active_transport_reservation()
    if token is None:
        from ._lockstep_pool import check_lockstep_scratch

        check_lockstep_scratch(fixed_size + size)
    else:
        available = token.capacity_bytes - token.claimed_bytes
        if size > available:
            raise HostMemoryResourceError(phase, size, available)
    # These copies belong to the coordinator and may outlive the task token.
    admit_host_allocation(size, phase)
    with reserve_or_raise(phase):
        compact = {key: a.copy() for key, a in rows.items()}
        legs = tuple(a.copy() for a in vacuum)
    if lo:
        compact["seg_id"] += lo
        legs[-1][:] += lo
    return compact, legs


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
        fixed_size = fixed_buffers.fixed_bytes(inputs, controls, inputs.Ne * inputs.max_steps)
        rows, vacuum = _detach(
            {key: a[: outcome.nseg] for key, a in block.buffers.items()},
            outcome.vacuum,
            lo,
            fixed_size,
        )
        return rows, replace(outcome, vacuum=vacuum)

    return fixed_buffers.replay_fixed_buffers(p, None, start, c, attempt)


def _join(parts):
    """Release compact pieces column by column to bound the peak of the join."""
    phase = "lockstep column join"
    admit_host_allocation(sum(part.nbytes for part in parts), phase)
    with reserve_or_raise(phase):
        result = np.concatenate(parts)
    parts.clear()
    return result


def run_lockstep_blocks(t, allocate, dispatch):
    """Return one prepared pass and one outcome in canonical block order."""
    from ._lockstep_pool import map_lockstep_blocks

    p = t.inputs
    width = LOCKSTEP_BLOCK_SIZE
    steps = min(p.max_steps, fixed_buffers.FIXED_BUFFER_INITIAL_STEPS)
    required = fixed_buffers.fixed_bytes(p, t.controls, width * steps)
    columns = {key: [] for key in fixed_buffers.row_schema(p, t.controls, t.sec_on, 0)}
    legs = [[] for _ in range(5)]
    totals = dict.fromkeys(("nseg", "n_back", "n_trans", "n_side", "n_cutoff"), 0)

    def run_block(lo, hi):
        return _run_block(t, lo, hi, allocate, dispatch)

    with map_lockstep_blocks(run_block, p.Ne, required) as results:
        for _lo, hi, value in results:
            rows, outcome = value
            for key in columns:
                columns[key].append(rows[key])
            for parts, array in zip(legs, outcome.vacuum, strict=True):
                parts.append(array)
            for key in totals:
                totals[key] += getattr(outcome, key)
            if p.transport_progress is not None:
                p.transport_progress(hi, p.Ne)
            del value, rows
    buffers = {key: _join(parts) for key, parts in columns.items()}
    vacuum = tuple(_join(parts) for parts in legs)
    return replace(t, buffers=buffers), replace(
        outcome, **totals, stragg_dE=t.stragg_dE, vacuum=vacuum
    )
