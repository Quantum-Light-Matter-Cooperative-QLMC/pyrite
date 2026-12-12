"""Replayable fixed-width CPU lockstep blocks (#1964).

Split after sampling the entire incident population. Only a block's mutable
state, generator and scratch rows are private. Its immutable tables and
counter keys remain views of the population. This also handles GDF records
and the primary pass of a cascade without resampling either.
"""

from dataclasses import replace
from math import prod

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

    A block on the coordinator already wrote its rows in place, into a window
    of the ordered output, and returns views of them: no copy (#1964, Queen
    job 22694: a copy here plus a final join cost more than blocking saved in
    the kernel).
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


def _address(array, row=0):
    return array.__array_interface__["data"][0] + row * array.strides[0]


class _OrderedColumns:
    """Join blocks in order into fresh, lazily backed output columns.

    A coordinator block writes its fixed rows in place, through a window
    after the rows already joined, so serial rows are never copied. Pool
    blocks are copied in once. Capacity follows the rows per electron joined
    so far, plus headroom; untouched capacity is never written and stays
    unbacked. A fresh full-size ``np.empty`` is mmap-ed and hugepage-advised
    by NumPy, as the unblocked reservation is; ``realloc`` growth was not,
    and its 4 KiB faults were the whole serial gap (#1964, Queen job 22729:
    Si 4096 kernel 2.84 s vs 3.03 s unblocked, append 0.62 s, 80x the faults).
    """

    _HEADROOM = 1.25
    _PHASE = "lockstep ordered rows"

    def __init__(self, electrons):
        self.electrons = electrons
        self.done = 0
        self.arrays = {}
        self.rows = {}

    def _projected(self, rows, done):
        return int(rows * self.electrons / done * self._HEADROOM) if done else 0

    def _room(self, key, need, tail, dtype, projected):
        """Return ``key``'s column with capacity for ``need`` rows."""
        n = self.rows.get(key, 0)
        head = self.arrays.get(key)
        if head is not None and need <= len(head):
            return head
        # The joined rows and their new home are live together while growing.
        admit_host_allocation(need * prod(tail) * np.dtype(dtype).itemsize, self._PHASE)
        grown = 0 if head is None else len(head) * 3 // 2
        with reserve_or_raise(self._PHASE):
            fresh = np.empty((max(need, projected, grown), *tail), dtype)
        if head is not None and n:
            fresh[:n] = head[:n]
        self.arrays[key] = fresh
        return fresh

    def window(self, schema, *, grooved):
        """Writable fixed rows for the next coordinator block, after the joined rows."""
        fixed_buffers.admit_fixed_rows(schema, grooved=grooved)
        views = {}
        for key, (rows, tail, dtype) in schema.items():
            n = self.rows.get(key, 0)
            projected = self._projected(n, self.done) + rows
            views[key] = self._room(key, n + rows, tail, dtype, projected)[n : n + rows]
        return views

    def append(self, key, part, done):
        self.done = done
        n = self.rows.get(key, 0)
        need = n + len(part)
        head = self.arrays.get(key)
        in_place = head is not None and len(part) and _address(part) == _address(head, n)
        if len(part) and not in_place:
            projected = self._projected(need, done)
            head = self._room(key, need, part.shape[1:], part.dtype, projected)
            admit_host_allocation(part.nbytes, self._PHASE)
            head[n:need] = part
        elif head is None:
            self.arrays[key] = part[:0].copy()
        self.rows[key] = need

    def result(self):
        return {key: a[: self.rows[key]] for key, a in self.arrays.items()}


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
    columns, legs = _OrderedColumns(p.Ne), _OrderedColumns(p.Ne)
    totals = dict.fromkeys(("nseg", "n_back", "n_trans", "n_side", "n_cutoff"), 0)

    def scratch(inputs, controls, sec_on):
        """Pool tasks own their fixed rows; a coordinator block writes in place."""
        if in_pool_worker():
            return allocate(inputs, controls, sec_on)
        schema = fixed_buffers.row_schema(inputs, controls, sec_on, inputs.Ne * inputs.max_steps)
        return columns.window(schema, grooved=inputs.groove is not None)

    def run_block(lo, hi):
        return _run_block(t, lo, hi, scratch, dispatch)

    with map_lockstep_blocks(run_block, p.Ne, required) as results:
        for _lo, hi, value in results:
            rows, outcome = value
            for key, part in rows.items():
                columns.append(key, part, hi)
            for index, part in enumerate(outcome.vacuum):
                legs.append(index, part, hi)
            for key in totals:
                totals[key] += getattr(outcome, key)
            if p.transport_progress is not None:
                p.transport_progress(hi, p.Ne)
            # Drop a pool block's private rows before collecting the next one.
            del value, rows, part
    joined = legs.result()
    vacuum = tuple(joined[index] for index in range(len(joined)))
    return replace(t, buffers=columns.result()), replace(
        outcome, **totals, stragg_dE=t.stragg_dE, vacuum=vacuum
    )
