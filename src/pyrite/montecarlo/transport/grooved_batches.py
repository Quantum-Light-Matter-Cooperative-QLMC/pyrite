"""Batch adapter for the exact per-electron grooved CPU core (#972).

The generic per-electron batch driver (:func:`.batching._drive_per_electron_batches`)
owns segment capacity replay, compaction and exit counts. Grooved histories also
emit vacuum legs between relief facets. This adapter gives the grooved core the
generic driver's call signature. It allocates the per-batch vacuum slots,
replays the batch when one history overflows them, and keeps the compacted legs
of the last pass for each batch start.

Counter-addressed streams make a replay exact. Restoring the batch's mutable
entry state (position, direction, energy, clock) is enough, since the core resets
its per-history counters and straggling accumulator itself. Vacuum rows are
electron-major and leg-minor, a function of the electron index only, so they
are identical across batch and block partitions.
"""

from __future__ import annotations

import numpy as np

from .batching import _VACUUM_SCRATCH_ROW_BYTES, _capacity_for
from .continuation import _gather_index, _scatter_host

#: First vacuum slot budget per history; grows by replay when exceeded.
INITIAL_VACUUM_CAPACITY = 8

_EMPTY_VACUUM = (
    np.empty((0, 3), dtype=float),
    np.empty((0, 3), dtype=float),
    np.empty(0, dtype=float),
    np.empty(0, dtype=float),
    np.empty(0, dtype=np.int64),
)


def _alloc_vacuum(n):
    return (
        np.empty((n, 3), dtype=float),
        np.empty((n, 3), dtype=float),
        np.empty(n, dtype=float),
        np.empty(n, dtype=float),
        np.empty(n, dtype=np.int64),
    )


class GroovedVacuumCore:
    """Callable with the generic per-electron core signature, plus vacuum legs.

    ``groove_geometry`` is ``(spacing_ang, depth_ang, sin_tilt, cos_tilt)``.
    Call :meth:`vacuum` after the driver finishes to get the joined
    ``(start, end, E_keV, t_ang, electron_id)`` arrays.

    Validation: blazed-groove-geometry
    """

    def __init__(self, core, groove_geometry, config, capacity=None):
        self._core = core
        self._geometry = tuple(groove_geometry)
        self._config = config
        self._cap = max(1, int(INITIAL_VACUUM_CAPACITY if capacity is None else capacity))
        self._batches: dict[int, tuple] = {}

    def __call__(
        self,
        run,
        control,
        geometry,
        materials,
        mott,
        state,
        segments,
        pe_out,
        straggling,
        *physics_args,
    ):
        e, m = int(run[0]), int(run[1])
        _alive, clock, pos, dirs, E_keV, _E_cut = state
        sl = slice(e, e + m)
        snap = (pos[sl].copy(), dirs[sl].copy(), E_keV[sl].copy(), clock[sl].copy())
        seg_count, exit_code = pe_out
        while True:
            cap = self._cap
            bufs = _alloc_vacuum(m * cap)
            vac_count = np.zeros(m, dtype=np.int64)
            rows = self._core(
                run,
                control,
                geometry,
                (*self._geometry, cap, *bufs),
                materials,
                mott,
                state,
                segments,
                (seg_count, exit_code, vac_count),
                straggling,
                *physics_args,
            )
            needed = int(vac_count.max()) if m else 0
            if needed <= cap:
                break
            self._cap = _capacity_for(needed, self._config)
            pos[sl], dirs[sl], E_keV[sl], clock[sl] = snap
        keep = (np.arange(cap)[None, :] < vac_count[:, None]).ravel()
        # A segment-capacity replay of the same batch start overwrites this.
        self._batches[e] = tuple(buf[keep] for buf in bufs)
        return rows  # the core's dense segment-row count, for the batch driver

    def vacuum(self):
        """Joined vacuum legs of every accepted batch, in electron order."""
        if not self._batches:
            return _EMPTY_VACUUM
        parts = [self._batches[e] for e in sorted(self._batches)]
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(len(_EMPTY_VACUUM)))


class CudaGroovedVacuumCore:
    """Vacuum scratch and canonical host output for either CUDA schedule.

    Each re-entry has exactly one associated material fragment, so the
    material row capacity also bounds the vacuum rows. Full-history replay
    rejects both buffers together. Continuation compacts both before reusing
    the lane and carries only the per-history surface counters across rounds.

    Validation: gpu-transport-core, blazed-groove-geometry
    """

    scratch_row_bytes = _VACUUM_SCRATCH_ROW_BYTES

    def __init__(self, core, geometry, xp, histories):
        self._core = core
        self._geometry = geometry
        self._xp = xp
        self._state = None
        self._scratch = xp.empty((0, 8), dtype=xp.float64)
        self._totals = np.zeros(histories, dtype=np.int64)
        self._runs = []
        self._retained = []

    def reserve(self, rows):
        if self._scratch.shape[0] < rows:
            self._scratch = self._xp.empty((rows, 8), dtype=self._xp.float64)

    def __call__(self, run, *args, continuation=None):
        xp = self._xp
        _, lanes, cap, _ = run
        self.reserve(lanes * cap)
        if continuation is not None and self._state is None:
            self._state = xp.zeros((self._totals.size, 2), dtype=xp.int32)
        self._count = xp.empty(lanes, dtype=xp.int32)
        state = self._state if continuation is not None else self._count.reshape(-1, 1)
        self._cap = cap
        self._core(
            run,
            *args,
            continuation=continuation,
            groove_args=(self._geometry, self._scratch, self._count, state),
        )

    def retain(self, histories, codes):
        from ._jit_device import I8_GROOVE_EVENT_LIMIT, I8_GROOVE_ZERO_LENGTH

        codes = self._xp.asnumpy(codes)
        if np.any(codes == I8_GROOVE_EVENT_LIMIT):
            raise RuntimeError("grooved surface event limit exhausted")
        if np.any(codes == I8_GROOVE_ZERO_LENGTH):
            raise RuntimeError("repeated zero-length grooved surface events")
        counts = self._xp.asnumpy(self._count).astype(np.int64)
        self._totals[histories] += counts
        if counts.any():
            index = _gather_index(self._xp, self._count, self._cap)
            self._runs.append((histories.copy(), counts))
            self._retained.append((self._xp.asnumpy(self._scratch[index]),))

    @property
    def scratch_bytes(self):
        return self._scratch.nbytes + self._count.nbytes

    def vacuum(self):
        """Return host vacuum rows in electron and traversal order."""
        n = int(self._totals.sum())
        if not n:
            return _EMPTY_VACUUM
        rows = np.empty((n, 8), dtype=np.float64)
        _scatter_host(self._runs, self._totals, self._retained, (rows,), n)
        ids = np.repeat(np.arange(self._totals.size, dtype=np.int64), self._totals)
        fields = rows[:, :3], rows[:, 3:6], rows[:, 6], rows[:, 7]
        return (*map(np.ascontiguousarray, fields), ids)
