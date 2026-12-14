"""CPU lockstep/grooved replay and the shared host trajectory row schema."""

from dataclasses import replace
from math import prod
from threading import local

import numpy as np

from ._host_array_claims import active_transport_reservation, host_array_claims
from .events import TransportStepLimitError
from .host_memory import (
    LOCKSTEP_RESERVATION_PHASE,
    HostMemoryResourceError,
    admit_host_allocation,
    host_headroom_bytes,
    reserve_or_raise,
)

#: First fixed lockstep/grooved row budget per electron; used before any replay has succeeded.
FIXED_BUFFER_INITIAL_STEPS = 20_000
# Keep one successful replay hint per transport thread, without retaining case data.
_FIXED_BUFFER_HINT = local()


def _fixed_buffer_case(p, c):
    """Group workloads by stack, beam energy, geometry and transport models."""
    groove = p.groove
    return (
        tuple(
            (float(top), float(bot), tuple(tuple(row) for row in comp))
            for top, bot, comp in c.layers
        ),
        float(p.E0_keV),
        p.energy_spread_frac,
        c.width_ang,
        c.height_ang,
        c.footprint,
        p.tilt_polar_rad,
        p.tilt_azim_rad,
        None if groove is None else (groove.spacing_ang, groove.depth_ang, groove.tilt_polar_rad),
        p.elastic_model,
        p.atomic_electron_deflection,
        p.energy_model,
        c.shell_mode,
        p.inelastic_cutoff_eV,
        c.radiative_mode,
        c.radiative_cutoff_eV,
        p.straggling,
        c.max_dE_frac,
        p._secondary is not None,
    )


def _fixed_buffer_start(p, c, remembered):
    from ._lockstep_pool import check_lockstep_scratch

    start = min(remembered, p.max_steps)
    if start <= FIXED_BUFFER_INITIAL_STEPS or active_transport_reservation() is not None:
        return FIXED_BUFFER_INITIAL_STEPS
    required = fixed_bytes(p, c, int(p.Ne) * start)
    try:
        check_lockstep_scratch(required)
    except HostMemoryResourceError:
        return FIXED_BUFFER_INITIAL_STEPS
    # Speculate only when even the full reservation fits current host headroom.
    return start if required <= host_headroom_bytes() else FIXED_BUFFER_INITIAL_STEPS


def fixed_bytes(p, c, n_rows):
    """Fixed material rows and, for a groove, matching vacuum capacity."""
    schema = row_schema(p, c, c.shell_mode and p._secondary is not None, n_rows)
    return _schema_bytes(schema) + (72 * n_rows if p.groove is not None else 0)


def _schema_bytes(schema):
    return sum(n * prod(tail) * np.dtype(dtype).itemsize for n, tail, dtype in schema.values())


def admit_fixed_rows(schema, *, grooved):
    """Check the full launch (worker ceiling and host headroom); return its row bytes."""
    from ._lockstep_pool import check_lockstep_scratch

    size = _schema_bytes(schema)
    required = size + (72 * schema["seg_mid"][0] if grooved else 0)
    check_lockstep_scratch(required)
    admit_host_allocation(required, LOCKSTEP_RESERVATION_PHASE)
    return size


def allocate_fixed_rows(schema, *, grooved):
    """Check the full launch before reserving any of its fixed rows."""
    size = admit_fixed_rows(schema, grooved=grooved)
    with (
        reserve_or_raise(LOCKSTEP_RESERVATION_PHASE),
        host_array_claims(size, LOCKSTEP_RESERVATION_PHASE) as track,
    ):
        return {
            name: track(np.empty((n, *tail), dtype=dtype))
            for name, (n, tail, dtype) in schema.items()
        }


def allocate_vacuum_rows(count):
    """Two three-vectors, two scalars, and one int64 ID per vacuum row."""
    phase = "grooved vacuum trajectory output"
    with reserve_or_raise(phase), host_array_claims(72 * count, phase) as track:
        return (
            track(np.empty((count, 3), dtype=float)),
            track(np.empty((count, 3), dtype=float)),
            track(np.empty(count, dtype=float)),
            track(np.empty(count, dtype=float)),
            track(np.empty(count, dtype=np.int64)),
        )


def replay_fixed_buffers(p, launch, electron_start, c, run_pass):
    """Grow lockstep's fixed row buffers by replay up to ``p.max_steps``.

    Lockstep and grooved kernels need arrays of ``Ne * max_steps`` rows, so the
    limit must not be the first reservation. Trajectories depend on the seed
    alone, so a completed replay is exactly the run at the full limit.
    """
    if p.max_steps <= FIXED_BUFFER_INITIAL_STEPS:
        return run_pass(p, launch, electron_start, c)

    key = _fixed_buffer_case(p, c)
    last_key, remembered = getattr(_FIXED_BUFFER_HINT, "last", (None, 0))
    remembered = remembered if key == last_key else 0
    budget = _fixed_buffer_start(p, c, remembered)
    next_rung = FIXED_BUFFER_INITIAL_STEPS
    while True:
        try:
            attempt = p if budget == p.max_steps else replace(p, max_steps=budget)
            result = run_pass(attempt, launch, electron_start, c)
        except TransportStepLimitError:
            if budget == p.max_steps:
                raise
            # A learned budget may have been capped by an earlier caller.
            # Resume on the original doubling ladder after a failed hint.
            while next_rung <= budget:
                next_rung *= 2
            budget = min(next_rung, p.max_steps)
        else:
            if budget > max(FIXED_BUFFER_INITIAL_STEPS, remembered):
                _FIXED_BUFFER_HINT.last = key, budget
            return result


def row_schema(p, c, sec_on, n_rows):
    n_end_rows = n_rows if p.energy_model == "midpoint" else 0
    n_hard_rows = n_end_rows if c.shell_mode else 0
    n_rad_rows = n_end_rows if c.radiative_mode else 0
    return {
        "seg_mid": (n_rows, (3,), float),
        "seg_dir": (n_rows, (3,), float),
        "seg_len": (n_rows, (), float),
        "seg_E": (n_rows, (), float),
        "seg_t0": (n_rows, (), float),
        "seg_id": (n_rows, (), np.int64),
        "seg_lay": (n_rows, (), np.int16),
        "seg_E_end": (n_end_rows, (), float),
        "seg_t_end": (n_end_rows, (), float),
        "seg_flight": (n_end_rows, (), np.int64),
        "seg_substep": (n_end_rows, (), np.int64),
        "seg_event": (n_end_rows, (), np.int8),
        "seg_hard_W": (n_hard_rows, (), float),
        "seg_hard_ch": (n_hard_rows, (), np.int16),
        "seg_hard_dir": (n_hard_rows if sec_on else 0, (3,), float),
        "seg_rad_k": (n_rad_rows, (), float),
        "seg_rad_Z": (n_rad_rows, (), np.int16),
    }
