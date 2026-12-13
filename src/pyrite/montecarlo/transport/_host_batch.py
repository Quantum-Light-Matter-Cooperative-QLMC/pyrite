"""Lifetime accounting and guarded sizing for per-electron host batches."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..._device_access import cpu_transport_worker_active
from ._host_array_claims import (
    active_transport_reservation,
    host_array_claims,
    transport_reservation_active,
)
from ._host_reservations import HostReservation, ReservationInvariantError, _clear_error_frames
from .core_specializations import exact_ungrooved_core
from .cores import (
    EXIT_BACKSCATTERED,
    EXIT_CUTOFF_STOPPED,
    EXIT_SIDE,
    EXIT_STEP_LIMITED,
    EXIT_TRANSMITTED,
)
from .host_memory import HostMemoryResourceError, _GrowingColumn

# Per-electron int64 segment count and int8 exit code.
_ELECTRON_STATUS_BYTES = 8 + 1
_GUARDED_POST_PROBE = ContextVar("guarded_feeder_post_probe", default=False)


@contextmanager
def _guarded_post_probe_sizing():
    """Enable post-probe sizing in the private feeder's producer context."""
    token = _GUARDED_POST_PROBE.set(True)
    try:
        yield
    finally:
        _GUARDED_POST_PROBE.reset(token)


def _post_probe_capacity(
    core, owner, run, seen_max, nseg, scratch_budget, row_bytes, max_segments, batch_width
):
    """Sample claim room for a larger cap on exactly the stock history range."""
    _, m, cap, _ = run
    expanded = int(np.ceil(seen_max * 1.60))
    if expanded <= cap or batch_width(expanded) != m:
        return cap
    # Scratch and the two status vectors overlap both native execution and the
    # later retained grow. Allow for the exit reduction's m-byte mask as well.
    size = m * (expanded * row_bytes + _ELECTRON_STATUS_BYTES)
    if size > scratch_budget:
        return cap  # The stock minimum-width rule can exceed the scratch budget.
    _, growth = owner.growth_size(min(max_segments, nseg + m * expanded))
    size += max(core.native_bytes(m), growth, m)
    return expanded if core.reservation.can_claim(size) else cap


def _try_guarded_batch(core, owner, run, allocate, launch, retire_previous, nseg, max_segments):
    """Run one larger launch; return None after a recoverable memory refusal."""
    _, m, cap, _ = run
    try:
        scratch, status = allocate(m, cap)
        retire_previous()
        size = core.native_bytes(m)
        claim = core.reservation.claim(size, "native transport launch")
    except HostMemoryResourceError as error:
        if error.phase not in (
            "per-electron host batch scratch",
            "transport batch status",
            "native transport launch",
        ):
            raise
        _clear_error_frames(error)
        return None

    # Native failures use the stock error contract and never trigger a replay.
    try:
        launched, needed = launch(core.kernel, run, scratch, status)
    except MemoryError as error:
        raise HostMemoryResourceError("native transport launch", size, 0) from error
    finally:
        claim.release()
    if needed <= cap:
        required = nseg + int(status[0].sum())
        if required > max_segments:
            raise RuntimeError("segment buffer exhausted")
        try:
            owner.reserve(required)
        except HostMemoryResourceError as error:
            if error.phase not in (
                "retained transport output grow/assembly",
                "retained transport output allocation",
            ):
                raise
            _clear_error_frames(error)
            return None
    return scratch, status, launched, needed


def _guarded_output_owner(core, out_bufs, config, energy_model, keep_on_device, inelastic, vacuum):
    """Only the measured dense midpoint Numba path may grow the post-probe cap."""
    if (
        _GUARDED_POST_PROBE.get()
        and isinstance(core, _AccountedThreadCore)
        and core.kernel is exact_ungrooved_core(per_electron=True, inelastic=True, radiative=True)
        and energy_model == 1
        and not keep_on_device
        and not inelastic[4]
        and vacuum is None
        and config.capacity_headroom == 1.25
        and isinstance(out_bufs[0], _GrowingColumn)
    ):
        return out_bufs[0].owner
    return None


@dataclass(frozen=True)
class _AccountedThreadCore:
    kernel: Any
    reservation: HostReservation
    fixed_bytes: int

    def native_bytes(self, histories):
        return 76 * histories + self.fixed_bytes

    def __call__(self, run, *args):
        # Charge the launch-sized per-electron vectors and fixed table scratch
        # on every stock launch, including each capacity retry.
        with self.reservation.temporary(self.native_bytes(run[1]), "native transport launch"):
            return self.kernel(run, *args)


def _accounted_thread_core(
    core, core_args, inelastic_args, radiative_args, split_args, on_device, continuation
):
    if not cpu_transport_worker_active():
        return core
    reservation = active_transport_reservation()
    if reservation is None:
        raise ReservationInvariantError("native transport launch needs a task reservation")
    if (
        on_device
        or split_args is not None
        or continuation is not None
        or not inelastic_args
        or not radiative_args
    ):
        raise ReservationInvariantError("thread transport requires the accounted native core")
    if getattr(core, "_ferrite_owned_columns", False) is True:
        # The owned binding charges its native scratch and its retained columns.
        return core
    _, geometry, _, mott, _ = core_args
    mott_has_table, rad_Z = mott[0], radiative_args[4]
    fixed = 8 * (geometry[0] + mott_has_table.shape[1] + 2 * rad_Z.shape[1])
    return _AccountedThreadCore(core, reservation, fixed)


def _batch_replay_snapshot(xp, *arrays):
    """Preclaim the complete replay state; sliced snapshots retain their bases."""
    if xp is not np or not transport_reservation_active():
        return tuple(a.copy() for a in arrays)
    size = sum(int(a.nbytes) for a in arrays)
    with host_array_claims(size, "transport batch replay snapshot") as track:
        return tuple(track(a.copy()) for a in arrays)


def _batch_status_vectors(xp, m):
    """Charge the count and exit vectors, including overlapping capacity retries."""
    if xp is not np or not transport_reservation_active():
        return xp.zeros(m, dtype=xp.int64), xp.zeros(m, dtype=xp.int8)
    with host_array_claims(_ELECTRON_STATUS_BYTES * m, "transport batch status") as track:
        return track(np.zeros(m, dtype=np.int64)), track(np.zeros(m, dtype=np.int8))


def _batch_compaction_mask(xp, cap, seg_count):
    """Account for the broadcast axis and the owning boolean mask separately."""
    if xp is not np or not transport_reservation_active():
        return xp.arange(cap)[None, :] < seg_count[:, None]
    with host_array_claims(cap * np.dtype(np.intp).itemsize, "transport compaction axis") as track:
        axis = track(np.arange(cap, dtype=np.intp))
    with host_array_claims(cap * int(seg_count.size), "transport compaction mask") as track:
        return track(axis[None, :] < seg_count[:, None])


def _batch_exit_counts(xp, exit_code):
    """Reuse one admitted host comparison mask for the batch's exit classes."""
    codes = (
        EXIT_BACKSCATTERED,
        EXIT_TRANSMITTED,
        EXIT_SIDE,
        EXIT_CUTOFF_STOPPED,
        EXIT_STEP_LIMITED,
    )
    if xp is not np or not transport_reservation_active():
        return tuple(int((exit_code == code).sum()) for code in codes)

    with host_array_claims(int(exit_code.size), "transport exit count mask") as track:
        mask = track(np.empty(exit_code.shape, dtype=bool))
        counts = []
        for code in codes:
            np.equal(exit_code, code, out=mask)
            counts.append(int(mask.sum()))
        return tuple(counts)
