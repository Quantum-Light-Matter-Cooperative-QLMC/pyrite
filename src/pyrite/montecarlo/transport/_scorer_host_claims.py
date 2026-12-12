"""Coordinator-owned host upload commitments for the future GPU pipeline.

An upload is not complete when its Python call returns. Keep the logical
commitments through the scoring phase, including asynchronous copies and error
tracebacks. This is deliberately conservative: repeated staging charges add
up until the coordinator explicitly finishes. It is not a complete inventory
of the native allocator, pinned-memory pool, or spectrum result storage.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident

import numpy as np

from ._host_reservations import HostAllocationClaim, HostReservation, ReservationInvariantError

_ACTIVE: ContextVar[ScorerHostClaims | None] = ContextVar("scorer_host_claims", default=None)


class ScorerHostClaims:
    """One scoring phase's explicit upload commitments, owned by its scoring thread.

    That is the coordinator, or a scoring lane holding its own scorer token.
    """

    def __init__(self, reservation: HostReservation) -> None:
        if not reservation.is_scorer:
            raise ReservationInvariantError("scorer staging requires the scorer reservation")
        self._token = reservation
        self._owner = get_ident()
        self._claims: list[HostAllocationClaim] = []
        self._uploads: list[object] = []
        self._finished = False

    def _check_owner(self) -> None:
        if get_ident() != self._owner:
            raise ReservationInvariantError(
                "scorer staging belongs to its coordinator or lane thread"
            )

    def charge(self, size: int, phase: str) -> None:
        self._check_owner()
        if self._finished or _ACTIVE.get() is not self:
            raise ReservationInvariantError("scorer staging is outside its active scope")
        self._claims.append(self._token.claim(size, phase))

    @contextmanager
    def activate(self) -> Generator[None]:
        """Bind the scorer context without releasing claims on scope exit."""
        self._check_owner()
        if self._finished or _ACTIVE.get() is not None:
            raise ReservationInvariantError(
                "scorer staging scopes cannot nest or reopen after finish"
            )
        reset = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(reset)

    def finish(self, synchronize_and_drop: Callable[[], None]) -> None:
        """Drain GPU work and drop upload references before releasing credit.

        The supplied coordinator cleanup must synchronize all streams and drop
        staging and completion-output references, including those held by
        tracebacks and by the transport payload. If cleanup
        fails, retain every claim, allowing explicit retry after cleanup.
        Never use this as a generic allocation scope or release on a failed
        device synchronization. Outputs retained beyond this scoring phase
        need independent accounting.
        """
        self._check_owner()
        if _ACTIVE.get() is self:
            raise ReservationInvariantError("leave the scorer scope before finishing")
        if self._finished:
            return
        synchronize_and_drop()
        self._uploads.clear()
        for claim in self._claims:
            claim.release()
        self._claims.clear()
        self._finished = True


def scorer_host_claims_active() -> bool:
    """Whether the coordinator is accounting for this scoring phase."""
    return _ACTIVE.get() is not None


def charge_scorer_host_staging(size: int, phase: str) -> None:
    """Pre-admit a known host upload commitment, or no-op on legacy paths."""
    active = _ACTIVE.get()
    if active is not None:
        active.charge(size, phase)


def allocate_scorer_upload[T](size: int, allocate: Callable[[int], T]) -> T:
    """Reserve and retain a DMA source through the existing scoring fence.

    Attach before submitting any asynchronous copy. On a failed fence the
    scorer (including these references) stays live until drain or quarantine.
    """
    active = _ACTIVE.get()
    if active is None:
        raise ReservationInvariantError("asynchronous upload requires active scorer claims")
    active.charge(size, "packed segment row staging")
    buffer = allocate(size)
    active._uploads.append(buffer)
    return buffer


def admit_hard_photon_host_rows(energies, track_keys) -> None:
    """Charge known full-row completion storage before mask or mmap allocation.

    Both sparse output vectors count at full logical size; the mask and row
    index bound includes the all-positive case. Per-photon evaluator scratch,
    implicit backend allocations and result retention need separate admission.
    Legacy completion is unchanged, including device and lineage inputs.
    """
    active = _ACTIVE.get()
    if active is None:
        return
    if not isinstance(energies, np.ndarray) or energies.ndim != 1 or track_keys is not None:
        raise ReservationInvariantError("scorer completion requires host rows without lineage")
    row_bytes = 2 * 3 * np.dtype(float).itemsize + 1 + np.dtype(np.intp).itemsize
    active.charge(int(energies.size) * row_bytes, "hard photon completion host rows")


def admit_hard_photon_population(photons: int) -> None:
    """Charge known photon-sized host gathers and grouping workspace.

    This is separate from the full-row sparse vectors/mask/index reservation.
    Covers the two uniforms, element IDs, energy gathers and conversions,
    incoming directions, selected indices and Python list reference slots.
    Native evaluator workspace and implicit transfer pools still require a
    qualified allowance; do not interpret this as a complete memory bound.
    """
    active = _ACTIVE.get()
    if active is None:
        return
    # Count full float64 widths even where the transport column is narrower.
    # 2 uniforms + element + 2 incident arrays + photon energy + 3 incoming
    # components + selected index + list slot, and one boolean selection.
    active.charge(int(photons) * (11 * 8 + 1), "hard photon population gathers")


def admit_hard_photon_chunk(photons: int, angles: int) -> None:
    """Conservative logical allowance for one completion chunk's host arrays.

    The dense photon/angle grid covers repeat/tile inputs, the DDCS download,
    cell integration and CDF arrays including overlapping NumPy expressions.
    Vector storage covers selected input/output rows, CDF indices, bisection
    scratch, directions and recoil arithmetic. Charge before the gathers.
    The phase retains all commitments, even across chunks and on errors.
    Native library/allocator workspace remains outside this logical model.
    So does DDCS evaluator scratch when it runs on NumPy (thread-fed
    completion): the 18-ratio row gathers and their temporaries are not
    charged, so claimed peaks understate host use there.
    """
    if _ACTIVE.get() is None:
        return
    photons, angles = int(photons), int(angles)
    if photons <= 0 or angles <= 1:
        raise ReservationInvariantError("invalid hard photon completion chunk dimensions")
    cells = photons * angles
    charge_scorer_host_staging(
        8 * (16 * cells + 96 * photons + 16 * angles), "hard photon chunk host workspace"
    )


def admit_hard_photon_table(table) -> None:
    """Allow two binary64 host copies of the explicit staging table fields."""
    if _ACTIVE.get() is None:
        return
    fields = (
        table.incident_energy_keV,
        table.nominal_reduced_energy,
        table.top_reduced_energy,
        table.scaled_sdcs_mb,
        table.theta_rad,
        table.scaled_ddcs_mb_sr,
    )
    # The log incident grid and interior reduced grid are additional views or
    # arrays; charge their full sizes, plus cast/contiguous staging copies.
    size = sum(int(array.size) for array in fields)
    size += int(table.incident_energy_keV.size + table.nominal_reduced_energy.size)
    charge_scorer_host_staging(2 * 8 * size, "hard photon table host staging")
