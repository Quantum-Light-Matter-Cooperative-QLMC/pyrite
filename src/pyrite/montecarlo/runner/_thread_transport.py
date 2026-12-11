"""Experimental worker boundary for the proposed thread-fed GPU pipeline.

No scheduler calls this module yet. The checks here protect the worker phase;
full case capability, exclusive run lease, frozen environment, admission,
start gate and synchronized scorer cleanup remain scheduler responsibilities.
"""

from collections.abc import Callable, Mapping
from contextvars import copy_context
from threading import get_ident
from typing import Any

import numpy as np

from ..._device_access import (
    DeviceOwnershipError,
    cpu_transport_worker_scope,
    require_device_access,
)
from ..._math_mode import case_math_mode, math_mode_scope
from ..._physics_fallback import _AUDIT, FallbackAudit
from ..._util.env import env_value
from ..realization import core_pin_override, effective_core_pin
from ..transport import beam_prefetch
from ..transport._host_array_claims import (
    active_transport_reservation,
    transport_reservation_scope,
)
from ..transport._host_reservations import HostReservation, ReservationInvariantError
from .recovery import recovery_engine
from .timing import _TimingMode
from .transport_options import tuned_transport_kwargs

# These routes can score or mutate shared state before returning from transport.
# This is a worker-boundary check, NOT the eventual positive capability predicate.
_UNSUPPORTED = (
    "adaptive_precision",
    "line_grid_policy",
    "_diagnostic_line_grid",
    "channeling",
    "cone_split",
    "photon_transport",
    "transition_radiation",
    "groove_spacing_ang",
    "abs_layers",
    "gdf_source",
    "secondary_threshold_eV",
    "pair_production_model",
    "positron_transport",
    "allow_physics_fallback",
    "transverse_distribution",
    "longitudinal_distribution",
    "beam_fwhm_mm",
    "beam_fwhm_y_mm",
    "bunch_length_fs",
    "long_offsets_fs",
    "bunch_front_tilt",
    "energy_spread_frac",
)


def validate_worker_case(case: Mapping[str, Any]) -> None:
    """Refuse unsafe phase routes before entering the worker context."""
    if "transport_realization" in case:
        raise ValueError("thread transport does not accept transport_realization")
    if case_math_mode(case) != "reproducible":
        raise ValueError("thread transport requires reproducible math")
    inherited = env_value("PYRITE_MC_TRANSPORT_CORE", "").strip().lower()
    if inherited != "per-electron" or effective_core_pin() != inherited:
        raise ValueError("thread transport requires an explicit per-electron core pin")
    refuse_unsupported_routes(case)


def refuse_unsupported_routes(case: Mapping[str, Any]) -> None:
    """Refuse fields whose transport the worker phase (and its table pins) cannot run."""
    for key in _UNSUPPORTED:
        value = case.get(key)
        if value is not None and value is not False:
            # Zero scalar widths are point beams; array-like values never need
            # a truth test (which can itself raise for NumPy arrays).
            if isinstance(value, (int, float)) and value == 0:
                continue
            raise ValueError(f"thread transport does not support {key}")
    if case.get("radiative_model") not in (None, "bremslib-soft-hard"):
        raise ValueError("thread transport does not support this radiative model")
    if case.get("transport_mode") == "mixed":
        raise ValueError("thread transport does not support mixed elastic transport")


def _validate_submission_context() -> None:
    """Do not share mutable collectors or tuning absent in the process baseline."""
    if active_transport_reservation() is not None:
        raise ReservationInvariantError("cannot submit from a transport reservation scope")
    if _AUDIT.get() is not None or beam_prefetch._ACTIVE.get() is not None:
        raise ValueError("thread transport refuses active fallback or beam-prefetch scopes")
    if tuned_transport_kwargs():
        raise ValueError("thread transport refuses invocation-local transport tuning")


def _assert_host_payload(value: Any) -> None:
    """Check ordinary nested transport records without materializing device arrays."""
    if isinstance(value, Mapping):
        for item in value.values():
            _assert_host_payload(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _assert_host_payload(item)
    elif not isinstance(value, np.ndarray) and (
        hasattr(type(value), "__cuda_array_interface__")
        or hasattr(type(value), "__sycl_usm_array_interface__")
        or hasattr(value, "__cuda_array_interface__")
        or hasattr(value, "__sycl_usm_array_interface__")
    ):
        raise DeviceOwnershipError("thread transport returned a device array")


def thread_payload_bytes(payload: Mapping[str, Any]) -> int:
    """Logical bytes of the transport row columns before photon completion."""
    return sum(
        column.nbytes
        for field, column in payload["segs"].items()
        if isinstance(column, np.ndarray)
        and field not in ("hard_radiative_direction", "hard_radiative_target_momentum_eV_c")
    )


class PendingThreadTransport:
    """A single-use handoff, deliberately not a spectrum-ready mapping.

    Completion may use the accelerator and can allocate additional host
    memory. The future scheduler must admit this on the scorer allowance and
    synchronize on failure. A failed completion consumes the handoff; do not
    retry a partially mutated record.
    """

    def __init__(self, case, payload, owner: int) -> None:
        self._case = case
        self._payload = payload
        self._owner = owner

    def check_payload_bytes(self, bounds: tuple[int, int]) -> None:
        if self._payload is None:
            raise ReservationInvariantError("thread transport handoff already consumed")
        low, high = bounds
        size = thread_payload_bytes(self._payload)
        if not low <= size <= high:
            raise ValueError(f"thread transport payload {size} bytes is outside [{low}, {high}]")

    def finish(self):
        """Complete deferred hard photons on the original scoring owner."""
        require_device_access("complete a thread transport payload")
        if get_ident() != self._owner:
            raise DeviceOwnershipError("thread transport handoff belongs to its coordinator")
        if self._payload is None:
            raise ReservationInvariantError("thread transport handoff already consumed")
        payload, self._payload = self._payload, None
        if self._case.get("radiative_model") == "bremslib-soft-hard":
            _complete_photons(self._case, payload["segs"])
        return payload


def _complete_photons(case, segments) -> None:
    from ..transport.hard_radiative import complete_hard_radiative_events
    from .case_tables import _case_bremslib_tables

    if "hard_radiative_direction" in segments or "hard_radiative_target_momentum_eV_c" in segments:
        raise ReservationInvariantError("thread transport photons were already completed")
    with math_mode_scope(case_math_mode(case)):
        tables = _case_bremslib_tables(case)
        if tables is None:
            raise ReservationInvariantError("thread transport lost its BremsLib tables")
        identity = tuple(
            sorted(
                (name, table.atomic_number, table.key, table.digest)
                for name, table in tables.items()
            )
        )
        if identity != segments["radiative"]["bremslib_tables"]:
            raise ReservationInvariantError("thread transport BremsLib table identity changed")
        complete_hard_radiative_events(segments, tables, case["seed"])


def _run_transport_task(case, reservation, owner, record_timing):
    import numba

    from .. import runner

    if get_ident() == owner:
        raise DeviceOwnershipError("thread transport must run off its coordinator")
    previous_threads = numba.get_num_threads()
    progress = runner._TRANSPORT_PROGRESS.set(None)
    spectrum_progress = runner._SPECTRUM_PROGRESS.set(None)
    # Do not enter collect_physics_fallbacks here: its warnings filter can be
    # process-global. The audit itself is task-local and strict.
    audit = _AUDIT.set(FallbackAudit(False))
    try:
        numba.set_num_threads(1)
        with (
            cpu_transport_worker_scope(),
            core_pin_override("per-electron"),
            recovery_engine("gpu"),
            transport_reservation_scope(reservation),
        ):
            payload = runner._transport_case(
                case,
                record_timing,
                transport_core="per-electron",
                engine_options={"_complete_hard_photons": False},
            )
            _assert_host_payload(payload)
        return PendingThreadTransport(case, payload, owner)
    finally:
        _AUDIT.reset(audit)
        runner._SPECTRUM_PROGRESS.reset(spectrum_progress)
        runner._TRANSPORT_PROGRESS.reset(progress)
        numba.set_num_threads(previous_threads)


def prepare_thread_transport(
    case: Mapping[str, Any],
    reservation: HostReservation,
    *,
    record_timing: bool | _TimingMode = False,
) -> Callable[[], PendingThreadTransport]:
    """Capture a fresh context per submission; the caller owns immutable inputs.

    The future scheduler must validate runtime and run admission separately.
    """
    require_device_access("submit a thread transport task")
    validate_worker_case(case)
    _validate_submission_context()
    if reservation.id == 0:
        raise ReservationInvariantError("thread transport needs a task reservation")
    context = copy_context()
    owner = get_ident()

    def run() -> PendingThreadTransport:
        return context.run(_run_transport_task, case, reservation, owner, record_timing)

    return run
