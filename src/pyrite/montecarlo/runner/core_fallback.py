"""Automatic CPU transport-core choice beyond lockstep's fixed row buffers.

``transport_core="auto"`` resolves to lockstep on a CPU backend. Lockstep
reserves ``Ne * max_steps`` rows per column up front, so electron blocks
cannot use it and a large population can be refused at reservation. In both
cases the unpinned ``"auto"`` request falls back to the per-electron CPU core,
which grows rows as they are emitted. Runs lockstep can reserve are unchanged;
explicit, environment, and realization pins are never reinterpreted.
"""

from ..transport.host_memory import LOCKSTEP_RESERVATION_PHASE, HostMemoryResourceError

#: The CPU core that replaces an automatic lockstep choice.
FALLBACK_CORE = "per-electron"


def automatic_cpu_core(case, requested: str, resolved: str, channeling: bool, blocks) -> tuple:
    """``(automatic, core)``: whether ``resolved`` lockstep is an unpinned ``"auto"`` choice.

    Electron blocks need counter-addressed streams, so an automatic lockstep
    choice with ``blocks`` (an electron count or shard join) runs per-electron.
    """
    automatic = _automatic_lockstep(case, requested, resolved, channeling)
    return automatic, FALLBACK_CORE if automatic and blocks is not None else resolved


def _automatic_lockstep(case, requested: str, resolved: str, channeling: bool) -> bool:
    from ..realization import case_realization, effective_core_pin, required_core

    return (
        not channeling
        and requested == "auto"
        and resolved == "lockstep"
        and effective_core_pin() in ("", "auto")
        and required_core(requested) is None
        and case_realization(case) is None
    )


def run_with_core_fallback(attempt, core: str, automatic: bool):
    """``attempt(core)``; rerun ``attempt(FALLBACK_CORE)`` if lockstep's rows are refused.

    ``attempt`` returns ``(segments, recovery)``; the rerun records a recovery
    event. Only an automatic lockstep choice falls back; other errors propagate.
    """
    try:
        return attempt(core)
    except HostMemoryResourceError as error:
        refused = error.phase == LOCKSTEP_RESERVATION_PHASE
        if not (automatic and core == "lockstep" and refused):
            raise
    # Outside the handler, so the refused attempt's frames are released.
    segments, recovery = attempt(FALLBACK_CORE)
    recovery.setdefault("_recovery_events", []).append(
        {
            "phase": "transport",
            "mitigation": f"{FALLBACK_CORE} core",
            "reason": "lockstep fixed row buffers could not be reserved",
        }
    )
    return segments, recovery
