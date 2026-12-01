"""Open the opt-in absorption-pruning scope around final continuum scoring (#1568).

Only the live, streamed and repair continuum calls enter this scope. Adaptive
monitors, reflection selection, grid certification, roulette screens,
characteristic, Kossel and diffracted-brem scoring stay outside and unpruned.

A record with ``lines`` (#1600) also prunes final incoherent CXR line scoring.
The spectrum phase opens a :func:`line_pruning_session`; only the final line
evaluations (the plain line score, the separate rescoring of a selected set,
a streamed block's lines) open :func:`final_lines` inside it. Selection
metrics score inside the session but outside ``final_lines``, so they stay
analog. A selection that scores the production axis in one pass keeps that
analog spectrum and records ``cxr:single_pass_selection``.

Validation: absorption-pruning-escape-bound
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

#: Output and checkpoint key of the per-case pruning record.
RECORD_KEY = "absorption_pruning"


def new_sink() -> dict[str, Any]:
    return {"admissions": {}, "bypasses": {}, "counts": {}, "dielectric_brem_calls": 0}


def _merge_counts(into: dict[str, dict[str, int]], rows: Mapping[str, Mapping[str, int]]) -> None:
    for family, row in rows.items():
        target = into.setdefault(family, {})
        for key, value in row.items():
            target[key] = target.get(key, 0) + int(value)


def case_sink(phase_cache: dict[str, Any] | None) -> dict[str, Any]:
    """This case's sink; a retry that reuses cached phases keeps their diagnostics."""
    return new_sink() if phase_cache is None else phase_cache.setdefault("pruning", new_sink())


def merge_sinks(sink: dict[str, Any], other: Mapping[str, Any]) -> None:
    """Add ``other`` (a sink, e.g. a history shard's) into ``sink``."""
    _merge_counts(sink["admissions"], other["admissions"])
    _merge_counts(sink["counts"], other["counts"])
    for reason, count in other["bypasses"].items():
        sink["bypasses"][reason] = sink["bypasses"].get(reason, 0) + int(count)
    sink["dielectric_brem_calls"] += int(other["dielectric_brem_calls"])


def copy_sink(sink: Mapping[str, Any]) -> dict[str, Any]:
    out = new_sink()
    merge_sinks(out, sink)
    return out


def _merge(sink: dict[str, Any], state) -> None:
    merge_sinks(
        sink,
        {
            "admissions": state.admissions,
            "counts": state.counts,
            "bypasses": state.bypasses,
            "dielectric_brem_calls": state.dielectric_brem_calls,
        },
    )


@contextmanager
def final_continuum_pruning(case: Mapping[str, Any], sink: dict[str, Any] | None):
    """Prune this final continuum call when ``case`` opts in; merge diagnostics.

    ``sink`` accumulates admissions, bypass reasons and retained work across
    calls (streamed blocks, retries). A failed call merges nothing.

    Validation: absorption-pruning-escape-bound
    """
    record = case.get(RECORD_KEY)
    if record is None:
        yield
        return
    from ..._absorption_pruning import PHOTON_BLOCK, AbsorptionPruning
    from ..spectrum._escape_pruning_policy import EscapePruningPolicy

    policy = AbsorptionPruning.from_dict(record)
    scope = EscapePruningPolicy(
        policy.threshold, photon_block=PHOTON_BLOCK, admission=True
    ).final_scope(route="bremslib", purpose="final-spectrum", affine_escape=True)
    with scope as state:
        yield
    if sink is not None:
        _merge(sink, state)


_LINE_SESSION: ContextVar[tuple[Mapping[str, Any], dict[str, Any] | None] | None] = ContextVar(
    "absorption_line_pruning", default=None
)


@contextmanager
def line_pruning_session(case: Mapping[str, Any], sink: dict[str, Any] | None):
    """Arm :func:`final_lines` for ``case`` when its record opts into line pruning.

    Validation: absorption-pruning-escape-bound
    """
    record = case.get(RECORD_KEY)
    if record is None or not record.get("lines"):
        yield
        return
    token = _LINE_SESSION.set((record, sink))
    try:
        yield
    finally:
        _LINE_SESSION.reset(token)


def record_line_bypass(reason: str) -> None:
    """Record why an armed session scored its final lines analog."""
    session = _LINE_SESSION.get()
    if session is not None and session[1] is not None:
        bypasses = session[1]["bypasses"]
        bypasses[reason] = bypasses.get(reason, 0) + 1


def line_admission_refusal() -> str | None:
    """Why final lines score analog on this backend, or ``None`` when admitted."""
    from ..._backend import xp

    return None if xp.__name__ == "cupy" else "cxr:unadmitted_backend"


@contextmanager
def final_lines():
    """Prune this final incoherent line evaluation if the session admits it.

    Admission: the CuPy backend only, where #1569 measured the gain (line
    reduction dominates). Other backends score analog and record why.

    Validation: absorption-pruning-escape-bound
    """
    session = _LINE_SESSION.get()
    if session is None:
        yield
        return
    record, sink = session
    refusal = line_admission_refusal()
    if refusal is not None:
        record_line_bypass(refusal)
        yield
        return
    from ..spectrum._escape_pruning_policy import EscapePruningPolicy

    scope = EscapePruningPolicy(float(record["threshold"])).final_scope(
        route="cxr-incoherent", purpose="final-spectrum", affine_escape=True
    )
    # Suspend the session inside: a nested evaluation cannot reopen the scope.
    token = _LINE_SESSION.set(None)
    try:
        with scope as state:
            yield
    finally:
        _LINE_SESSION.reset(token)
    if sink is not None:
        _merge(sink, state)


def pruning_output(case: Mapping[str, Any], sink: dict[str, Any]) -> dict[str, Any]:
    """``{RECORD_KEY: record}`` for an opted-in case, else nothing."""
    record = case.get(RECORD_KEY)
    if record is None:
        return {}
    return {RECORD_KEY: {"policy": dict(record), **sink}}
