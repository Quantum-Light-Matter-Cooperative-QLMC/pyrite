"""Open the opt-in absorption-pruning scope around final continuum scoring (#1568).

Only the live, streamed and repair continuum calls enter this scope. Adaptive
monitors, reflection selection, grid certification, roulette screens, lines,
characteristic, Kossel and diffracted-brem scoring stay outside and unpruned.

Validation: absorption-pruning-escape-bound
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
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


def pruning_output(case: Mapping[str, Any], sink: dict[str, Any]) -> dict[str, Any]:
    """``{RECORD_KEY: record}`` for an opted-in case, else nothing."""
    record = case.get(RECORD_KEY)
    if record is None:
        return {}
    return {RECORD_KEY: {"policy": dict(record), **sink}}
