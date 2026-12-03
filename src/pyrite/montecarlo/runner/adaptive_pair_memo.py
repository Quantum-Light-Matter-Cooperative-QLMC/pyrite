"""Realized-pair memo for streamed adaptive policy-grid cases (#1461).

A streamed adaptive case with a ``line_grid_policy`` grid stops at a realized
``(Ne, Ne_brem)``, and its policy grid is cached under that pair (the grid's
speed-cache key reads the realized counts and seed). The memo maps the
*requested* case, before any transport, to the pair its last run realized, so a
rerun can find its cached grid up front and score in the monitored pass
(:mod:`.streamed_adaptive`, ``predicted`` scoring).

The memo is a speed hint, like the line-grid cache it sits beside: it never
enters case identity, grid records or cache keys. The run checks every
prediction at the stop. On a mismatch the run scores the realized case
again, so a stale, colliding or edited entry costs time, never output.
"""

import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from typing import Any

#: Bump to orphan every stored entry (an incompatible key or record layout).
MEMO_REVISION = 1


def memo_key(case: Mapping[str, Any], transport_core: str) -> str:
    """Content address of the requested ``case`` on ``transport_core``.

    Reads the whole requested case (:func:`..trajectories.case_digest`,
    adaptive precision and seed included), the requested transport core, and
    the backend and its real dtype.
    """
    import numpy as np

    from ..._backend import BACKEND, REAL
    from ..trajectories import case_digest

    inputs = {
        "revision": MEMO_REVISION,
        "case": case_digest(case),
        "transport_core": str(transport_core),
        "backend": BACKEND.name,
        "backend_dtype": np.dtype(REAL).name,
    }
    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.blake2b(encoded, digest_size=16).hexdigest()


def _path(key: str):
    from ...paths import cache_dir

    return cache_dir() / "adaptive-pairs" / key[:2] / f"{key}.json"


def _record(case: Mapping[str, Any], transport_core: str) -> dict[str, Any]:
    """The stored entry of the requested ``case``; empty if absent or unreadable."""
    try:
        with _path(memo_key(case, transport_core)).open("rb") as stream:
            record = json.load(stream)
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict) or record.get("revision") != MEMO_REVISION:
        return {}
    return record


def axis_refused(case: Mapping[str, Any], transport_core: str) -> bool:
    """Whether the truncation audit refused the ``case``'s predicted axis before."""
    return _record(case, transport_core).get("refused") is True


def predicted_pair(case: Mapping[str, Any], transport_core: str) -> tuple[int, int] | None:
    """The ``(Ne, Ne_brem)`` the requested ``case`` last realized, or ``None``."""
    record = _record(case, transport_core)
    try:
        pair = (int(record["Ne"]), int(record["Ne_brem"]))
    except (ValueError, TypeError, KeyError):
        return None
    return pair if min(pair) >= 1 else None


def record_pair(
    case: Mapping[str, Any], transport_core: str, Ne: int, Ne_brem: int, *, refused: bool = False
) -> None:
    """Store the pair the requested ``case`` realized; failures are not fatal.

    ``refused`` marks a case whose predicted axis the truncation audit refuses,
    so that reruns do not score on it again.
    """
    path = _path(memo_key(case, transport_core))
    record = {"revision": MEMO_REVISION, "Ne": int(Ne), "Ne_brem": int(Ne_brem)}
    if refused:
        record["refused"] = True
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(record, stream, sort_keys=True)
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(temporary)
            raise
    except OSError:
        return
