"""Opt-in approximations are local to one final spectrum evaluation.

A case's math mode is shared by the runner threads. The purpose of a call
is local: a monitor or a selector running concurrently must never inherit
a final score's permission to interpolate.
"""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

import numpy as np

from ..._backend import REAL, xp
from ..._math_mode import active_math_mode

type _Score = Literal["lines", "continuum"]
_ACTIVE: ContextVar[_Score | None] = ContextVar("fast_final_score", default=None)


@contextmanager
def final_score(kind: _Score) -> Generator[None]:
    """Permit fast scoring inside the runner's unpruned final calls only."""
    cpu = xp is np and REAL == np.float64
    device = getattr(xp, "__name__", "") == "cupy" and (kind == "lines" or REAL == np.float64)
    if not (cpu or device) or active_math_mode() != "fast":
        yield
        return
    token = _ACTIVE.set(kind)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def enabled(kind: _Score) -> bool:
    return _ACTIVE.get() == kind
