"""Submitter continuum-scoring policy carried to staged workers (#1578).

``PYRITE_BREM_FP64_FUSED`` and ``PYRITE_BREM_ZERO_SHARE`` are read per call
from the scoring process's environment. A Dask worker or SLURM array task
scores in its own environment, which need not be the submitter's: an existing
scheduler, a site that submits with ``--export=NONE``, or a worker prologue that
sets either control. Each staged plan records the submitter's requested policy
and every worker task refuses to score under another one, so the policy a run
reports is the one every case was scored with.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

PLAN_KEY = "continuum_scoring"


def requested_scoring_policy() -> dict[str, Any]:
    """This process's requested continuum-scoring controls, as run provenance records them."""
    from ..montecarlo.spectrum._brem_fp64_fused import continuum_scoring_provenance

    return continuum_scoring_provenance()


def require_scoring_policy(plan: Mapping[str, Any]) -> None:
    """Refuse to score under a policy other than the one ``plan`` was staged with.

    Raises
    ------
    RuntimeError
        The worker's ``PYRITE_BREM_FP64_FUSED`` / ``PYRITE_BREM_ZERO_SHARE``
        request differs from the submitter's, or the plan records none.
    """
    expected = plan.get(PLAN_KEY)
    actual = requested_scoring_policy()
    if expected != actual:
        raise RuntimeError(
            f"worker continuum scoring policy {actual} differs from the submitter's "
            f"{expected}; set PYRITE_BREM_FP64_FUSED and PYRITE_BREM_ZERO_SHARE "
            "identically on the workers, or unset them on both sides"
        )
