"""Run after pinning the process backend, before starting scheduled work."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from functools import cache

from ._compute import allocation_backend


@cache
def device_provenance(expected: str) -> dict:
    """Check the actual backend and record the worker's device and allocation."""
    from ._backend import BACKEND

    if BACKEND.name != expected:
        raise RuntimeError(
            f"worker GPU backend does not match allocation: expected {expected}, got {BACKEND.name}"
        )
    if expected in ("cuda", "rocm"):
        if BACKEND.xp.cuda.runtime.getDeviceCount() != 1:
            raise RuntimeError(f"{expected} worker must see exactly one assigned GPU")
        BACKEND.xp.zeros(1)
        BACKEND.synchronize()
    return {
        **asdict(BACKEND.device),
        "fallback_reason": BACKEND.fallback_reason,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_gpu_ids": os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS"),
    }


def startup(expected: str) -> None:
    """Emit diagnostics only after the selected runtime can run device work."""
    if expected != "cpu":
        allocation_backend(expected, os.environ, require_slurm=True)
    print(
        "PyRITE device: " + json.dumps(device_provenance(expected), sort_keys=True), file=sys.stderr
    )


if __name__ == "__main__":
    startup(sys.argv[1])
