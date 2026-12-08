"""Compute intent and allocation evidence, usable before importing the backend."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

AUTO_GPU = "gpu"
BACKEND_REQUESTS = ("auto", AUTO_GPU, "cpu", "cuda", "rocm", "sycl")
SCHEDULED_GPU_BACKENDS = ("cuda", "rocm")
_VISIBILITY = {
    "cuda": ("CUDA_VISIBLE_DEVICES",),
    "rocm": ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"),
}


def scheduled_request(accelerator: str, gpu_count: int) -> str:
    """Translate scheduler resources to a runtime request."""
    if not gpu_count:
        return "cpu"
    return AUTO_GPU if accelerator == "any" else accelerator


def _device_ids(value: str) -> list[str]:
    if value.strip() in ("", "-1", "NoDevFiles", "none", "void"):
        return []
    return [device.strip() for device in value.split(",")]


def _single_device(value: str) -> bool:
    ids = _device_ids(value)
    return len(ids) == 1 and not any(character.isspace() for character in ids[0])


def allocation_backend(request: str, env: Mapping[str, str], *, require_slurm: bool) -> str:
    """Use one assigned device; scheduler global IDs are never runtime ordinals."""
    if request == "cpu":
        return request
    if request not in (AUTO_GPU, *SCHEDULED_GPU_BACKENDS):
        raise ValueError(f"unsupported scheduled GPU request {request!r}")
    if require_slurm:
        ids = env.get("SLURM_STEP_GPUS") or env.get("SLURM_JOB_GPUS", "")
        if not _single_device(ids):
            raise RuntimeError(
                "expected one GPU in SLURM_STEP_GPUS or SLURM_JOB_GPUS; "
                "request one GPU and check the site's SLURM GPU configuration"
            )
    candidates = SCHEDULED_GPU_BACKENDS if request == AUTO_GPU else (request,)
    eligible = []
    for backend in candidates:
        masks = [env[key] for key in _VISIBILITY[backend] if key in env]
        if masks and all(_single_device(mask) for mask in masks):
            eligible.append(backend)
    if len(eligible) != 1:
        raise RuntimeError(
            f"cannot establish explicit GPU device visibility for {request!r}; "
            "set a single assigned device using CUDA_VISIBLE_DEVICES for CUDA or "
            "ROCR_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES for ROCm in the site job setup"
        )
    return eligible[0]


def main() -> int:
    """Resolve the allocation using only the system or submitter Python."""
    try:
        backend = allocation_backend(sys.argv[1], os.environ, require_slurm=True)
    except (RuntimeError, ValueError) as error:
        print(f"PyRITE GPU allocation: {error}", file=sys.stderr)
        return 1
    print(backend)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
