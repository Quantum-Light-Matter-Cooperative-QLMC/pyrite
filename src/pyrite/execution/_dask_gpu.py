"""Placement and worker admission for mixed-vendor shard scoring."""

_RESOURCES = {"cuda": "PYRITE_CUDA", "rocm": "PYRITE_ROCM"}


def shard_backend(shard_index: int | None = None) -> str:
    """Plan and merge on CUDA. Alternate score shards in electron-range order."""
    # This placement is part of the mixed-gpu realization and artifact identity.
    return "rocm" if shard_index is not None and shard_index % 2 else "cuda"


def worker_resources(backend: str) -> dict[str, int]:
    return {"GPU": 1, _RESOURCES[backend]: 1}


def require_worker_pools(client) -> None:
    """Fail promptly if tasks would have no eligible vendor pool."""
    pools = set()
    for worker in client.scheduler_info(n_workers=-1)["workers"].values():
        resources = worker["resources"]
        advertised = [backend for backend, label in _RESOURCES.items() if resources.get(label, 0)]
        if not advertised:
            continue
        if (
            len(advertised) != 1
            or any(
                resources.get(label) != count
                for label, count in worker_resources(advertised[0]).items()
            )
            or worker["nthreads"] != 1
        ):
            raise ValueError(
                "mixed-gpu workers need one thread, GPU=1, and exactly one of "
                "PYRITE_CUDA=1 or PYRITE_ROCM=1"
            )
        pools.add(advertised[0])
    missing = _RESOURCES.keys() - pools
    if missing:
        labels = ", ".join(_RESOURCES[backend] for backend in sorted(missing))
        raise ValueError(f"mixed-gpu needs connected workers advertising {labels}")


def require_worker_backend(expected: str) -> None:
    """Check the real process before it can publish a vendor-specific partial."""
    from .._backend import BACKEND, REAL

    if BACKEND.name != expected:
        raise RuntimeError(f"mixed-gpu expected {expected} worker, got {BACKEND.name}")
    if REAL != BACKEND.xp.float64 or not BACKEND.device.supports_fp64:
        raise RuntimeError(f"mixed-gpu {expected} worker requires PYRITE_FP64=1 and FP64 support")
    if BACKEND.xp.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError(f"mixed-gpu {expected} worker must see exactly one GPU")
