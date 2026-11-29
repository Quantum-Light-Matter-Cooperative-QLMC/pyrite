"""Explicit bounded CUDA tuning controls, with reproducible execution identity."""

import os

from ...._backend import BACKEND


def _integer(name, default, maximum):
    value = int(os.environ.get(name, default))
    if not 1 <= value <= maximum:
        raise ValueError(f"{name} must be in [1, {maximum}]")
    return value


def history_tile_limits():
    """(reflection tile, pair target); fixed throughout one run by the caller."""
    return (
        _integer("PYRITE_HISTORY_REFLECTION_TILE", 16, 128),
        _integer("PYRITE_HISTORY_PAIR_TARGET", 131072, 1048576),
    )


def history_tail_enabled():
    from ._history_geometry_gpu import history_gpu_available

    return history_gpu_available() and os.environ.get("PYRITE_HISTORY_TAIL_KERNEL") == "1"


def history_execution_identity():
    """Cache/restart identity of arithmetic-changing experimental routes."""
    from ._history_geometry_gpu import history_geometry_route, history_stage_route

    route = history_geometry_route()
    tiles = history_tile_limits() if history_stage_route() == "cuda-fused-batch-v1" else None
    tail = history_tail_enabled()
    spectral = os.environ.get("PYRITE_HISTORY_MANY_BANDS") == "1" and BACKEND.name in (
        "cuda",
        "rocm",
    )
    if (tiles is None or tiles == (16, 131072)) and not tail and not spectral:
        return route
    identity = (route, tiles, f"{BACKEND.name}-tail-v1" if tail else None)
    return (*identity, "ordered-many-band-v1") if spectral else identity
