"""Pool initialization that can run before the simulation stack is imported."""

import os
import sys

from .._util.env import env_value, set_canonical_env

_SETTINGS: tuple[str, bool, str | None] | None = None


def _worker_settings() -> tuple[str, bool, str | None] | None:
    return _SETTINGS


def _worker_init(force_cpu: bool = False, grid_dtype: str | None = None) -> None:
    """Pin the worker's transport core, thread count and process priority.

    ``grid_dtype`` names the precision of the process that will score the
    worker's line grid, when that is not the worker's own backend.
    """
    global _SETTINGS
    inherited = env_value("PYRITE_MC_TRANSPORT_CORE", "").strip().lower()
    _SETTINGS = (inherited, force_cpu, grid_dtype)
    # Keep an explicit CPU selection, including per-electron. The adaptive
    # runner also needs the original value to handle per-case core overrides.
    if inherited in ("", "auto", "cuda"):
        set_canonical_env("PYRITE_MC_TRANSPORT_CORE", "lockstep")

    numba = sys.modules.get("numba")
    if numba is None:
        os.environ["NUMBA_NUM_THREADS"] = "1"
    else:
        numba.set_num_threads(1)

    runner = sys.modules.get("pyrite.montecarlo.runner")
    if runner is not None:
        # Fork or a spawn main module may already have imported the runner.
        runner._apply_worker_settings(inherited, force_cpu, grid_dtype)
    elif force_cpu and "pyrite._backend" not in sys.modules:
        set_canonical_env("PYRITE_MC_BACKEND", "cpu")

    try:
        if sys.platform == "win32":
            import ctypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            # Preserve the pointer-sized pseudo-handle on 64-bit Windows.
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
        elif hasattr(os, "nice"):
            os.nice(10)
    except (AttributeError, OSError):
        pass
