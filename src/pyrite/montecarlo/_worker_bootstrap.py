"""Pool initialization that can run before the simulation stack is imported."""

import os
import sys
import threading
import warnings
from multiprocessing.context import SpawnContext, SpawnProcess

from .._util.env import env_value, set_canonical_env

_SETTINGS: tuple[str, bool, str | None] | None = None
_LAUNCH_LOCK = threading.Lock()


class _CpuBackendSpawnProcess(SpawnProcess):
    """A spawned worker whose interpreter starts with ``PYRITE_MC_BACKEND=cpu`` (#1651).

    A spawn or forkserver child imports the parent's main module as
    ``__mp_main__`` before the pool initializer runs. A script that imports the
    runner at module top level thereby imports ``pyrite._backend``, whose
    automatic selection opens a device context, and the forkserver itself
    preloads that module. The variable is set only while this process is
    launched; the child's environment is copied from it at exec, so it is in
    place before the main module is imported.
    """

    @staticmethod
    def _Popen(process_obj):
        with _LAUNCH_LOCK:
            previous = os.environ.get("PYRITE_MC_BACKEND")
            os.environ["PYRITE_MC_BACKEND"] = "cpu"
            try:
                return SpawnProcess._Popen(process_obj)
            finally:
                if previous is None:
                    del os.environ["PYRITE_MC_BACKEND"]
                else:
                    os.environ["PYRITE_MC_BACKEND"] = previous


class CpuBackendSpawnContext(SpawnContext):
    """``spawn`` start method for pools whose workers must stay off the device."""

    Process = _CpuBackendSpawnProcess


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

    if force_cpu:
        _warn_if_device_backend()
    runner = sys.modules.get("pyrite.montecarlo.runner")
    if runner is not None:
        # Fork or a spawn main module may already have imported the runner.
        runner._apply_worker_settings(inherited, force_cpu, grid_dtype)
    elif force_cpu and "pyrite._backend" not in sys.modules:
        set_canonical_env("PYRITE_MC_BACKEND", "cpu")

    _lower_priority()


def _warn_if_device_backend() -> None:
    """Name the cause when a forced-CPU worker already selected a device backend."""
    backend = getattr(sys.modules.get("pyrite._backend"), "BACKEND", None)
    name = getattr(backend, "name", "cpu")
    if name == "cpu":
        return
    warnings.warn(
        f"transport worker {os.getpid()} selected the {name} backend before its pool "
        "initializer ran, so it holds a device context although it transports on the "
        "CPU. The worker imported PyRITE while re-importing the main module or from its "
        "start method's preload. Import PyRITE inside the script's "
        "`if __name__ == '__main__':` block, or start the pool so that "
        "PYRITE_MC_BACKEND=cpu is set when each worker launches, as run_cases does.",
        RuntimeWarning,
        stacklevel=3,
    )


def _lower_priority() -> None:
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
