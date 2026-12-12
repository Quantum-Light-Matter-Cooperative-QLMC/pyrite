"""Native runtime preflight for experimental CPU transport threads.

Validate, never mutate process environment, BLAS pools or CPU affinity.
Remote qualification must still exercise concurrent real parallel launches.
"""

import os
import sys

from .host_cpus import _usable_cpus

_NATIVE_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def scorer_lanes() -> int:
    """Concurrent GPU scoring lanes for blocked history scoring (#2013); default 1."""
    raw = os.environ.get("PYRITE_MC_SCORER_LANES", "1").strip()
    try:
        lanes = int(raw)
    except ValueError:
        lanes = 0
    if not 1 <= lanes <= 8:
        raise ValueError(f"PYRITE_MC_SCORER_LANES must be an integer from 1 to 8; got {raw!r}")
    return lanes


def validate_thread_runtime(workers: int, lanes: int = 1, *, free_threading: bool = False) -> str:
    """Require a single-native-thread, thread-safe launch environment.

    Thread routes require the GIL, as qualified by #1602. Only a route that
    passes ``free_threading`` (history GPU blocks, #2013) may run GIL-disabled,
    and only with ``PYRITE_EXPERIMENTAL_FREE_THREADING=1``. Several scoring
    lanes need that interpreter: under the GIL #2009 measured a lane convoy.
    """
    if workers < 2:
        raise ValueError("thread transport requires at least two workers")
    if lanes < 1:
        raise ValueError("thread transport requires at least one scoring lane")
    if sys._is_gil_enabled():
        if lanes > 1:
            raise ValueError("several scoring lanes require a free-threaded (GIL-disabled) Python")
    elif not free_threading:
        raise ValueError("thread transport requires a GIL-enabled Python")
    elif os.environ.get("PYRITE_EXPERIMENTAL_FREE_THREADING") != "1":
        raise ValueError(
            "free-threaded history scoring is experimental; set PYRITE_EXPERIMENTAL_FREE_THREADING=1"
        )
    # Each lane is a native thread that needs a CPU besides the producers.
    return _validate_native_threads(workers + lanes - 1)


def _validate_native_threads(workers: int) -> str:
    """Check native libraries independently of the caller's interpreter policy."""
    import numba
    from threadpoolctl import threadpool_info

    cpus = _usable_cpus()
    if cpus is None or cpus < workers + 1:
        raise ValueError("thread transport requires workers + 1 usable CPUs")
    for name in _NATIVE_THREAD_ENV:
        if os.environ.get(name) != "1":
            raise ValueError(f"thread transport requires {name}=1 before imports")
    if os.environ.get("NUMBA_THREADING_LAYER") != "threadsafe":
        raise ValueError("thread transport requires NUMBA_THREADING_LAYER=threadsafe")
    if vars(numba.config).get("THREADING_LAYER") != "threadsafe":
        raise ValueError("Numba was not initialized with a threadsafe threading layer")
    # This initializes the native threading runtime if needed; it does not
    # perform a scientific calculation or change the current thread mask.
    if vars(numba.config).get("NUMBA_NUM_THREADS") != 1 or numba.get_num_threads() != 1:
        raise ValueError("thread transport requires one Numba thread")
    layer = numba.threading_layer()
    if layer not in ("omp", "tbb"):
        raise ValueError(f"thread transport refuses Numba threading layer {layer!r}")
    for library in threadpool_info():
        if library["num_threads"] != 1:
            raise ValueError(
                f"thread transport requires one native thread: {library['internal_api']} "
                f"has {library['num_threads']}"
            )
    return layer
