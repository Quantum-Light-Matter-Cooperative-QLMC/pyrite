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


def validate_thread_runtime(workers: int) -> str:
    """Require a GIL-enabled, single-native-thread, thread-safe launch environment."""
    import numba
    from threadpoolctl import threadpool_info

    if workers < 2:
        raise ValueError("thread transport requires at least two workers")
    if not sys._is_gil_enabled():
        raise ValueError("thread transport requires a GIL-enabled Python")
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
