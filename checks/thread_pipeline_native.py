"""Native-thread smoke for #1602, using the thread-pipeline launch environment.

This tests simultaneous Numba parallel launches, not scientific transport.
Run in an isolated job before the real thread-fed ROCm qualification.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numba
import numpy as np

from pyrite.montecarlo.runner._thread_runtime import validate_thread_runtime


@numba.njit(parallel=True, nogil=True)
def _parallel(values):
    out = np.empty_like(values)
    for i in numba.prange(values.size):
        out[i] = values[i] * 3 + 1
    return out


def main() -> None:
    workers = 2
    layer = validate_thread_runtime(workers)
    inputs = [np.arange(200_000, dtype=np.int64) + i for i in range(workers)]
    _parallel(inputs[0])  # Compile once, before simultaneous entry.
    gate = Barrier(workers, timeout=30)

    def run(values):
        if numba.get_num_threads() != 1:
            raise RuntimeError("unexpected native worker thread mask")
        gate.wait()
        for _ in range(8):
            if not np.array_equal(_parallel(values), values * 3 + 1):
                raise RuntimeError("concurrent Numba output mismatch")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, values) for values in inputs]
        for future in futures:
            future.result(timeout=60)
    print(json.dumps({"threading_layer": layer, "workers": workers, "parity": True}))


if __name__ == "__main__":
    main()
