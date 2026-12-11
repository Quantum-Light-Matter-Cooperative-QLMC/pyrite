"""Skip tests that force concurrent Numba parallel launches on a layer that aborts."""

import numba
import pytest

from pyrite.montecarlo.spectrum.cxr import _bin_queue


@numba.njit(parallel=True, cache=False)
def _warm(n):
    total = 0
    for i in numba.prange(n):
        total += i
    return total


def require_concurrent_numba_launches() -> None:
    """Skip unless the threading layer accepts parallel launches from two threads.

    The layer is only known after a first parallel launch. The ``workqueue``
    layer aborts the process on concurrent launches, so a test that patches
    the production guard away must not run there.
    """
    _warm(8)
    if not _bin_queue.concurrent_numba_launches():
        pytest.skip("Numba threading layer does not accept concurrent parallel launches")
