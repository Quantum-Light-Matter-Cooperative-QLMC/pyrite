"""Bitwise comparison of the Rust core (``pyrite._native``) with Numba kernels.

ADR-0024 ports kernels whose parity class is bit-exact: same machine, same
inputs, identical bits. Comparing ``float`` values with ``==`` would accept
``-0.0 == 0.0`` and reject ``nan == nan``; comparing bit patterns does neither.
"""

import numpy as np


def assert_same_bits(actual, expected) -> None:
    """Assert two float64 arrays (or scalars, or tuples) have identical bits."""
    got = np.atleast_1d(np.asarray(actual, dtype=np.float64))
    want = np.atleast_1d(np.asarray(expected, dtype=np.float64))
    assert got.shape == want.shape, f"shape {got.shape} != {want.shape}"
    differ = got.view(np.uint64) != want.view(np.uint64)
    if differ.any():
        first = tuple(np.argwhere(differ)[0])
        raise AssertionError(
            f"{int(differ.sum())} of {differ.size} values differ; first at {first}: "
            f"{got[first]!r} != {want[first]!r}"
        )
