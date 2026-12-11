"""Host edge-tail elementwise kernel, with reductions left to NumPy."""

import numpy as np
from numba import njit, prange


@njit(cache=True, parallel=True, fastmath=False, error_model="numpy")
def fill_edge_mass(out, mass, E_r, pi_width, edge, upper, tiny):  # pragma: no cover - numba
    """Fill the contiguous array that NumPy sums in its original order."""
    for i in prange(out.size):
        distance = edge - E_r[i] if upper else E_r[i] - edge
        share = (
            np.minimum(1.0 / (pi_width[i] * max(distance, tiny)), 1.0) if distance > 0.0 else 1.0
        )
        out[i] = mass[i] * share
