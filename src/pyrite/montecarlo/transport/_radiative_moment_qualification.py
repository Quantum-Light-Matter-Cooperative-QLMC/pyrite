"""Private batch qualification of the packed CPU radiative-moment lookup."""

from operator import index

import numpy as np
from numba import njit

from ..._native_cpu import load_native_cpu
from ..._util.env import env_value
from ._jit_moment_lookup import table_moments


@njit(cache=True)
def _numba_table_moments_batch(plasma, n_layers, layers, energies_ev):
    # Validate the packed header before calling the unchecked inline flight helper.
    remaining = plasma.size - 3 * n_layers
    if n_layers <= 0 or remaining < 0 or remaining % 5 != 0:
        raise ValueError("malformed packed radiative moment table")
    total = remaining // 5
    for layer in range(n_layers):
        start = plasma[n_layers + layer]
        count = plasma[2 * n_layers + layer]
        if not (0 <= start <= total and 0 <= count <= total - start):
            raise ValueError("malformed packed radiative moment table")
        if start != int(start) or count != int(count):
            raise ValueError("malformed packed radiative moment table")
        if count < 2:
            raise ValueError("radiative moment table has fewer than two nodes")
    out = np.empty((energies_ev.size, 2), dtype=np.float64)
    for i in range(energies_ev.size):
        layer = layers[i]
        if not 0 <= layer < n_layers:
            raise ValueError("radiative moment layer index is out of range")
        out[i, 0], out[i, 1] = table_moments(plasma, n_layers, layer, energies_ev[i])
    return out


def table_moments_batch(plasma, n_layers, layers, energies_ev):
    """Evaluate paired layer/energy queries on a buffer from the transport packer."""
    plasma = np.require(plasma, np.float64, ("C", "A"))
    layers = np.require(layers, np.int64, ("C", "A"))
    energies_ev = np.require(energies_ev, np.float64, ("C", "A"))
    if plasma.ndim != 1 or layers.ndim != 1 or energies_ev.ndim != 1:
        raise ValueError("packed moments and query arrays must be one-dimensional")
    n_layers = index(n_layers)
    if not 0 < n_layers <= plasma.size // 3:
        raise ValueError("malformed packed radiative moment table")
    if layers.size != energies_ev.size:
        raise ValueError("radiative moment query arrays must have equal lengths")
    if env_value("PYRITE_FERRITE_RADIATIVE_MOMENTS") != "1":
        return _numba_table_moments_batch(plasma, n_layers, layers, energies_ev)

    native = load_native_cpu(force=True)
    kernel = getattr(native, "radiative_table_moments_batch", None)
    if not callable(kernel):
        raise RuntimeError(
            "Radiative moment lookup requires a pyrite-ferrite wheel with the kernel."
        )
    return kernel(plasma, n_layers, layers, energies_ev)
