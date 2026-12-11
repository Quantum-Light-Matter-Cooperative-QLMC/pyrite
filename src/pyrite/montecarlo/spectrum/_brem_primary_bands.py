"""Host setup for per-primary bremsstrahlung band scoring."""

from dataclasses import dataclass

import numpy as np

from ..._backend import REAL, _to_cpu, xp


def _fused_band_launch(band_q, host_weights):
    """Band weights and node range for the fused GPU band kernel.

    Trailing zero-weight nodes add exact zeros; ending each row at the last
    weighted node keeps every thread's node stride, so each row's sum is
    bitwise unchanged (#1567: 45% of the nodes for a 0.1-30 keV band on a
    3 MeV grid). The end index comes from the host weights, so no device sync.
    """
    weighted = np.flatnonzero(_to_cpu(host_weights))
    end = int(weighted[-1]) + 1 if weighted.size else 0
    return band_q, xp.asarray([0, end], dtype=np.uint32)


@dataclass(frozen=True, slots=True)
class _PackedBandWeights:
    """Weights and offsets for adjacent quadrature bands on a single photon axis."""

    weights: np.ndarray
    offsets: np.ndarray
    unit_transmission: bool = False
    sorted_nodes: bool = False


def _prepare_primary_bands(weights, grid, n_electrons, fused, row_ids, *, band_dtype):
    if weights is None:
        return None, None, None, None, None
    row_electron = row_ids()
    if isinstance(weights, _PackedBandWeights):
        assert fused
        launch = (
            xp.asarray(weights.weights, dtype=REAL),
            xp.asarray(weights.offsets),
            weights.sorted_nodes,
        )
        out = xp.zeros((n_electrons, weights.offsets.size - 1), dtype=band_dtype)
        return None, row_electron, None, launch, out
    band_q = xp.asarray(weights, dtype=REAL)
    if band_q.shape != grid.shape:
        raise ValueError("electron_band_weights must match E_grid_eV")
    if fused:
        launch = _fused_band_launch(band_q, weights)
        return band_q, row_electron, None, launch, xp.zeros(n_electrons, dtype=band_dtype)
    return band_q, row_electron, xp.zeros(row_electron.size, dtype=xp.float64), None, None
