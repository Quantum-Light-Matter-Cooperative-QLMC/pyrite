"""Host setup for per-primary bremsstrahlung band scoring."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np

from ..._backend import REAL, _to_cpu, xp

# Observation is optional. Dispatch must be identical outside a benchmark.
_BAND_TILES: ContextVar[dict[str, int] | None] = ContextVar("band_tiles", default=None)


@contextmanager
def _count_band_tiles():
    """Collect actual CuPy (CUDA/ROCm) launch routes for one request."""
    counts = {"split": 0, "warp": 0, "standard": 0, "all_bands": 0, "fallback": 0}
    token = _BAND_TILES.set(counts)
    try:
        yield counts
    finally:
        _BAND_TILES.reset(token)


def _record_band_tile(route):
    counts = _BAND_TILES.get()
    if counts is not None:
        counts[route] += 1


def _source_band_layout(weights):
    """Return source eligibility and leading warp-sized bands from host offsets.

    Only bands with at most 32 nodes can drop the upper lanes without
    changing the FP32 summation order. Other bands retain the full block.
    """
    if not (
        weights.unit_transmission
        and weights.sorted_nodes
        and isinstance(weights.offsets, np.ndarray)
    ):
        return False, 0
    offsets = weights.offsets
    widths = np.diff(offsets.astype(np.int64, copy=False))
    if (
        not widths.size
        or offsets[0] != 0
        or offsets[-1] != weights.weights.size
        or np.any(widths <= 0)
    ):
        return False, 0
    longer = np.flatnonzero(widths > 32)
    return True, int(longer[0]) if longer.size else widths.size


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
            *_source_band_layout(weights),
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
