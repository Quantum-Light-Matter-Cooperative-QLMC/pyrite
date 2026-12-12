"""Host setup for per-primary bremsstrahlung band scoring."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np

from ..._backend import REAL, _to_cpu, xp

_SPLIT_SHORT_BANDS: ContextVar[dict[str, int] | None] = ContextVar(
    "bremslib_split_short_bands", default=None
)


@contextmanager
def _short_band_split_override():
    """Try the measured short-band launch and count the actual band tiles (#2028)."""
    tiles = {"split": 0, "fallback": 0}
    token = _SPLIT_SHORT_BANDS.set(tiles)
    try:
        yield tiles
    finally:
        _SPLIT_SHORT_BANDS.reset(token)


def _record_short_band_tile(*, split):
    tiles = _SPLIT_SHORT_BANDS.get()
    if tiles is not None:
        tiles["split" if split else "fallback"] += 1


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
        # Prove the measured 16/16/464 widths from the host offsets, without
        # reading back the staged GPU array. The fourth launch value is opt-in.
        if (
            _SPLIT_SHORT_BANDS.get() is not None
            and isinstance(weights.offsets, np.ndarray)
            and np.array_equal(weights.offsets, (0, 16, 32, 496))
        ):
            launch = (*launch, True)
        out = xp.zeros((n_electrons, weights.offsets.size - 1), dtype=band_dtype)
        return None, row_electron, None, launch, out
    band_q = xp.asarray(weights, dtype=REAL)
    if band_q.shape != grid.shape:
        raise ValueError("electron_band_weights must match E_grid_eV")
    if fused:
        launch = _fused_band_launch(band_q, weights)
        return band_q, row_electron, None, launch, xp.zeros(n_electrons, dtype=band_dtype)
    return band_q, row_electron, xp.zeros(row_electron.size, dtype=xp.float64), None, None
