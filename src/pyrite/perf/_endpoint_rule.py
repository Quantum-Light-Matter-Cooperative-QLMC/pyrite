"""Row-clipped photon panels at each scoring row's kinematic endpoint.

The BremsLib cross section of a row with kinetic energy T vanishes above the
photon energy k = T, so the integrand jumps to zero inside the output bin that
contains T. Shared Gauss nodes over that bin integrate the jump with
first-order error that does not fall with the energy order. This rule
integrates each row's endpoint bin over ``[lo, T]`` instead. It uses the
bin's own panels (absorption-edge splits and width caps) clipped at T, so
every panel stays smooth and the rule converges like the shared one. All other
bins keep the shared nodes, so output bins and their indices are unchanged.

Validation: forward-cone-row-endpoint
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .._gpu_phases import phase


@dataclass(frozen=True, slots=True)
class EndpointPanels:
    """Unit Gauss rule on every band's panels, padded to one panel count [eV]."""

    columns: NDArray[np.int64]
    low_eV: NDArray[np.float64]
    high_eV: NDArray[np.float64]
    panel_start_eV: NDArray[np.float64]
    panel_stop_eV: NDArray[np.float64]
    unit_nodes: NDArray[np.float64]
    unit_weights: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class RowEndpointRule:
    """Endpoint bin of each row (``-1`` for none) and its clipped nodes [eV]."""

    columns: NDArray[np.int64]
    nodes_eV: NDArray[np.float64]
    weights_eV: NDArray[np.float64]


def endpoint_panels(bands, order):
    """Pad each ``(col, panels_keV)`` band's panels and store the unit rule.

    Padding panels sit at the band's top edge, so clipping any interior
    endpoint gives them zero width.

    Validation: forward-cone-row-endpoint
    """
    if not bands:
        raise ValueError("row-clipped endpoints need at least one scored bin")
    width = max(len(panels) for _, panels in bands)
    start = np.empty((len(bands), width))
    stop = np.empty_like(start)
    for i, (_, panels) in enumerate(bands):
        bounds = 1e3 * np.asarray(panels, dtype=np.float64)
        start[i], stop[i] = bounds[-1, 1], bounds[-1, 1]
        start[i, : len(panels)], stop[i, : len(panels)] = bounds[:, 0], bounds[:, 1]
    x, w = np.polynomial.legendre.leggauss(order)
    return EndpointPanels(
        columns=np.array([col for col, _ in bands], dtype=np.int64),
        low_eV=start[:, 0].copy(),
        high_eV=np.array([1e3 * panels[-1][1] for _, panels in bands]),
        panel_start_eV=start,
        panel_stop_eV=stop,
        unit_nodes=0.5 * (x + 1.0),
        unit_weights=0.5 * w,
    )


def row_endpoint_rule(panels: EndpointPanels, endpoint_eV) -> RowEndpointRule:
    """Clip the panels of the band strictly containing each row's endpoint.

    Rows whose endpoint lies outside every band, or on a band edge, get
    column ``-1`` and zero weights: the shared rule integrates them exactly.

    Validation: forward-cone-row-endpoint
    """
    endpoint = np.asarray(endpoint_eV, dtype=np.float64)
    band = np.searchsorted(panels.low_eV, endpoint, side="left") - 1
    safe = np.maximum(band, 0)
    inside = (band >= 0) & (endpoint < panels.high_eV[safe])
    # Rows without an endpoint bin park zero-weight nodes at a band's low edge,
    # inside the photon tables, instead of at their own endpoint.
    top = np.where(inside, endpoint, panels.high_eV[safe])[:, None]
    start = np.minimum(panels.panel_start_eV[safe], top)
    width = np.where(inside[:, None], np.minimum(panels.panel_stop_eV[safe], top) - start, 0.0)
    nodes = start[..., None] + width[..., None] * panels.unit_nodes
    weights = width[..., None] * panels.unit_weights
    n = endpoint.size
    return RowEndpointRule(
        columns=np.where(inside, panels.columns[safe], -1),
        nodes_eV=nodes.reshape(n, -1),
        weights_eV=weights.reshape(n, -1),
    )


def shared_bin_mask(xp, rule: RowEndpointRule | None, col):
    """1 where a row's shared contribution to ``col`` stands, 0 at its endpoint bin.

    Validation: forward-cone-row-endpoint
    """
    if rule is None:
        return None
    return xp.asarray((rule.columns != col).astype(np.float64))


def add_endpoint_moments(xp, tally, ids, rule: RowEndpointRule, moments, tag):
    """Add per-row endpoint-bin moments to ``tally[moment, primary, col]``.

    The sum over rows sharing one (primary, bin) runs in row order, on device
    when ``xp`` is not NumPy, matching the shared bins' ordered reduction.

    Validation: forward-cone-row-endpoint
    """
    from pyrite.montecarlo.spectrum._ordered_bincount import _sum_prepared_bins

    valid = np.flatnonzero(rule.columns >= 0)
    if not valid.size:
        return
    cols = tally.shape[2]
    keys, inverse = np.unique(ids[valid] * cols + rule.columns[valid], return_inverse=True)
    with phase(f"{tag}.endpoint_reduce"):
        flat = tally.reshape(2, -1)
        if xp is np:
            for moment, values in enumerate(moments):
                flat[moment, keys] += np.bincount(
                    inverse, weights=values[valid], minlength=keys.size
                )
            return
        order = np.argsort(inverse, kind="stable")
        bounds = xp.asarray(np.searchsorted(inverse[order], np.arange(keys.size + 1)), xp.int64)
        gather = xp.asarray(valid[order], dtype=xp.int64)
        index = xp.asarray(keys, dtype=xp.int64)
        for moment, values in enumerate(moments):
            flat[moment, index] += _sum_prepared_bins(xp, values, gather, bounds)
