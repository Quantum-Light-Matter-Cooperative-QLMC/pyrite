"""Energy-bin geometry and integrated natural characteristic line profiles."""

import numpy as np

from ..eedl_ionization import _require_finite


def _energy_bin_edges_and_widths(E_grid_eV: object) -> tuple[np.ndarray, np.ndarray]:
    """Nonuniform-center bin edges and widths for characteristic-line bins.

    Same convention as :func:`pyrite._grid_semantics.node_bin_edges_and_widths`
    (interior edges at the midpoint, outer edges a reflected half-width), with
    one addition: photon energy is a one-sided physical coordinate, so the low
    edge is clamped at 0 eV instead of the raw mirror reflection, which can go
    negative when the grid's first spacing exceeds ``grid[0]`` (for example a
    log-floored grid whose first two nodes are close together after a wide
    gap). No coordinate is inserted to represent that floor -- the returned
    array is still ``grid.size + 1`` edges for ``grid.size`` centres -- this
    only changes what value the existing first edge holds. The high edge is
    never clamped: no analogous physical ceiling applies to photon energy.

    Validation: characteristic-radiation
    """
    grid = np.asarray(E_grid_eV, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("characteristic spectrum requires at least two energy-bin centres")
    if not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0.0):
        raise ValueError("characteristic energy-bin centres must be finite and strictly increasing")
    edges = np.empty(grid.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (grid[:-1] + grid[1:])
    edges[0] = max(0.0, grid[0] - 0.5 * (grid[1] - grid[0]))
    edges[-1] = grid[-1] + 0.5 * (grid[-1] - grid[-2])
    return edges, np.diff(edges)


def _lorentzian_bin_weights(
    edges_eV: np.ndarray,
    line_energy_eV: float,
    fwhm_eV: float,
) -> np.ndarray:
    """Exact in-window bin masses for a Lorentzian normalized on all energies.

    The analytic CDF difference avoids point-sampling narrow natural lines.
    Probability outside the requested window is not redistributed into it, so
    the returned masses sum to at most one and off-grid lines retain their
    physical in-window tails.

    Validation: characteristic-radiation
    """
    gamma = 0.5 * _require_finite(fwhm_eV, "line FWHM", positive=True)
    centre = _require_finite(line_energy_eV, "line energy", positive=True)
    weights = (
        np.arctan((edges_eV[1:] - centre) / gamma) - np.arctan((edges_eV[:-1] - centre) / gamma)
    ) / np.pi
    weights = np.maximum(weights, 0.0)
    if not np.all(np.isfinite(weights)):
        raise ValueError("Lorentzian line has no finite mass on the requested energy grid")
    return weights
