"""Case-only geometry, independent of spectrum replay and streamed scoring."""

import numpy as np

from ..._energy_grid_encoding import decode_energy_grid
from ..groove import SlabGeometry


def _case_geometry(case):
    """Case-determined grids and geometry shared by transport and spectrum.

    Returns ``(E_grid, E_brem, beam_dir, n_hat, groove)``; ``E_grid`` is the
    case's line grid before any automatic resolution.
    """
    E_grid, E_brem, slab = _case_slab(case)
    beam, n_hat = slab.directions()
    return E_grid, E_brem, beam, n_hat, slab.groove


def _case_slab(case):
    """Decode grids and resolve the legacy slab once for a runner stage."""
    if "E_grid_line" in case:
        E_grid = decode_energy_grid(case["E_grid_line"])
        E_brem = decode_energy_grid(case["E_grid_brem"])
    else:
        E_grid = decode_energy_grid(case["E_grid"])
        step_b = case.get("brem_step_eV", 10.0)
        E_brem = np.arange(E_grid[0], E_grid[-1] + step_b, step_b)
    return E_grid, E_brem, SlabGeometry.from_case(case)
