"""Interpolation and table dispatch for the batched line scorer."""

import numpy as np

from ...._backend import xp
from ....materials.crystal import HBARC_EV_ANG
from . import _fused
from ._kernels import _interp_gather_cxr_tables, _interp_index, _log_interp_fraction


def _line_bracket(omega_res, delta, grad2, cxr_electron, E_tab_g, lo_keep, hi_keep, *, native=None):
    """Refracted ``|k|``, ``E_res``, the keep mask and the shared bracket.

    Returns ``(k_mag, E_res, keep, idx, frac, log_frac, below, above)``; on
    CuPy float32/float64 one launch replays the chain bit for bit (#906, #1588).
    """
    fused = _fused.line_bracket(
        omega_res,
        delta,
        grad2,
        cxr_electron,
        E_tab_g,
        hbarc=HBARC_EV_ANG,
        lo_keep=lo_keep,
        hi_keep=hi_keep,
    )
    if fused is not None:
        return fused
    k_mag = omega_res * xp.sqrt(xp.where(grad2 == 0.0, 1.0, 1.0 - 2.0 * delta + delta**2 * grad2))
    E_res = HBARC_EV_ANG * omega_res
    keep = cxr_electron & (E_res > lo_keep) & (E_res > 10.0) & (E_res < hi_keep)
    if native is not None:
        bracket = native.line_bracket(np.ascontiguousarray(E_res), np.ascontiguousarray(E_tab_g))
        return k_mag, E_res, keep, *bracket
    idx, frac, below, above = _interp_index(E_res, E_tab_g)
    log_frac = _log_interp_fraction(E_res, E_tab_g, idx)
    return k_mag, E_res, keep, idx, frac, log_frac, below, above


def _gather_line_tables(native, *arrays):
    if native is None:
        return _interp_gather_cxr_tables(*arrays)
    return native.line_gather(*(np.ascontiguousarray(array) for array in arrays))
