"""Interpolation and table dispatch for the batched line scorer."""

from functools import partial

import numpy as np

from ...._backend import REAL, xp
from ...._util.env import env_value
from ....materials.crystal import HBARC_EV_ANG
from . import _fused, _pair_mask
from ._kernels import (
    _interp_gather2d,
    _interp_gather_cxr_tables,
    _interp_index,
    _log_interp_fraction,
)

_TRIAL_SKIP_SLAB_MU = False
_COUPLING_GATHER = {
    np.dtype(dtype): _fused.interp_gather_kernel(dtype, slab_mu=False)
    for dtype in (np.float32, np.float64)
}


def _ferrite_line_bracket(native, st, bt, pack_incoherent):
    if native is None:
        return None
    buckets = env_value("PYRITE_FERRITE_CXR_BUCKETS") == "1"
    spans = env_value("PYRITE_FERRITE_CXR_SPANS") == "1"
    if not ((buckets or spans) and pack_incoherent and _pair_mask.eligible(st, bt, None)):
        return native.line_bracket
    if buckets:
        bracket = getattr(native, "line_bracket_bucketed", None)
        if not callable(bracket):
            raise RuntimeError(
                "PYRITE_FERRITE_CXR_BUCKETS=1 requires a Ferrite wheel with bucketed CXR search."
            )
        return partial(bracket, spans=True) if spans else bracket
    bracket = getattr(native, "line_bracket_spans", None)
    if not callable(bracket):
        raise RuntimeError("PYRITE_FERRITE_CXR_SPANS=1 requires a Ferrite wheel with CXR spans.")
    return bracket


def _ferrite_brackets(native, st, bt, pack_incoherent):
    """Choose the separate or fused Ferrite bracket for this scoring route."""
    if (
        native is None
        or not pack_incoherent
        or env_value("PYRITE_FERRITE_CXR_FUSED_KINEMATICS") != "1"
        or not _pair_mask.eligible(st, bt, None)
    ):
        return _ferrite_line_bracket(native, st, bt, pack_incoherent), None
    if env_value("PYRITE_FERRITE_CXR_SPANS") == "1":
        raise RuntimeError(
            "PYRITE_FERRITE_CXR_FUSED_KINEMATICS=1 cannot be combined with "
            "PYRITE_FERRITE_CXR_SPANS=1."
        )
    bracket = getattr(native, "line_bracket_fused", None)
    if not callable(bracket):
        raise RuntimeError(
            "PYRITE_FERRITE_CXR_FUSED_KINEMATICS=1 requires a Ferrite wheel with fused kinematics."
        )
    return None, bracket


def _block_line_bracket(native, st, bt, pack_incoherent, omega_res, delta, grad2, electron):
    """Defer interpolation indices until after admission on the survivor route."""
    native_bracket, native_fused = _ferrite_brackets(native, st, bt, pack_incoherent)
    if (
        _pair_mask.BRACKET_SURVIVORS
        and native_bracket is not None
        and pack_incoherent
        and _pair_mask.MAX_KEEP_FRACTION is not None
        and _ferrite_cxr_rayon()
        and _pair_mask.eligible(st, bt, native)
    ):
        kinematics = _line_kinematics(omega_res, delta, grad2, electron, bt.lo_keep, bt.hi_keep)
        return kinematics, None, native_bracket
    k_mag, E_res, keep, *bracket = _line_bracket(
        omega_res,
        delta,
        grad2,
        electron,
        st.E_tab_g,
        bt.lo_keep,
        bt.hi_keep,
        native_bracket=native_bracket,
        native_fused=native_fused,
        log_span=st.log_span,
        slab_mu=not (
            _TRIAL_SKIP_SLAB_MU
            and pack_incoherent
            and xp.__name__ == "cupy"
            and bt.escape_mu is not None
        ),
    )
    return (k_mag, E_res, keep), bracket, native_bracket


def _line_bracket(
    omega_res,
    delta,
    grad2,
    cxr_electron,
    E_tab_g,
    lo_keep,
    hi_keep,
    *,
    native_bracket=None,
    native_fused=None,
    log_span=None,
    slab_mu=True,
):
    """Refracted ``|k|``, ``E_res``, the keep mask and the shared bracket.

    Returns ``(k_mag, E_res, keep, idx, frac, log_frac, below, above)``; on
    CuPy float32/float64 one launch replays the chain bit for bit (#906, #1588).
    """
    if native_fused is not None:
        return native_fused(
            np.ascontiguousarray(omega_res),
            np.ascontiguousarray(delta),
            np.ascontiguousarray(grad2),
            np.ascontiguousarray(cxr_electron),
            np.ascontiguousarray(E_tab_g),
            HBARC_EV_ANG,
            lo_keep,
            hi_keep,
        )
    fused = _fused.line_bracket(
        omega_res,
        delta,
        grad2,
        cxr_electron,
        E_tab_g,
        hbarc=HBARC_EV_ANG,
        lo_keep=lo_keep,
        hi_keep=hi_keep,
        log_span=log_span,
        slab_mu=slab_mu,
    )
    if fused is not None:
        return fused
    k_mag, E_res, keep = _line_kinematics(omega_res, delta, grad2, cxr_electron, lo_keep, hi_keep)
    return k_mag, E_res, keep, *_line_table_bracket(E_res, E_tab_g, native_bracket, slab_mu=slab_mu)


def _line_kinematics(omega_res, delta, grad2, cxr_electron, lo_keep, hi_keep):
    k_mag = omega_res * xp.sqrt(xp.where(grad2 == 0.0, 1.0, 1.0 - 2.0 * delta + delta**2 * grad2))
    E_res = HBARC_EV_ANG * omega_res
    keep = cxr_electron & (E_res > lo_keep) & (E_res > 10.0) & (E_res < hi_keep)
    return k_mag, E_res, keep


def _line_table_bracket(E_res, E_tab_g, native_bracket, *, slab_mu=True):
    if native_bracket is not None:
        return native_bracket(np.ascontiguousarray(E_res), np.ascontiguousarray(E_tab_g))
    idx, frac, below, above = _interp_index(E_res, E_tab_g)
    log_frac = _log_interp_fraction(E_res, E_tab_g, idx) if slab_mu else None
    return idx, frac, log_frac, below, above


def _ferrite_cxr_rayon():
    return REAL == np.float64 and env_value("PYRITE_FERRITE_CXR_RAYON") == "1"


def _gather_line_tables(native, bracket, table_rows, *tables):
    if native is None:
        if bracket[2] is None:
            return (*_gather_couplings(bracket, table_rows, tables[:-1]), None)
        return _interp_gather_cxr_tables(*bracket, *tables, table_rows)
    # Packed CPU scoring uses one row per survivor. Ferrite's flat bracket
    # takes one table row per query, so pass views of the same packed columns.
    packed = table_rows.ndim == 2
    if packed:
        bracket = tuple(a.reshape(-1) for a in bracket)
        table_rows = table_rows.reshape(-1)
    args = tuple(np.ascontiguousarray(array) for array in (*bracket, *tables, table_rows))
    if _ferrite_cxr_rayon():
        from numba import get_num_threads

        gather = getattr(native, "line_gather_parallel", None)
        if not callable(gather):
            raise RuntimeError(
                "PYRITE_FERRITE_CXR_RAYON=1 requires a Ferrite wheel with parallel CXR gather."
            )
        values = gather(*args, threads=get_num_threads())
    else:
        values = native.line_gather(*args)
    return tuple(a[:, None] for a in values) if packed else values


def _gather_couplings(bracket, table_rows, tables):
    idx, frac, _, below, above = bracket
    kernel = _COUPLING_GATHER.get(frac.dtype)
    if kernel is None or idx.dtype.kind not in "iu" or any(t.dtype != frac.dtype for t in tables):
        return tuple(_interp_gather2d(idx, frac, below, above, t, table_rows) for t in tables)
    flat = kernel(
        idx,
        frac,
        below,
        above,
        *tables,
        xp.ascontiguousarray(table_rows, dtype=xp.int32),
        np.int32(idx.shape[-1]),
        np.int32(tables[0].shape[1]),
        size=idx.size,
    )
    return tuple(value.reshape(idx.shape) for value in flat)
