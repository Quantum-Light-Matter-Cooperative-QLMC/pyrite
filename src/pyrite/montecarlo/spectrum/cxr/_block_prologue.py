"""Fused segment-block prologue of the batched CXR line route (#862).

Each helper is one launch on the CuPy float32 path and bit-for-bit the CuPy
chain it replaces (:mod:`._fused`); under ``rust`` on the NumPy backend the
kinematics and the slope guard are one bit-identical native pass each
(:mod:`._native_line`); otherwise it runs the chain.
"""

from . import _fused, _native_line
from ._kernels import _cxr_kin_core
from ._recoil import (
    _line_recoil_terms,
    _recoil_inverse_energy,
    _recoil_line_allowed,
    _recoil_slope_factor,
)


def block_recoil_pair(st, bt, sb, vx, vy, vz, gamma):
    """``(r_num, r_den, inv_E, denom_vac, v_dot_g)`` ahead of the in-medium root.

    One fused launch on the CuPy float32 path (bit-for-bit the chain below,
    #862); otherwise the chain: the exact-recoil terms of
    :func:`_line_recoil_terms`, the shifted vacuum denominator and ``v.g - r_num``.
    """
    inv_E = _recoil_inverse_energy(gamma)
    denom_row = st.denom_all[sb][:, None]
    fused = _fused.recoil_pair_terms(
        vx, vy, vz, bt.gx, bt.gy, bt.gz, bt.g2, bt.n_dot_g, denom_row, inv_E
    )
    if fused is not None:
        r_num, r_den, denom_vac, v_dot_g = fused
        return r_num, r_den, inv_E, denom_vac, v_dot_g
    r_num, r_den, inv_E = _line_recoil_terms(gamma, bt.g2, bt.n_dot_g)
    native = _native_line.recoil_pair_tail(vx, vy, vz, bt.gx, bt.gy, bt.gz, r_num, denom_row, r_den)
    if native is not None:
        denom_vac, v_dot_g = native
        return r_num, r_den, inv_E, denom_vac, v_dot_g
    v_dot_g = (vx * bt.gx + vy * bt.gy + vz * bt.gz) - r_num
    return r_num, r_den, inv_E, denom_row + r_den, v_dot_g


def block_n_dot_g(bt, grad, delta):
    """``n.g`` shifted by the refractive term ``delta (grad L . g)`` over the block."""
    g0, g1, g2 = grad[:, 0, None], grad[:, 1, None], grad[:, 2, None]
    fused = _fused.block_n_dot_g(g0, g1, g2, bt.gx, bt.gy, bt.gz, delta, bt.n_dot_g)
    if fused is not None:
        return fused
    grad_dot_g = g0 * bt.gx + g1 * bt.gy + g2 * bt.gz
    return bt.n_dot_g + delta * grad_dot_g


def block_slope_keep(denom, omega_res, inv_E, gamma, keep):
    """``(slope, keep)``: the sinc slope ``denom kappa`` and ``keep`` with the
    positive-mass-shell guard of :func:`_recoil_line_allowed` applied."""
    fused = _fused.recoil_slope_keep(denom, omega_res, inv_E, gamma, keep)
    if fused is not None:
        return fused
    native = _native_line.slope_allowed(denom, omega_res, inv_E, gamma)
    if native is not None:
        slope, allowed = native
        return slope, keep & allowed
    slope = denom * _recoil_slope_factor(omega_res, inv_E)
    return slope, keep & _recoil_line_allowed(denom, omega_res, inv_E, gamma)


def block_kinematics(bt, grad, delta, vx, vy, vz, denom, r_num, r_den):
    """:func:`._kernels._cxr_kin_core` at the Snell-shifted ``n.g`` of
    :func:`block_n_dot_g`: ``(omega_res, v_dot_g, detuning, k_dot_g, v_dot_kg,
    k_dot_v)`` over the block.

    One bit-identical native pass under ``rust`` on the NumPy backend;
    otherwise the two steps (the CuPy path keeps its fused launches).
    """
    native = _native_line.block_kinematics(
        vx, vy, vz, bt.gx, bt.gy, bt.gz, grad[:, 0, None], grad[:, 1, None], grad[:, 2, None],
        bt.n_dot_g, delta, denom, bt.g2, r_num, r_den,
    )  # fmt: skip
    if native is not None:
        return native
    n_dot_g_blk = block_n_dot_g(bt, grad, delta)
    return _cxr_kin_core(vx, vy, vz, bt.gx, bt.gy, bt.gz, denom, bt.g2, n_dot_g_blk, r_num, r_den)
