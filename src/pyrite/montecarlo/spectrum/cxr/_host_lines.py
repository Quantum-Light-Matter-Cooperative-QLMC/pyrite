"""Fused host kernel for one reflection's incoherent per-hkl lines (#1978).

The NumPy route of :func:`._per_hkl._reflection_lines` evaluates each line
quantity as a separate full-length array pass, so on the CPU it is memory
bound and single threaded. This module computes the same quantities in two
parallel Numba passes: the first over every segment (resonance, in-medium
root, recoil guard and energy window), the second over the kept lines
(couplings, absorption, amplitudes, escape transmission, weight and width).

Each line depends only on its own segment, so the result does not depend on
thread count. The arithmetic follows the NumPy route but is not bit-for-bit
with it: the transcendental functions and some products are evaluated in a
different order, which moves line weights at rounding level.

Validation: host-line-kernel-fusion
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ...._backend import REAL
from ....materials.crystal import ALPHA_FS, HBARC_EV_ANG, M_E_EV
from ..segment_escape import _CXR_PIECE_MEAN
from . import _recoil
from ._cpu_reduce import numpy_backend
from ._kernels import _RESONANCE_ROOT_RTOL, _line_keep_window
from ._per_hkl_reduce import ReflectionLines

#: Use the fused host kernel; ``False`` restores the NumPy route (cross-checks).
HOST_FUSED_LINES = True

_PREF_C1 = 4.0 * math.pi**2 * HBARC_EV_ANG


def host_lines_apply(st, mu_tables) -> bool:
    """Whether :func:`host_reflection_lines` owns ``st``'s incoherent lines."""
    req = st.request
    return (
        HOST_FUSED_LINES
        and numpy_backend()
        and np.dtype(REAL) == np.float64
        and not req.coherent
        and not st.grouped
        and mu_tables is None
        and _CXR_PIECE_MEAN.get() is None
        and st.escape_pieces is not None
        and int(st.escape_pieces[1].shape[2]) == 1
    )


@njit(cache=True, inline="always")
def _dot(a, b):  # pragma: no cover - numba
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, inline="always")
def _bracket(x, grid):  # pragma: no cover - numba
    """``_interp_index`` for one key: clipped index, fraction, endpoint flags."""
    n = grid.size
    i = min(max(np.searchsorted(grid, x), 1), n - 1)
    frac = (x - grid[i - 1]) / (grid[i] - grid[i - 1])
    return i, frac, x <= grid[0], x >= grid[n - 1]


@njit(cache=True, inline="always")
def _gather(i, frac, below, above, f):  # pragma: no cover - numba
    """``_interp_gather1d`` for one key."""
    if below:
        return f[0]
    if above:
        return f[f.size - 1]
    f0 = f[i - 1]
    return f0 + frac * (f[i] - f0)


@njit(cache=True, parallel=True)
def _resonances(
    v_all,
    gamma_all,
    denom_all,
    grad_all,
    electron,
    G,
    n_hat,
    rows,
    g2,
    delta_tab,
    E_tab,
    hbarc,
    recoil_hbarc,
    m_e,
    rtol,
    lo_keep,
    hi_keep,
    keep,
    omega,
    denom_out,
    delta_out,
):  # pragma: no cover - numba
    """Pass 1: in-medium recoil resonance and keep mask of every segment.

    ``_line_recoil_terms`` + ``_in_medium_kinematics`` + the window and
    ``_recoil_line_allowed`` guard of ``_reflection_lines``, per segment.

    Validation: host-line-kernel-fusion
    """
    for i in prange(v_all.shape[0]):
        g = G[rows[i]]
        v = v_all[i]
        grad = grad_all[i]
        gamma = gamma_all[i]
        inv_E = recoil_hbarc / (gamma * m_e)
        num = _dot(v, g) - 0.5 * g2 * inv_E
        d_vac = denom_all[i] + _dot(g, n_hat) * inv_E
        v_grad = _dot(v, grad)
        grad2 = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]
        den = d_vac
        prev = den
        delta = 0.0
        for _ in range(3):
            j, fr, lo, hi = _bracket(hbarc * (num / den), E_tab)
            delta = _gather(j, fr, lo, hi, delta_tab)
            prev = den
            den = d_vac - delta * v_grad
        settled = abs(den - prev) <= rtol * abs(den) and 2.0 * abs(delta) * grad2 < 1.0
        if not settled:
            den = np.nan
        om = num / den
        E_res = hbarc * om
        keep[i] = (
            electron[i]
            and E_res > lo_keep
            and E_res > 10.0
            and E_res < hi_keep
            and den > 0
            and om * inv_E <= 1.0 - 1.0 / gamma
        )
        omega[i] = om
        denom_out[i] = den
        delta_out[i] = delta


@njit(cache=True, inline="always")
def _amp_sq(
    chi_re,
    chi_im,
    u_re,
    u_im,
    g2,
    g_dot_e,
    k_mag,
    v_dot_e,
    vdg,
    k_dot_g,
    k_dot_v,
    gamma,
    detuning,
    k_dot_e,
    h,
):  # pragma: no cover - numba
    """``_cxr_amp_sq_core`` with ``_quantum_line_factors`` inlined, for one line."""
    k2 = k_mag * k_mag
    gg = gamma * gamma
    n_1 = h * g2 - 2.0 * gamma * vdg
    n_2 = n_1 + 2.0 * h * k_dot_g
    n_f = h * (g2 + 2.0 * k_dot_g + k2) - 2.0 * gamma * (vdg + k_dot_v)
    e_1 = math.sqrt(gg + h * n_1)
    e_2 = math.sqrt(gg + h * (h * k2 - 2.0 * gamma * k_dot_v))
    e_f = math.sqrt(gg + h * n_f)
    s_if = gamma + e_f
    ge_ke = g_dot_e + k_dot_e
    pxr_num = (-n_f * ge_ke - k2 * (2.0 * gamma * v_dot_e - h * ge_ke)) / s_if
    s_1 = e_1 + gamma
    s_3 = e_1 + e_f
    s_4 = gamma + e_2
    x = 2.0 * gamma * v_dot_e - h * k_dot_e
    sigma = s_if + e_1 + e_2
    f_cbs = 2.0 * g_dot_e * s_1 / (s_3 * n_1) + x * (
        n_1 * (n_f / s_if) * sigma - 2.0 * s_1 * s_4 * k_dot_g
    ) / (s_3 * s_4 * n_1 * n_2)
    f_pxr = pxr_num / detuning
    re = chi_re * f_pxr + u_re * f_cbs
    im = chi_im * f_pxr + u_im * f_cbs
    return (
        re * re + im * im,
        (chi_re * chi_re + chi_im * chi_im) * f_pxr * f_pxr,
        (u_re * u_re + u_im * u_im) * f_cbs * f_cbs,
    )


@njit(cache=True, inline="always")
def _mu(i, below, above, log_fr, log_mu):  # pragma: no cover - numba
    """``_interp_elemental_mu`` for one key: sum of exp of log-interpolated rows."""
    total = 0.0
    last = log_mu.shape[1] - 1
    for e in range(log_mu.shape[0]):
        if below:
            total += math.exp(log_mu[e, 0])
        elif above:
            total += math.exp(log_mu[e, last])
        else:
            f0 = log_mu[e, i - 1]
            total += math.exp(f0 + log_fr * (log_mu[e, i] - f0))
    return total


@njit(cache=True, inline="always")
def _transmission(frac, start, end, mu):  # pragma: no cover - numba
    """``piece_mean_transmission`` of one segment's single-layer pieces."""
    total = 0.0
    for p in range(frac.shape[0]):
        a = start[p, 0] * mu
        b = end[p, 0] * mu
        lo = min(a, b)
        d = abs(b - a)
        ratio = -math.expm1(-d) / d if d > 1.0e-4 else 1.0 - 0.5 * d + d * d / 6.0
        total += frac[p] * (math.exp(-lo) * ratio)
    return total


@njit(cache=True, inline="always")
def _log_fraction(x, grid, i):  # pragma: no cover - numba
    """``_log_interp_fraction`` for one key."""
    x0 = grid[i - 1]
    x1 = grid[i]
    bounded = min(max(x, x0), x1)
    return math.log1p((bounded - x0) / x0) / math.log1p((x1 - x0) / x0)


@njit(cache=True, parallel=True)
def _line_weights(
    idx,
    v_all,
    gamma_all,
    t_all,
    grad_all,
    piece_frac,
    esc_frac,
    esc_start,
    esc_end,
    G,
    ES,
    EP,
    n_hat,
    rows,
    omega,
    denom,
    delta_all,
    g2,
    E_tab,
    tables,
    log_mu,
    recoil_hbarc,
    m_e,
    h,
    hbarc,
    alpha,
    pref_c1,
    wm,
    E_r,
    a_width,
    weight,
    w_pxr,
    w_cbs,
    T_abs,
):  # pragma: no cover - numba
    """Pass 2: couplings, |A|^2, escape mean and line weight of each kept line.

    Steps 3-7 of the incoherent ``_reflection_lines`` route, per line.
    ``tables`` rows are chi real/imag and U_g/m real/imag on ``E_tab``.

    Validation: host-line-kernel-fusion
    """
    for k in prange(idx.size):
        i = idx[k]
        o = rows[i]
        g, es, ep = G[o], ES[o], EP[o]
        v = v_all[i]
        grad = grad_all[i]
        gamma = gamma_all[i]
        om = omega[i]
        dnm = denom[i]
        delta = delta_all[i]
        inv_E = recoil_hbarc / (gamma * m_e)
        r_den = _dot(g, n_hat) * inv_E
        vdg = _dot(v, g)
        e_r = hbarc * om
        kappa = 1.0 / (1.0 - om * inv_E)
        j, fr, lo, hi = _bracket(e_r, E_tab)
        chi_re = _gather(j, fr, lo, hi, tables[0])
        chi_im = _gather(j, fr, lo, hi, tables[1])
        u_re = _gather(j, fr, lo, hi, tables[2])
        u_im = _gather(j, fr, lo, hi, tables[3])
        mu = _mu(j, lo, hi, _log_fraction(e_r, E_tab, j), log_mu)
        grad2 = grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]
        root = 1.0 if grad2 == 0.0 else 1.0 - 2.0 * delta + delta * delta * grad2
        k_mag = om * math.sqrt(root)
        k_dot_v = om * ((1.0 - dnm) + r_den)
        k_dot_g = om * (_dot(g, n_hat) + delta * _dot(grad, g))
        detuning = g2 + 2.0 * k_dot_g
        a2 = a2_pxr = a2_cbs = 0.0
        for e in (es, ep):
            p, q, r = _amp_sq(
                chi_re,
                chi_im,
                u_re,
                u_im,
                g2,
                _dot(g, e),
                k_mag,
                _dot(v, e),
                vdg,
                k_dot_g,
                k_dot_v,
                gamma,
                detuning,
                om * delta * _dot(grad, e),
                h,
            )
            a2 += p
            a2_pxr += q
            a2_cbs += r
        t_abs = _transmission(esc_frac[i], esc_start[i], esc_end[i], mu) * piece_frac[i]
        t_L = t_all[i]
        pref = alpha * om / pref_c1 * t_L * t_L * t_abs
        E_r[k] = e_r
        a_width[k] = (dnm * kappa) * t_L / (2.0 * hbarc)
        weight[k] = pref * a2 * wm
        w_pxr[k] = pref * a2_pxr * wm
        w_cbs[k] = pref * a2_cbs * wm
        T_abs[k] = t_abs


def _rows3(a):
    """A ``(3,)`` or ``(n, 3)`` orientation array as contiguous ``(m, 3)`` float64."""
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64).reshape(-1, 3))


def host_reflection_lines(st, g_vec, e_s, e_p, g2, chi, wm, rows=None):
    """One reflection's incoherent lines through the fused kernel, or ``None``.

    ``g_vec``, ``e_s`` and ``e_p`` are one ``(3,)`` orientation, one row per
    segment, or (with ``rows``) one row per primary addressed by ``rows``.
    ``chi`` is ``(chi_re, chi_im, u_re, u_im)`` on ``st.E_tab_g``. Returns the
    :class:`ReflectionLines` the NumPy route would, for
    :func:`commit_reflection_lines`.

    Validation: host-line-kernel-fusion
    """
    n = int(st.v_all.shape[0])
    G, ES, EP = _rows3(g_vec), _rows3(e_s), _rows3(e_p)
    if rows is None:
        rows = np.arange(n) if G.shape[0] > 1 else np.zeros(n, dtype=np.intp)
    rows = np.ascontiguousarray(rows, dtype=np.intp)
    n_hat = np.ascontiguousarray(st.n_hat_d, dtype=np.float64)
    E_tab = np.ascontiguousarray(st.E_tab_g, dtype=np.float64)
    lo_keep, hi_keep = _line_keep_window(st.E_grid, st.request.truncation_audit)
    recoil_hbarc = float(_recoil._RECOIL_HBARC_EV_ANG)
    keep = np.empty(n, dtype=np.bool_)
    omega, denom, delta = (np.empty(n) for _ in range(3))
    grad = np.ascontiguousarray(st.escape_gradient, dtype=np.float64)
    _resonances(
        st.v_all,
        st.gamma_all,
        st.denom_all,
        grad,
        st.cxr_electron,
        G,
        n_hat,
        rows,
        float(g2),
        np.ascontiguousarray(st.delta_tab_g, dtype=np.float64),
        E_tab,
        HBARC_EV_ANG,
        recoil_hbarc,
        M_E_EV,
        _RESONANCE_ROOT_RTOL,
        lo_keep,
        hi_keep,
        keep,
        omega,
        denom,
        delta,
    )
    idx = np.flatnonzero(keep)
    if not idx.size:
        return None
    out = [np.empty(idx.size) for _ in range(6)]
    esc_frac, esc_start, esc_end = st.escape_pieces
    tables = np.ascontiguousarray(np.stack([np.asarray(t, dtype=np.float64) for t in chi]))
    _line_weights(
        idx,
        st.v_all,
        st.gamma_all,
        st.t_L_all,
        grad,
        st.piece_fraction,
        esc_frac,
        esc_start,
        esc_end,
        G,
        ES,
        EP,
        n_hat,
        rows,
        omega,
        denom,
        delta,
        float(g2),
        E_tab,
        tables,
        np.ascontiguousarray(st.log_mu_tab_g, dtype=np.float64),
        recoil_hbarc,
        M_E_EV,
        recoil_hbarc / M_E_EV,
        HBARC_EV_ANG,
        ALPHA_FS,
        _PREF_C1,
        float(wm),
        *out,
    )
    E_r, a_width, weight, w_pxr, w_cbs, T_abs = out
    targets = [(weight, st.spec)]
    if st.request.components:
        targets += [(w_pxr, st.spec_pxr), (w_cbs, st.spec_cbs)]
    return ReflectionLines(targets, E_r, a_width, weight, idx, T_abs)


__all__ = ["host_lines_apply", "host_reflection_lines"]
