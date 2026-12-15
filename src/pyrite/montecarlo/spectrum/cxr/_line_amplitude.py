"""Amplitude-only twin of the fused line-amplitude kernel (#862).

:func:`_cxr_amp_sq_total_core` is :func:`._kernels._cxr_amp_sq_core` without
the PXR/CBS component outputs: the same expressions in the same order, so its
``|A|^2`` equals that kernel's first output bit for bit (checked in
``tests/montecarlo/spectrum/test_cxr_fused_cuda_parity.py``). It adds no
physics; the ledgered claim stays with ``_cxr_amp_sq_core``.
"""

from ...._backend import xp
from ._kernels import _cxr_amp_sq_core
from ._recoil import (
    _quantum_line_common,
    _quantum_line_factors,
    _quantum_line_projected,
    _recoil_compton_ang,
)


def _cxr_amp_sq_total_core(
    chi_re,
    chi_im,
    u_re,
    u_im,
    g2,
    g_dot_e,
    om,
    v_dot_e,
    vdg,
    k_dot_g,
    k_dot_v,
    gamma,
    detuning,
    k_dot_e,
    h,
):
    """``|A|^2`` of one polarization, without the PXR/CBS components."""
    pxr_num, f_cbs = _quantum_line_factors(
        h, gamma, vdg, k_dot_v, k_dot_g, g2, om * om, v_dot_e, g_dot_e, k_dot_e
    )
    return _total_intensity(chi_re, chi_im, u_re, u_im, detuning, pxr_num, f_cbs)


def _total_intensity(chi_re, chi_im, u_re, u_im, detuning, pxr_num, f_cbs):
    f_pxr = pxr_num / detuning
    re = chi_re * f_pxr + u_re * f_cbs
    im = chi_im * f_pxr + u_im * f_cbs
    return re * re + im * im


def _cxr_amp_sq_pair_core(
    chi_re,
    chi_im,
    u_re,
    u_im,
    g2,
    om,
    vdg,
    k_dot_g,
    k_dot_v,
    gamma,
    detuning,
    h,
    g_dot_es,
    v_dot_es,
    k_dot_es,
    g_dot_ep,
    v_dot_ep,
    k_dot_ep,
):
    """Total incoherent intensity, with one set of quantum factors per pair."""
    k2 = om * om
    common = _quantum_line_common(h, gamma, vdg, k_dot_v, k_dot_g, g2, k2)
    pxr_s, cbs_s = _quantum_line_projected(h, gamma, k2, v_dot_es, g_dot_es, k_dot_es, common)
    amp_s = _total_intensity(chi_re, chi_im, u_re, u_im, detuning, pxr_s, cbs_s)
    pxr_p, cbs_p = _quantum_line_projected(h, gamma, k2, v_dot_ep, g_dot_ep, k_dot_ep, common)
    amp_p = _total_intensity(chi_re, chi_im, u_re, u_im, detuning, pxr_p, cbs_p)
    return amp_s + amp_p


if hasattr(xp, "fuse"):
    _cxr_amp_sq_total_core = xp.fuse()(_cxr_amp_sq_total_core)
    _cxr_amp_sq_pair_core = xp.fuse()(_cxr_amp_sq_pair_core)


# Private switch exercised by the paired benchmark.
_TRIAL_SHARED_AMPLITUDE = False


def _line_polarization(st, blk, pol, g_dot_e, project):
    if pol.ndim == 3:
        ex, ey, ez = pol[..., 0], pol[..., 1], pol[..., 2]
    else:
        ex, ey, ez = pol[:, 0][None, :], pol[:, 1][None, :], pol[:, 2][None, :]
        g_dot_e = g_dot_e[None, :]
    return g_dot_e, *project(st, blk, ex, ey, ez)


def _incoherent_amplitudes(st, bt, blk, with_components, project):
    """``(A2, A2_pxr, A2_cbs)`` summed over both polarizations; the components are
    ``None`` unless ``with_components``.

    PXR/CBS amplitudes are read only by the component spectra and the line
    attribution audit; without either, the kernel returns |A|^2 alone. The
    first polarization seeds each sum (``0 + a2 == a2`` bit for bit, as
    ``|A|^2 >= 0``), saving the zero fill and one add (#862).
    """
    if _TRIAL_SHARED_AMPLITUDE and not with_components and xp.__name__ == "cupy":
        sigma = _line_polarization(st, blk, bt.ES, bt.G_DOT_ES, project)
        pi = _line_polarization(st, blk, bt.EP, bt.G_DOT_EP, project)
        return (
            _cxr_amp_sq_pair_core(
                blk.chi_re,
                blk.chi_im,
                blk.u_re,
                blk.u_im,
                bt.g2,
                blk.k_mag,
                blk.vdg,
                blk.k_dot_g,
                blk.k_dot_v,
                blk.gamma,
                blk.detuning,
                _recoil_compton_ang(),
                *sigma,
                *pi,
            ),
            None,
            None,
        )
    A2 = A2_pxr = A2_cbs = None
    for E_pol, g_dot_e in ((bt.ES, bt.G_DOT_ES), (bt.EP, bt.G_DOT_EP)):
        g_dot_e, v_dot_e, k_dot_e = _line_polarization(st, blk, E_pol, g_dot_e, project)
        args = (
            blk.chi_re,
            blk.chi_im,
            blk.u_re,
            blk.u_im,
            bt.g2,
            g_dot_e,
            blk.k_mag,
            v_dot_e,
            blk.vdg,
            blk.k_dot_g,
            blk.k_dot_v,
            blk.gamma,
            blk.detuning,
            k_dot_e,
            _recoil_compton_ang(),
        )
        if with_components:
            a2, a2p, a2c = _cxr_amp_sq_core(*args)
            A2_pxr = a2p if A2_pxr is None else A2_pxr + a2p
            A2_cbs = a2c if A2_cbs is None else A2_cbs + a2c
        else:
            a2 = _cxr_amp_sq_total_core(*args)
        A2 = a2 if A2 is None else A2 + a2
    return A2, A2_pxr, A2_cbs
