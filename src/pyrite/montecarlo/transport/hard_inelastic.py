"""Numba kernels of the opt-in shell soft/hard inelastic transport mode.

The host builder in :mod:`.shell_transport` tabulates the stopping-closed
PENELOPE-like shell partition of :mod:`.shell_partition`; the CPU cores in
:mod:`.cores` read those tables through the scalar kernels below. This module
imports no host physics module, so the cores stay cheap to import.

RNG layout. Hard events draw from a counter-addressed SplitMix64 stream keyed
by ``_hard_stream_key_scalar(stream_key)``: the electron's own stream key
re-hashed with a salt distinct from the Urban straggling salt, so hard draws
never share addresses with the free-path/scattering or straggling streams.
Per electron the counter advances sequentially through one uniform for each
physical flight's hard optical depth and four uniforms (channel, transfer,
recoil, azimuth) for each hard event. Soft-loss fluctuations use the existing
per-``(flight, substep)`` straggling key domain, which the Urban sampler does
not use in this mode.
"""

import numpy as np
from numba import njit, uint64
from scipy.constants import c, e, m_e

from .core_geometry import _rotate_direction_scalar
from .kinematics import (
    _SM64_ONE,
    _splitmix64,
    _splitmix64_array,
    _stream_uniform_scalar,
    stream_keys,
)

_MC2_EV = m_e * c * c / e
# ``simulate_trajectories(inelastic_model=...)`` values; "continuous" is the
# historical default.
INELASTIC_MODELS = ("continuous", "shell-soft-hard")
# Differs from the Urban salt and from every constant of the counter hash.
_HARD_STREAM_SALT = np.uint64(0x3C6EF372FE94F82B)
# PENELOPE-2024 Eq. 4.59 width factor that restores the variance of a
# Gaussian truncated at three standard deviations.
_TRUNCATED_GAUSSIAN_WIDTH = 1.015387
_BISECTION_STEPS = 200
#: Safeguarded Newton inversion of the hard loss CDF (#916): step cap (each
#: step at worst halves the bracket, like the bisection) and relative step
#: size at which the iterate is at round-off.
_NEWTON_STEPS = 200
_NEWTON_RTOL = 2.0**-50
#: Added to a channel's branch (0 distant longitudinal, 1 distant transverse,
#: 2 close) in positron tables (#276): branches 3-5 select the Bhabha close
#: DCS and the largest loss ``E``. Electron tables keep 0-2 unchanged.
POSITRON_BRANCH_OFFSET = 3


def validate_inelastic_args(
    model, cutoff_eV, materials, *, energy_model, groove, stopping_tables
) -> bool:
    """Check :func:`simulate_trajectories` inelastic arguments; True in shell mode.

    The per-material ``W_c > W_cb`` check runs with the shell tables.
    """
    if model not in INELASTIC_MODELS:
        raise ValueError(f"inelastic_model must be one of {', '.join(INELASTIC_MODELS)}")
    if model == "continuous":
        if cutoff_eV is not None or materials is not None:
            raise ValueError(
                "inelastic_cutoff_eV and inelastic_materials require "
                "inelastic_model='shell-soft-hard'"
            )
        return False
    if energy_model != "midpoint":
        raise ValueError("inelastic_model='shell-soft-hard' requires energy_model='midpoint'")
    if groove is not None:
        raise NotImplementedError(
            "inelastic_model='shell-soft-hard' is not implemented for grooved transport"
        )
    if stopping_tables is None:
        raise ValueError("inelastic_model='shell-soft-hard' requires stopping_tables")
    if cutoff_eV is None or materials is None:
        raise ValueError(
            "inelastic_model='shell-soft-hard' requires inelastic_cutoff_eV and inelastic_materials"
        )
    return True


@njit(uint64(uint64), cache=True)
def _hard_stream_key_scalar(stream_key):
    """Per-electron hard-event key, disjoint from the other transport streams."""
    return _splitmix64(stream_key ^ _HARD_STREAM_SALT)


def hard_stream_keys(seed, Ne, *, start=0):
    """Host twin of :func:`_hard_stream_key_scalar` over ``[start, start + Ne)``."""
    return hard_keys_from_stream_keys(stream_keys(seed, Ne, start=start))


def hard_keys_from_stream_keys(keys):
    """Host twin of :func:`_hard_stream_key_scalar` over explicit stream keys."""
    return _splitmix64_array(np.asarray(keys, dtype=np.uint64) ^ _HARD_STREAM_SALT)


@njit(cache=True)
def _log_grid_frac(log_grid, n, log_e):
    """Lower node and fraction of ``log_e`` on a sorted, possibly uneven grid.

    Clamps to the first/last interval; the host validates the transport range
    against the grid, so the clamp only absorbs endpoint roundoff.
    """
    if log_e <= log_grid[0]:
        return 0, 0.0
    if log_e >= log_grid[n - 1]:
        return n - 2, 1.0
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if log_grid[mid] <= log_e:
            lo = mid
        else:
            hi = mid
    return lo, (log_e - log_grid[lo]) / (log_grid[hi] - log_grid[lo])


@njit(cache=True)
def _log_grid_frac_row(log_grids, row, n, log_e):
    """:func:`_log_grid_frac` on ``log_grids[row]``, read in place (#2013).

    A row view in the per-step loop increfs and decrefs the table's shared
    meminfo, an atomic on one cache line that every producer thread hits.
    """
    if log_e <= log_grids[row, 0]:
        return 0, 0.0
    if log_e >= log_grids[row, n - 1]:
        return n - 2, 1.0
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if log_grids[row, mid] <= log_e:
            lo = mid
        else:
            hi = mid
    return lo, (log_e - log_grids[row, lo]) / (log_grids[row, hi] - log_grids[row, lo])


@njit(cache=True)
def _triangle_cdf(peak_end, lower, w):
    """Unnormalized ``int_lower^w p_dis(W)/W dW`` for the triangle ``p_dis``."""
    return peak_end * np.log(w / lower) - (w - lower)


@njit(cache=True)
def _moller_j0(energy_eV, prime_eV, w):
    """``J_0^(-)`` antiderivative of ``F^(-)(E', W)/W^2`` (shell_gos twin)."""
    a = (energy_eV / (energy_eV + _MC2_EV)) ** 2
    rest = prime_eV - w
    return -1.0 / w + 1.0 / rest + (1.0 - a) / prime_eV * np.log(rest / w) + a * w / prime_eV**2


@njit(cache=True)
def _bhabha_j0(energy_eV, w):
    """``J_0^(+)`` antiderivative of ``F^(+)(E, W)/W^2`` (shell_gos twin, Eq. 3.112).

    Validation: bhabha-close
    """
    gamma = 1.0 + energy_eV / _MC2_EV
    g = ((gamma - 1.0) / gamma) ** 2
    gp1 = gamma + 1.0
    b1 = (gamma - 1.0) / (gamma * gamma * gp1) * (2.0 * gp1 * gp1 - 1.0)
    b2 = g * (3.0 * gp1 * gp1 + 1.0) / (gp1 * gp1)
    b3 = g * 2.0 * gamma * (gamma - 1.0) / (gp1 * gp1)
    b4 = g * (gamma - 1.0) ** 2 / (gp1 * gp1)
    x = w / energy_eV
    return -1.0 / w + (-b1 * np.log(w) + b2 * x - b3 * x * x / 2.0 + b4 * x**3 / 3.0) / energy_eV


@njit(cache=True)
def _split_branch(branch):
    """``(branch in 0..2, positron)`` from a possibly positron-tagged branch code.

    Validation: bhabha-close
    """
    if branch >= POSITRON_BRANCH_OFFSET:
        return branch - POSITRON_BRANCH_OFFSET, True
    return branch, False


@njit(cache=True)
def _hard_loss_bounds(energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV):
    """``(lower, upper, peak_end)`` of one channel's hard loss interval [eV].

    Matches ``shell_sampling._loss_bounds``: close losses run from
    ``max(U or W_cb, W_c)`` to ``W_max``; bound distant losses from
    ``max(U, W_c)`` to ``min(W_dis, W_max)`` with the near-threshold
    ``W_dis = E`` of PENELOPE Eqs. 3.77-3.80. ``W_max = (E+U)/2`` for
    electrons and ``E`` for positron-tagged branches (Eq. 3.88, #276).
    Validation: penelope-shell-hard-loss-sampling, bhabha-close
    """
    branch, positron = _split_branch(branch)
    w_max = energy_eV if positron else 0.5 * (energy_eV + ionization_eV)
    if branch == 2:
        base = ionization_eV if ionization_eV > 0.0 else resonance_eV
        return max(base, cutoff_eV), w_max, 0.0
    if ionization_eV == 0.0:
        return resonance_eV, resonance_eV, 0.0
    peak_end = 3.0 * resonance_eV - 2.0 * ionization_eV
    if energy_eV <= peak_end:
        peak_end = energy_eV
    upper = min(peak_end, w_max)
    return max(ionization_eV, cutoff_eV), upper, peak_end


@njit(cache=True)
def _hard_cdf_density(kind, energy_eV, prime_eV, peak_end, lower, w):
    """``(J(w), J'(w))`` of a hard loss law (#916).

    ``kind`` 0: distant triangle, ``J = peak_end ln(w/lower) - (w - lower)``
    (:func:`_triangle_cdf`, zero at ``lower``), ``J' = peak_end/w - 1``;
    1: Moller ``J_0^(-)``, ``J' = F^(-)(E', W)/W^2``; 2: Bhabha ``J_0^(+)``,
    ``J' = F^(+)(E, W)/W^2`` (PENELOPE-2024 Eqs. 3.87, 3.92, 3.96, 3.104).
    Validation: penelope-shell-hard-loss-sampling, bhabha-close
    """
    if kind == 1:
        a = (energy_eV / (energy_eV + _MC2_EV)) ** 2
        rest = prime_eV - w
        c1 = (1.0 - a) / prime_eV
        value = -1.0 / w + 1.0 / rest + c1 * np.log(rest / w) + a * w / prime_eV**2
        density = 1.0 / (w * w) + 1.0 / (rest * rest) - c1 * (1.0 / rest + 1.0 / w)
        return value, density + a / prime_eV**2
    if kind == 2:
        gamma = 1.0 + energy_eV / _MC2_EV
        g = ((gamma - 1.0) / gamma) ** 2
        gp1 = gamma + 1.0
        b1 = (gamma - 1.0) / (gamma * gamma * gp1) * (2.0 * gp1 * gp1 - 1.0)
        b2 = g * (3.0 * gp1 * gp1 + 1.0) / (gp1 * gp1)
        b3 = g * 2.0 * gamma * (gamma - 1.0) / (gp1 * gp1)
        b4 = g * (gamma - 1.0) ** 2 / (gp1 * gp1)
        x = w / energy_eV
        series = -b1 * np.log(w) + b2 * x - b3 * x * x / 2.0 + b4 * x**3 / 3.0
        slope = -b1 / w + (b2 - b3 * x + b4 * x * x) / energy_eV
        return -1.0 / w + series / energy_eV, 1.0 / (w * w) + slope / energy_eV
    return peak_end * np.log(w / lower) - (w - lower), peak_end / w - 1.0


@njit(cache=True)
def _sample_hard_transfer_eV(energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV, u):
    """Invert one channel's restricted hard loss CDF at uniform ``u`` [eV].

    Source: PENELOPE-2024 Eqs. 3.76, 3.87, 3.94, 3.96 and 3.104, restricted
    to ``W > W_c`` as in Eq. 3.124: bound distant losses have density
    ``p_dis(W)/W`` (the adopted convention of ``shell_sampling``); close
    losses ``F^(-)(E+U, W)/W^2``, or Bhabha ``F^(+)(E, W)/W^2`` (Eq. 3.92) for
    a positron-tagged branch; a conduction-band distant loss is a delta at
    ``W_cb``. Safeguarded Newton iteration on ``J(W) - J(lower) = u [J(upper)
    - J(lower)]`` (#916): a step that leaves the bracket the residual signs
    maintain is replaced by bisection, and iteration stops once a step is
    below ``_NEWTON_RTOL`` of ``W`` or the bracket closes. It reaches the
    root of the pre-#916 bisection (:func:`_sample_hard_transfer_eV_bisection`)
    to round-off in a few steps instead of about 60.

    Limits: ``u = 0`` returns the lower bound; a degenerate interval (only
    reachable where an interpolated rate straddles a channel threshold)
    returns its lower bound. Validation: penelope-shell-hard-loss-sampling, bhabha-close

    Validation: shell-soft-hard-transport
    """
    lower, upper, peak_end = _hard_loss_bounds(
        energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV
    )
    branch, positron = _split_branch(branch)
    if branch != 2 and ionization_eV == 0.0:
        return resonance_eV
    if not upper > lower:
        return lower
    prime = energy_eV + ionization_eV
    kind = 0
    if branch == 2:
        kind = 2 if positron else 1
    base, base_density = _hard_cdf_density(kind, energy_eV, prime, peak_end, lower, lower)
    top, _ = _hard_cdf_density(kind, energy_eV, prime, peak_end, lower, upper)
    target = u * (top - base)
    if not target > 0.0:
        return lower
    # Initial guess: the leading -1/W term for close losses, one Newton step
    # from the lower bound for distant ones.
    w = lower + target / base_density
    if kind != 0:
        inverse = 1.0 / lower - target
        w = 1.0 / inverse if inverse > 0.0 else upper
    lo, hi = lower, upper
    if not (w > lo and w < hi):
        w = 0.5 * (lo + hi)
    for _ in range(_NEWTON_STEPS):
        value, density = _hard_cdf_density(kind, energy_eV, prime, peak_end, lower, w)
        residual = value - base - target
        if residual == 0.0:
            return w
        if residual < 0.0:
            lo = w
        else:
            hi = w
        w_next = w - residual / density
        if not (w_next > lo and w_next < hi):
            w_next = 0.5 * (lo + hi)
        if abs(w_next - w) <= _NEWTON_RTOL * w or not (w_next > lo and w_next < hi):
            return w_next
        w = w_next
    return w


@njit(cache=True)
def _sample_hard_transfer_eV_bisection(
    energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV, u
):
    """Pre-#916 bisection inversion of one channel's restricted hard loss CDF [eV].

    Kept as the reference oracle of :func:`_sample_hard_transfer_eV`, which
    reaches the same root by safeguarded Newton iteration.

    Source: PENELOPE-2024 Eqs. 3.76, 3.87, 3.94, 3.96 and 3.104, restricted
    to ``W > W_c`` as in Eq. 3.124: bound distant losses have density
    ``p_dis(W)/W`` (the adopted convention of ``shell_sampling``); close
    losses ``F^(-)(E+U, W)/W^2``, or Bhabha ``F^(+)(E, W)/W^2`` (Eq. 3.92) for
    a positron-tagged branch; a conduction-band distant loss is a delta at
    ``W_cb``. Bisection to the float64 resolution of the loss interval
    replaces the host sampler's ``brentq``; both invert the same CDF.

    Limits: ``u = 0`` returns the lower bound; a degenerate interval (only
    reachable where an interpolated rate straddles a channel threshold)
    returns its lower bound. Validation: penelope-shell-hard-loss-sampling, bhabha-close

    Validation: shell-soft-hard-transport
    """
    lower, upper, peak_end = _hard_loss_bounds(
        energy_eV, ionization_eV, resonance_eV, branch, cutoff_eV
    )
    branch, positron = _split_branch(branch)
    if branch != 2 and ionization_eV == 0.0:
        return resonance_eV
    if not upper > lower:
        return lower
    prime = energy_eV + ionization_eV
    if branch == 2 and positron:
        base = _bhabha_j0(energy_eV, lower)
        target = u * (_bhabha_j0(energy_eV, upper) - base)
    elif branch == 2:
        base = _moller_j0(energy_eV, prime, lower)
        target = u * (_moller_j0(energy_eV, prime, upper) - base)
    else:
        target = u * _triangle_cdf(peak_end, lower, upper)
    lo, hi = lower, upper
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if branch == 2 and positron:
            value = _bhabha_j0(energy_eV, mid) - base
        elif branch == 2:
            value = _moller_j0(energy_eV, prime, mid) - base
        else:
            value = _triangle_cdf(peak_end, lower, mid)
        if value < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def _qmin_ev_scalar(energy_eV, transfer_eV):
    """Scalar twin of ``inelastic._qmin_ev`` (Geant4 PRM Penelope Eq. 127)."""
    p0 = np.sqrt(energy_eV * (energy_eV + 2.0 * _MC2_EV))
    remaining = energy_eV - transfer_eV
    p1 = np.sqrt(remaining * (remaining + 2.0 * _MC2_EV))
    dp = transfer_eV * (2.0 * (energy_eV + _MC2_EV) - transfer_eV) / (p0 + p1)
    return dp * dp / (np.sqrt(dp * dp + _MC2_EV * _MC2_EV) + _MC2_EV)


@njit(cache=True)
def _hard_primary_cosine(energy_eV, ionization_eV, resonance_eV, branch, transfer_eV, u):
    """Primary polar cosine after a hard collision, relative to the flight.

    Source: PENELOPE-2024 Eqs. 3.126-3.129 (longitudinal ``Q`` with density
    ``1/[Q(1+Q/2mc^2)]`` on ``[Q_-, Q'_k]`` and the modified resonance) and
    Eq. 3.134 (close, ``Q = W``); transverse events do not deflect. Scalar
    twin of ``shell_sampling.sample_shell_hard_collision``.

    Binary-collision kinematics are charge-independent, so a positron-tagged
    branch uses the same cosines.

    Limit: ``u = 0`` gives the minimum longitudinal ``Q`` and no deflection.
    An empty recoil interval (interpolation-edge only) returns 1.
    Validation: penelope-shell-hard-recoil

    Validation: shell-soft-hard-transport
    """
    two_mc2 = 2.0 * _MC2_EV
    branch, _ = _split_branch(branch)
    if branch == 1:
        return 1.0
    if branch == 2:
        remaining = energy_eV - transfer_eV
        return np.sqrt(remaining / energy_eV * (energy_eV + two_mc2) / (remaining + two_mc2))
    if ionization_eV > 0.0:
        full_width = 3.0 * resonance_eV - 2.0 * ionization_eV
        if energy_eV > full_width:
            resonance, q_upper = resonance_eV, ionization_eV
        else:
            resonance = (energy_eV + 2.0 * ionization_eV) / 3.0
            q_upper = ionization_eV * energy_eV / full_width
    else:
        resonance, q_upper = resonance_eV, resonance_eV
    if not resonance < energy_eV:
        return 1.0
    q_lower = _qmin_ev_scalar(energy_eV, resonance)
    if not 0.0 < q_lower < q_upper:
        return 1.0
    log_lower = np.log(q_lower / (q_lower + two_mc2))
    log_upper = np.log(q_upper / (q_upper + two_mc2))
    log_ratio = (1.0 - u) * log_lower + u * log_upper
    recoil = two_mc2 / np.expm1(-log_ratio)
    p0_sq = energy_eV * (energy_eV + two_mc2)
    remaining = energy_eV - resonance
    p1_sq = remaining * (remaining + two_mc2)
    cosine = (p0_sq + p1_sq - recoil * (recoil + two_mc2)) / (2.0 * np.sqrt(p0_sq * p1_sq))
    return min(1.0, max(-1.0, cosine))


@njit(cache=True)
def _hard_secondary_cosine(energy_eV, ionization_eV, resonance_eV, branch, transfer_eV, u):
    """Secondary polar cosine of a hard collision, relative to the flight.

    Source: PENELOPE-2024 §3.2.5.4, Eqs. 3.137-3.138: the emitted electron
    follows the momentum transfer. Longitudinal events use the recoil ``Q``
    that :func:`_hard_primary_cosine` samples from the same uniform ``u`` and
    ``cos = [p(E)^2 + p(Q)^2 - p(E - W'_k)^2] / [2 p(E) p(Q)]``; close events
    ``Q = W``; transverse events the fixed cosine 0.5 of the Geant4 Penelope
    implementation. Scalar twin of ``shell_sampling.sample_shell_hard_collision``.

    Limit: an empty recoil interval (interpolation-edge only) returns 1, as the
    primary twin does. Validation: penelope-shell-secondary-direction,
    shell-secondary-transport
    """
    two_mc2 = 2.0 * _MC2_EV
    branch, _ = _split_branch(branch)
    if branch == 1:
        return 0.5
    if branch == 2:
        return np.sqrt(transfer_eV / energy_eV * (energy_eV + two_mc2) / (transfer_eV + two_mc2))
    if ionization_eV > 0.0:
        full_width = 3.0 * resonance_eV - 2.0 * ionization_eV
        if energy_eV > full_width:
            resonance, q_upper = resonance_eV, ionization_eV
        else:
            resonance = (energy_eV + 2.0 * ionization_eV) / 3.0
            q_upper = ionization_eV * energy_eV / full_width
    else:
        resonance, q_upper = resonance_eV, resonance_eV
    if not resonance < energy_eV:
        return 1.0
    q_lower = _qmin_ev_scalar(energy_eV, resonance)
    if not 0.0 < q_lower < q_upper:
        return 1.0
    log_lower = np.log(q_lower / (q_lower + two_mc2))
    log_upper = np.log(q_upper / (q_upper + two_mc2))
    log_ratio = (1.0 - u) * log_lower + u * log_upper
    recoil = two_mc2 / np.expm1(-log_ratio)
    p0_sq = energy_eV * (energy_eV + two_mc2)
    remaining = energy_eV - resonance
    p1_sq = remaining * (remaining + two_mc2)
    q_sq = recoil * (recoil + two_mc2)
    cosine = (p0_sq + q_sq - p1_sq) / (2.0 * np.sqrt(p0_sq * q_sq))
    return min(1.0, max(-1.0, cosine))


@njit(cache=True)
def _hard_secondary_direction(
    dx, dy, dz, energy_eV, ionization_eV, resonance_eV, branch, transfer_eV, u_q, u_phi
):
    """Laboratory direction of a hard collision's secondary; no extra draw.

    Rotates :func:`_hard_secondary_cosine` about the pre-collision flight
    ``(dx, dy, dz)`` at azimuth ``(2 pi u_phi + pi) mod 2 pi``, opposite the
    primary's, in the frame the primary recoil uses
    (``shell_sampling.shell_collision_world_directions``).
    Validation: penelope-shell-secondary-direction, shell-secondary-transport
    """
    cosine = _hard_secondary_cosine(
        energy_eV, ionization_eV, resonance_eV, branch, transfer_eV, u_q
    )
    phi = (2.0 * np.pi * u_phi + np.pi) % (2.0 * np.pi)
    return _rotate_direction_scalar(dx, dy, dz, cosine, phi)


@njit(cache=True)
def _soft_loss_sample_keV(mean, variance, key, counter):
    """Soft energy loss with the first two soft moments, ``(loss, counter)``.

    Source: PENELOPE-2024 Eqs. 4.54-4.63. With ``<w> = S_s s`` and
    ``var(w) = Omega_s^2 s``: case I (``<w>^2 > 9 var``) a Gaussian of width
    ``1.015387 sigma`` truncated at ``|w - <w>| < 3 sigma`` (Box-Muller with
    rejection, two uniforms per trial); case II (``3 var < <w>^2 <= 9 var``)
    uniform on ``<w> -/+ sqrt(3) sigma``; case III a delta at zero with
    weight ``a`` plus a uniform on ``[0, w_0)``, one uniform.

    Assumptions: the soft DCS is frozen at the row's start energy (the
    Eq. 4.65 energy-dependence correction is not applied; ``max_dE_frac``
    bounds it). Limits: ``var = 0`` returns the mean; every case has mean
    ``<w>`` and variance ``var`` exactly (case I up to the published
    truncation factor), and no case returns a negative loss.
    Validation: shell-soft-hard-transport
    """
    if mean <= 0.0:
        return 0.0, counter
    if variance <= 0.0:
        return mean, counter
    sigma = np.sqrt(variance)
    mean_sq = mean * mean
    if mean_sq > 9.0 * variance:
        width = _TRUNCATED_GAUSSIAN_WIDTH * sigma
        while True:
            u1 = _stream_uniform_scalar(key, counter)
            counter = counter + _SM64_ONE
            u2 = _stream_uniform_scalar(key, counter)
            counter = counter + _SM64_ONE
            z = np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(2.0 * np.pi * u2)
            offset = width * z
            if abs(offset) < 3.0 * sigma:
                return mean + offset, counter
    u = _stream_uniform_scalar(key, counter)
    counter = counter + _SM64_ONE
    if mean_sq > 3.0 * variance:
        half = np.sqrt(3.0) * sigma
        return mean - half + 2.0 * half * u, counter
    weight = (3.0 * variance - mean_sq) / (3.0 * variance + 3.0 * mean_sq)
    top = (3.0 * variance + 3.0 * mean_sq) / (2.0 * mean)
    if u < weight:
        return 0.0, counter
    return top * (u - weight) / (1.0 - weight), counter


@njit(cache=True)
def _sample_hard_collision(
    target, E_eV, E_end_keV, E_cut_keV, u_w, u_q, u_phi, dx, dy, dz, layer, channel_rate,
    n_channels, lo, f, channel_U, channel_W, channel_branch, channel_code, cutoff_eV, secondaries,
):  # fmt: skip
    """One hard collision of layer ``layer``'s channels at ``E_eV``.

    ``target`` lies in the summed channel rate at grid position ``(lo, f)``.
    The channel tables are indexed by ``layer`` in place, never as row views
    (#2013). Returns ``(W_keV, code, cos, phi, sec_x, sec_y, sec_z, absorbed)``;
    an absorbed primary falls to its cutoff and keeps its direction.

    Validation: shell-soft-hard-transport
    """
    ch = n_channels - 1
    cumulative = 0.0
    for k_ch in range(n_channels):
        cumulative += channel_rate[layer, k_ch, lo] + f * (
            channel_rate[layer, k_ch, lo + 1] - channel_rate[layer, k_ch, lo]
        )
        if cumulative > target:
            ch = k_ch
            break
    U, W = channel_U[layer, ch], channel_W[layer, ch]
    branch = channel_branch[layer, ch]
    W_eV = _sample_hard_transfer_eV(E_eV, U, W, branch, cutoff_eV, u_w)
    if branch >= POSITRON_BRANCH_OFFSET:
        # W_max = E at the row start can exceed the soft-debited
        # row-end energy only for positrons; absorb, never overdraw.
        W_eV = min(W_eV, E_end_keV * 1.0e3)
    W_keV = W_eV * 1.0e-3
    sec_x = sec_y = sec_z = 0.0
    if secondaries:
        sec_x, sec_y, sec_z = _hard_secondary_direction(
            dx, dy, dz, E_eV, U, W, branch, W_eV, u_q, u_phi
        )
    if E_end_keV - W_keV <= E_cut_keV:
        return W_keV, channel_code[layer, ch], 1.0, 0.0, sec_x, sec_y, sec_z, True
    cosine = _hard_primary_cosine(E_eV, U, W, branch, W_eV, u_q)
    return W_keV, channel_code[layer, ch], cosine, 2.0 * np.pi * u_phi, sec_x, sec_y, sec_z, False
