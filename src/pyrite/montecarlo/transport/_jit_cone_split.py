"""Device ELSEPA cone proposal and event-key roulette (CUDA and HIP).

Validation: detector-cone-variance-reduction
"""

import cupy as xp
import numpy as np

from .._cupy_jit import jit
from ._jit_device import (
    F64_HALF,
    F64_MC2_KEV,
    F64_ONE,
    F64_PI,
    F64_TWO,
    F64_ZERO,
    I32_ONE,
    I32_TWO,
    I32_ZERO,
    SM64_GOLDEN,
    U64_ONE,
    _elsepa_quantile_mu,
    _first_prism_exit,
    _splitmix64,
    _stream_uniform,
)
from .cone_split import _BISECTION_STEPS, _COPY_STREAM_SALT, _SPLIT_STREAM_SALT


@jit.rawkernel(device=True)
def _cone_eligible(energy, pos, at, thickness, finite, width, height, policy):
    """Gate on the current position before replacing either angular contribution."""
    n_z, min_energy, max_path = policy[2], policy[6], policy[9]
    if not energy >= min_energy:
        return False
    if max_path < F64_ZERO:
        return True
    depth = pos[at + I32_TWO]
    if finite == I32_ONE:
        distance, _face = _first_prism_exit(
            pos[at], pos[at + I32_ONE], depth, policy[0], policy[1], n_z,
            F64_ZERO, thickness, width, height,
        )  # fmt: skip
        return distance <= max_path
    if n_z > F64_ZERO:
        return thickness - depth <= n_z * max_path
    return depth <= -n_z * max_path


@jit.rawkernel(device=True)
def _cone_event_key(transport_key, flight):
    split_key = _splitmix64(transport_key ^ _SPLIT_STREAM_SALT)
    return _splitmix64(split_key + SM64_GOLDEN * (np.uint64(flight) + U64_ONE))


@jit.rawkernel(device=True)
def _cone_copy_key(event_key):
    return _splitmix64(event_key ^ _COPY_STREAM_SALT)


@jit.rawkernel(device=True)
def _cone_ladder(weight, event_key):
    """Counter 4 maps survivors onto the smallest power of two above weight."""
    if not (weight > F64_ZERO and xp.isfinite(weight)):
        return -F64_ONE
    # CUDA exp2 can put integer powers one ULP below the exact rung.
    exponent = np.int32(xp.ceil(xp.log2(weight)))
    rung = xp.ldexp(F64_ONE, exponent)
    if rung * F64_HALF >= weight:
        rung *= F64_HALF
    if rung < weight:
        rung *= F64_TWO
    # Signal an unrepresentable rung to the block collector, never drop it.
    if not (xp.isfinite(rung) and rung >= weight and weight > rung * F64_HALF):
        return -F64_ONE
    if _stream_uniform(event_key, np.uint64(4)) < weight / rung:
        return rung
    return F64_ZERO


@jit.rawkernel(device=True)
def _row_cdf_at(cdf, pdf, mu, n_mu, row, m):
    """Exact CDF of one piecewise-linear ELSEPA angular density at ``mu = m``."""
    base = row * n_mu
    if m <= mu[0]:
        return F64_ZERO
    if m >= mu[n_mu - I32_ONE]:
        return F64_ONE
    lo = I32_ZERO
    hi = n_mu - I32_ONE
    while hi - lo > I32_ONE:
        mid = (lo + hi) // I32_TWO
        if mu[mid] <= m:
            lo = mid
        else:
            hi = mid
    dmu = mu[lo + I32_ONE] - mu[lo]
    t = (m - mu[lo]) / dmu
    p0 = pdf[base + lo]
    p1 = pdf[base + lo + I32_ONE]
    value = cdf[base + lo] + dmu * (p0 * t + F64_HALF * (p1 - p0) * t * t)
    return xp.minimum(F64_ONE, xp.maximum(F64_ZERO, value))


@jit.rawkernel(device=True)
def _arc_half_width(cos_t, sin_t, cos_dn, sin_dn, cos_c):
    """Half-width of the azimuth arc about the incident direction inside the cone."""
    if sin_t * sin_dn <= np.float64(1e-300):
        return F64_PI if cos_t * cos_dn >= cos_c else F64_ZERO
    c_star = (cos_c - cos_t * cos_dn) / (sin_t * sin_dn)
    if c_star <= -F64_ONE:
        return F64_PI
    if c_star >= F64_ONE:
        return F64_ZERO
    return xp.arccos(c_star)


@jit.rawkernel(device=True)
def _cone_split_event(
    dx, dy, dz, nx, ny, nz, cos_c, sin_c, target_weight, u_ref, event_key,
    E_keV, cdf, pdf, mu, n_mu, guide, guide_cells, row, f,
):  # fmt: skip
    """Device port of the CPU ELSEPA proposal and its two roulettes."""
    cos_dn = dx * nx + dy * ny + dz * nz
    cos_dn = xp.minimum(F64_ONE, xp.maximum(-F64_ONE, cos_dn))
    sin_dn = xp.sqrt(xp.maximum(F64_ZERO, F64_ONE - cos_dn * cos_dn))
    theta_dn = xp.arccos(cos_dn)
    theta_c = xp.arcsin(sin_c)
    theta_lo = xp.maximum(F64_ZERO, theta_dn - theta_c)
    theta_hi = xp.minimum(F64_PI, theta_dn + theta_c)
    mu_lo = F64_HALF * (F64_ONE - xp.cos(theta_lo))
    mu_hi = F64_HALF * (F64_ONE - xp.cos(theta_hi))
    # Upper bound of P_band: mu(xi) >= mu_lo needs xi >= min_k F_k(mu_lo) and
    # mu(xi) <= mu_hi needs xi <= max_k F_k(mu_hi) (quantile interpolation).
    f0a = _row_cdf_at(cdf, pdf, mu, n_mu, row, mu_lo)
    f1a = _row_cdf_at(cdf, pdf, mu, n_mu, row + I32_ONE, mu_lo)
    f0b = _row_cdf_at(cdf, pdf, mu, n_mu, row, mu_hi)
    f1b = _row_cdf_at(cdf, pdf, mu, n_mu, row + I32_ONE, mu_hi)
    band_bound = xp.maximum(f0b, f1b) - xp.minimum(f0a, f1a)
    if sin_dn <= sin_c:
        arc_bound = F64_PI
    else:
        arc_bound = xp.arcsin(sin_c / sin_dn)
    bound = band_bound * arc_bound / F64_PI
    if bound <= F64_ZERO:
        return False, F64_ZERO, F64_ZERO, F64_ZERO, F64_ZERO
    keep = xp.minimum(F64_ONE, bound / target_weight)
    if _stream_uniform(event_key, np.uint64(0)) >= keep:
        return False, F64_ZERO, F64_ZERO, F64_ZERO, F64_ZERO
    # Exact uniform interval mapping into the band, by bisection on mu(xi).
    if _elsepa_quantile_mu(cdf, pdf, mu, n_mu, guide, guide_cells, row, f, F64_ZERO) >= mu_lo:
        xi_a = F64_ZERO
    else:
        lo, hi = F64_ZERO, F64_ONE
        for _ in range(_BISECTION_STEPS):
            mid = F64_HALF * (lo + hi)
            if _elsepa_quantile_mu(cdf, pdf, mu, n_mu, guide, guide_cells, row, f, mid) >= mu_lo:
                hi = mid
            else:
                lo = mid
        xi_a = hi
    if _elsepa_quantile_mu(cdf, pdf, mu, n_mu, guide, guide_cells, row, f, F64_ONE) <= mu_hi:
        xi_b = F64_ONE
    else:
        lo, hi = F64_ZERO, F64_ONE
        for _ in range(_BISECTION_STEPS):
            mid = F64_HALF * (lo + hi)
            if _elsepa_quantile_mu(cdf, pdf, mu, n_mu, guide, guide_cells, row, f, mid) <= mu_hi:
                lo = mid
            else:
                hi = mid
        xi_b = lo
    p_band = xi_b - xi_a
    if p_band <= F64_ZERO:
        return False, F64_ZERO, F64_ZERO, F64_ZERO, F64_ZERO
    xi = xi_a + _stream_uniform(event_key, np.uint64(1)) * p_band
    mu_t = _elsepa_quantile_mu(cdf, pdf, mu, n_mu, guide, guide_cells, row, f, xi)
    cos_t = F64_ONE - F64_TWO * mu_t
    sin_t = xp.sqrt(xp.maximum(F64_ZERO, F64_ONE - cos_t * cos_t))
    half = _arc_half_width(cos_t, sin_t, cos_dn, sin_dn, cos_c)
    if half <= F64_ZERO:
        return False, F64_ZERO, F64_ZERO, F64_ZERO, F64_ZERO
    psi = (F64_TWO * _stream_uniform(event_key, np.uint64(2)) - F64_ONE) * half
    # Frame about the incident direction with e1 toward n.
    if sin_dn > np.float64(1e-12):
        e1x = (nx - cos_dn * dx) / sin_dn
        e1y = (ny - cos_dn * dy) / sin_dn
        e1z = (nz - cos_dn * dz) / sin_dn
    else:
        if xp.abs(dx) < np.float64(0.9):
            rx, ry, rz = F64_ONE, F64_ZERO, F64_ZERO
        else:
            rx, ry, rz = F64_ZERO, F64_ONE, F64_ZERO
        e1x, e1y, e1z = dy * rz - dz * ry, dz * rx - dx * rz, dx * ry - dy * rx
        norm = xp.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        e1x, e1y, e1z = e1x / norm, e1y / norm, e1z / norm
    e2x, e2y, e2z = dy * e1z - dz * e1y, dz * e1x - dx * e1z, dx * e1y - dy * e1x
    a, b = sin_t * xp.cos(psi), sin_t * xp.sin(psi)
    ox = cos_t * dx + a * e1x + b * e2x
    oy = cos_t * dy + a * e1y + b * e2y
    oz = cos_t * dz + a * e1z + b * e2z
    norm = xp.sqrt(ox * ox + oy * oy + oz * oz)
    ox, oy, oz = ox / norm, oy / norm, oz / norm
    weight = p_band * half / F64_PI / keep
    if u_ref > F64_ZERO:
        # Angle-scaled roulette: the copy's direction is event state, not its future.
        cos_on = xp.minimum(F64_ONE, xp.maximum(-F64_ONE, ox * nx + oy * ny + oz * nz))
        u = (F64_ONE + E_keV / F64_MC2_KEV) * xp.arccos(cos_on) / u_ref
        keep_u = xp.minimum(F64_ONE, weight / (target_weight * xp.maximum(F64_ONE, u * u)))
        if _stream_uniform(event_key, np.uint64(3)) >= keep_u:
            return False, F64_ZERO, F64_ZERO, F64_ZERO, F64_ZERO
        weight = weight / keep_u
    return True, ox, oy, oz, weight


@jit.rawkernel(device=True)
def _append_cone_copy(
    e, flight, event_key, cap, ladder, count, rows, lineage,
    x, y, z, dx, dy, dz, energy, clock, weight,
):  # fmt: skip
    """Reserve in electron/event order and count overflow before the ladder."""
    index = count[e]
    count[e] = index + I32_ONE
    if index < cap:
        slot = np.int64(e) * np.int64(cap) + index
        if ladder:
            weight = _cone_ladder(weight, event_key)
        rows[slot, 0] = x
        rows[slot, 1] = y
        rows[slot, 2] = z
        rows[slot, 3] = dx
        rows[slot, 4] = dy
        rows[slot, 5] = dz
        rows[slot, 6] = energy
        rows[slot, 7] = clock
        rows[slot, 8] = weight
        lineage[slot, 0] = np.uint64(flight)
        lineage[slot, 1] = _cone_copy_key(event_key)


@jit.rawkernel(device=True)
def _inside_cone(dx, dy, dz, nx, ny, nz, cos_c):
    return dx * nx + dy * ny + dz * nz >= cos_c
