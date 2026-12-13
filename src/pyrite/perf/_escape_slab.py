"""Guarded lab-cosine contraction for the forward escape benchmark.

Source: forward-cone-relative-escape and segment-escape-average. For a
downstream-only ray, depth d (Angstrom) and lab polar cosine c give the path
d/c. Interpolate exp(-mu*d/c) at five Chebyshev roots in c and integrate
the cardinal polynomials on the accepted electron-frame arcs. See the
validation record for the optical interpolation bound and the geometric
admission. In the transparent limit the cardinal polynomials sum to one.

Validation: forward-cone-downstream-slab
"""

import math
from functools import cache

import numpy as np
from numba import njit
from numpy.polynomial import Polynomial

from ._source_cone import _ring_azimuth, _ring_nodes

SLAB_ORDER = 5
_MAX_OPTICAL_DEPTH = 3.0
_EDGE_MARGIN_ANG = 1e-5
_BINOMIAL = np.array(
    [[math.comb(i, j) if j <= i else 0 for j in range(SLAB_ORDER)] for i in range(SLAB_ORDER)],
    dtype=np.float64,
)


def _max_slab_mu(comp, energy_bounds_eV):
    """Upper bound the linear coefficient over shared and clipped energy panels.

    Validation: forward-cone-downstream-slab
    """
    from ..materials.photon_cross_sections import (
        EPDL_E_MAX_EV,
        EPDL_E_MIN_EV,
        PHOTON_CHANNELS,
        _atomic_number,
        _table,
    )

    if energy_bounds_eV is None:
        return math.inf
    low, high = energy_bounds_eV
    if not EPDL_E_MIN_EV <= low <= high <= EPDL_E_MAX_EV:
        return math.inf
    total = 0.0
    for element, density in comp:
        if not math.isfinite(density) or density < 0.0:
            return math.inf
        channels = _table()[_atomic_number(element)]
        for channel in PHOTON_CHANNELS.values():
            energy, cross_section = channels[channel]
            if high < energy[0]:
                continue
            if high > energy[-1]:
                return math.inf
            left = max(0, int(np.searchsorted(energy, low, side="left")) - 1)
            right = min(energy.size, int(np.searchsorted(energy, high, side="right")) + 1)
            if right > left:
                total += density * float(np.max(cross_section[left:right]))
    return total


def _downstream_depths(segments, rows, axis, half_angle, mu_upper):
    """Return endpoint depths for a whole tile with downstream-only cone support.

    Validation: forward-cone-downstream-slab
    """
    if (
        not math.radians(15) <= half_angle <= math.radians(30)
        or not np.array_equal(axis, [0.0, 0.0, 1.0])
        or not math.isfinite(mu_upper)
    ):
        return None
    thickness = float(segments["thickness_ang"])
    width, height = segments.get("crystal_width_ang"), segments.get("crystal_height_ang")
    mid = np.asarray(segments["r_mid"][rows], dtype=np.float64)
    length = np.asarray(segments["L_ang"][rows], dtype=np.float64)
    tangent = np.asarray(segments["v_hat"][rows], dtype=np.float64)
    offset = 0.5 * length[:, None] * tangent
    endpoints = np.stack((mid - offset, mid + offset))
    depths = thickness - endpoints[..., 2]
    if (
        np.any(~np.isfinite(depths) | (depths < 0) | (depths > thickness))
        or np.max(depths) * mu_upper > _MAX_OPTICAL_DEPTH
    ):
        return None
    if width is not None and height is not None:
        clearance = 0.5 * np.array([width, height]) - np.abs(endpoints[..., :2])
        excursion = depths[..., None] * math.tan(half_angle)
        if not np.all(clearance > excursion + _EDGE_MARGIN_ANG):
            return None
    return depths


@cache
def _cosine_rule(half_angle):
    nodes = np.cos((np.arange(SLAB_ORDER) + 0.5) * math.pi / SLAB_ORDER)
    low = math.cos(half_angle)
    coefficients = np.empty((SLAB_ORDER, SLAB_ORDER))
    for index, node in enumerate(nodes):
        cardinal = Polynomial.fromroots(np.delete(nodes, index))
        coefficients[:, index] = cardinal.coef / cardinal(node)
    return (1.0 + low) / 2 + (1.0 - low) / 2 * nodes, coefficients


@njit(cache=True)
def _lab_cosine_moments(intercept, span, half_width):
    """Average mapped lab-cosine powers over the accepted azimuth arcs."""
    powers = np.empty((intercept.size, SLAB_ORDER))
    moments = np.empty(SLAB_ORDER)
    for row in range(intercept.size):
        arc = half_width[row]
        a = intercept[row]
        b = span[row]
        sine_mean = math.sin(arc) / arc if arc != 0.0 else 1.0
        cosine = math.cos(arc)
        moments[0] = 1.0
        moments[1] = sine_mean
        for degree in range(2, SLAB_ORDER):
            moments[degree] = (
                sine_mean * cosine ** (degree - 1) + (degree - 1) * moments[degree - 2]
            ) / degree
        for degree in range(SLAB_ORDER):
            power = 0.0
            for term in range(degree + 1):
                power += _BINOMIAL[degree, term] * a ** (degree - term) * b**term * moments[term]
            powers[row, degree] = power
    return powers


def _slab_basis(knots, tilt_cos, half_angle, angular_order):
    """Contract DDCS knots with the arc-integrated lab-cosine cardinal basis.

    Validation: forward-cone-downstream-slab
    """
    _, coefficients = _cosine_rule(half_angle)
    low = math.cos(half_angle)
    scale = 2.0 / (1.0 - low)
    cosine = np.clip(tilt_cos, -1.0, 1.0)
    sine = np.sqrt((1.0 - cosine) * (1.0 + cosine))
    out = np.zeros((cosine.size, SLAB_ORDER, knots.size))
    for region, theta, measure, alpha in _ring_nodes(knots, cosine, half_angle, angular_order):
        row, panel = np.nonzero(measure)
        if not row.size:
            continue
        angle = theta[row, panel]
        u, v = cosine[row], sine[row]
        half_width = (
            0.5 * _ring_azimuth(u, v, angle, low) if region == 1 else np.full(row.size, math.pi)
        )
        powers = _lab_cosine_moments(
            scale * (u * np.cos(angle) - low) - 1, scale * v * np.sin(angle), half_width
        )
        weighted = (powers @ coefficients) * measure[row, panel, None]
        fraction = alpha[row, panel, None]
        out[row, :, panel] += (1.0 - fraction) * weighted
        out[row, :, panel + 1] += fraction * weighted
    return out


def slab_arc_geometry(depths, half_angle):
    """Represent one affine exit path at each lab-cosine node."""
    cosines, _ = _cosine_rule(half_angle)
    n = depths.shape[1]
    distances = depths[..., None] / cosines
    weights = np.ones((n, SLAB_ORDER, 1))
    pieces = (np.arange(weights.size), np.ones(weights.size), *distances.reshape(2, -1))
    return [(0, np.arange(n), pieces, weights)]
