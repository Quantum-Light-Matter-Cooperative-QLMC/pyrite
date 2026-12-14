"""Scalar direction and boundary helpers shared by the transport cores.

Split from :mod:`pyrite.montecarlo.transport.cores` to keep that module within
the line budget; the CPU cores and the shell collision sampler import them
from here, and the CUDA kernel inlines the same arithmetic.
"""

import numpy as np
from numba import njit

from ..geometry import X_MAX, X_MIN, Y_MAX, Y_MIN, Z_MAX, Z_MIN
from ..groove import _first_surface_event_scalar_numba


@njit(cache=True)
def _rotate_direction_scalar(dx, dy, dz, cos_t, phi):
    sin_t = np.sqrt(max(0.0, 1.0 - cos_t * cos_t))
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    if abs(dx) < 0.9:
        refx, refy = 1.0, 0.0
    else:
        refx, refy = 0.0, 1.0
    ux, uy, uz = -dz * refy, dz * refx, dx * refy - dy * refx
    u_mag = np.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / u_mag, uy / u_mag, uz / u_mag
    wx, wy, wz = dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux
    a, b = sin_t * cos_phi, sin_t * sin_phi
    outx, outy, outz = (
        cos_t * dx + a * ux + b * wx,
        cos_t * dy + a * uy + b * wy,
        cos_t * dz + a * uz + b * wz,
    )
    mag = np.sqrt(outx * outx + outy * outy + outz * outz)
    return outx / mag, outy / mag, outz / mag


@njit(cache=True)
def _rotate_directions(d, cos_t, phi):
    """Rotate unit vectors by polar angle ``cos_t`` and azimuth ``phi``."""
    out = np.empty_like(d)
    for i in range(d.shape[0]):
        out[i] = _rotate_direction_scalar(d[i, 0], d[i, 1], d[i, 2], cos_t[i], phi[i])
    return out


@njit(cache=True)
def _first_prism_exit_scalar(px, py, pz, dx, dy, dz, z_min, z_max, width, height):
    """Nearest positive ray/prism intersection, matching face-order ties."""
    best_t, best_face = np.inf, -1
    half_w, half_h = 0.5 * width, 0.5 * height
    if dx < 0.0:
        t = (-half_w - px) / dx
        if 0.0 < t < best_t:
            best_t, best_face = t, X_MIN
    if dx > 0.0:
        t = (half_w - px) / dx
        if 0.0 < t < best_t:
            best_t, best_face = t, X_MAX
    if dy < 0.0:
        t = (-half_h - py) / dy
        if 0.0 < t < best_t:
            best_t, best_face = t, Y_MIN
    if dy > 0.0:
        t = (half_h - py) / dy
        if 0.0 < t < best_t:
            best_t, best_face = t, Y_MAX
    if dz < 0.0:
        t = (z_min - pz) / dz
        if 0.0 < t < best_t:
            best_t, best_face = t, Z_MIN
    if dz > 0.0:
        t = (z_max - pz) / dz
        if 0.0 < t < best_t:
            best_t, best_face = t, Z_MAX
    return best_t, best_face


#: ``finite_footprint`` codes of the CPU core geometry tuple.
FOOTPRINT_NONE, FOOTPRINT_PRISM, FOOTPRINT_CYLINDER = 0, 1, 2


@njit(cache=True)
def _first_cylinder_exit_scalar(px, py, pz, dx, dy, dz, z_min, z_max, radius):
    """Nearest exit from a z-aligned circular cylinder; the side wins cap ties.

    Distance to the curved side is the far root of
    ``|p_xy + t d_xy|^2 = R^2``: ``t = (-b + sqrt(b^2 - a c)) / a`` with
    ``a = |d_xy|^2``, ``b = p_xy . d_xy`` and ``c = |p_xy|^2 - R^2``. It uses
    the cancellation-free form ``-c / (b + sqrt(.))`` when ``b > 0``. A row on
    or outside the side that is not moving strictly inward exits after zero
    distance, as does an outside ray that misses; a surface point belongs to
    the cylinder only when its ray enters it.
    An axial ray (``a = 0``) never reaches the side. The side reports ``X_MIN``,
    so callers' side-face range check is unchanged.

    Source: analytic ray/quadric intersection; PENELOPE-2024 §1.4.4 interface
    convention. Limiting case: a radius larger than any reachable chord leaves
    the cap distances of :func:`_first_prism_exit_scalar` unchanged.
    Validation: cylinder-scene-boundary
    """
    best_t, best_face = np.inf, -1
    a = dx * dx + dy * dy
    if a > 0.0:
        b = px * dx + py * dy
        c = px * px + py * py - radius * radius
        disc = b * b - a * c
        root = np.sqrt(max(disc, 0.0))
        if c >= 0.0 and (b >= 0.0 or disc <= 0.0):
            t = 0.0
        elif b > 0.0:
            t = -c / (b + root)
        else:
            t = (root - b) / a
        best_t, best_face = max(t, 0.0), X_MIN
    if dz < 0.0:
        t = (z_min - pz) / dz
        if 0.0 < t < best_t:
            best_t, best_face = t, Z_MIN
    if dz > 0.0:
        t = (z_max - pz) / dz
        if 0.0 < t < best_t:
            best_t, best_face = t, Z_MAX
    return best_t, best_face


@njit(cache=True)
def _first_footprint_exit_scalar(px, py, pz, dx, dy, dz, z_min, z_max, shape, width, height):
    """Dispatch a finite footprint: prism, or cylinder of diameter ``width``.

    Validation: cylinder-scene-boundary
    """
    if shape == FOOTPRINT_CYLINDER:
        return _first_cylinder_exit_scalar(px, py, pz, dx, dy, dz, z_min, z_max, 0.5 * width)
    return _first_prism_exit_scalar(px, py, pz, dx, dy, dz, z_min, z_max, width, height)


@njit(cache=True)
def _searchsorted_right_scalar(bounds, x, n):
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if bounds[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _groove_reentry_scalar(sx, sy, sz, dx, dy, dz, groove_geometry, footprint):
    """Vacuum leg from a material->vacuum facet event (blazed grooves).

    ``groove_geometry`` is ``(spacing, depth, sin_tilt, cos_tilt)`` [Ang] and
    ``footprint`` is ``(z_total, finite, width, height)`` [Ang]. Returns the
    distance to the next relief/working-facet re-entry, ``inf`` when the ray
    leaves for good, and whether a finite footprint's side face comes first
    (then the distance is ``inf``). Validation: blazed-groove-geometry
    """
    spacing, depth, st, ct = groove_geometry
    entry = _first_surface_event_scalar_numba(sx, sz, dx, dz, spacing, depth, st, ct, 2)
    z_total, finite, width, height = footprint
    if finite:
        side, face = _first_prism_exit_scalar(sx, sy, sz, dx, dy, dz, 0.0, z_total, width, height)
        if face < Z_MIN and side < entry:
            return np.inf, True
    return entry, False
