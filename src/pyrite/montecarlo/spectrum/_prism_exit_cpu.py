"""Finite single-layer CPU escape geometry. Validation: segment-escape-average"""

import numpy as np
from numba import njit

from ..geometry import validate_transverse_dimensions


@njit(cache=True)
def _face_cuts(start, end, faces, ray, cuts):
    """Insert all interior pair crossings in order, even for non-nearest faces."""
    count = 1
    cuts[0] = 0.0
    for i in range(3):
        if abs(ray[i]) <= 1e-12:
            continue
        d0 = (faces[i] - start[i]) / ray[i]
        d1 = (faces[i] - end[i]) / ray[i]
        for j in range(i + 1, 3):
            if abs(ray[j]) <= 1e-12:
                continue
            a = d0 - (faces[j] - start[j]) / ray[j]
            b = d1 - (faces[j] - end[j]) / ray[j]
            # Match _cut_at_zero even for parallel distances.
            t = a / (1.0 if a == b else a - b)
            if 0.0 < t < 1.0:
                k = count
                while k > 1 and t < cuts[k - 1]:
                    cuts[k] = cuts[k - 1]
                    k -= 1
                cuts[k] = t
                count += 1
    cuts[count] = 1.0
    return count


@njit(cache=True)
def _distance(start, end, t, faces, rounded):
    """Same signed candidates as first_prism_exit, including grazing directions."""
    best = np.inf
    for k in range(3):
        if rounded[k] != 0.0:
            pos = start[k] + t * (end[k] - start[k])
            best = min(best, (faces[k] - pos) / rounded[k])
    return max(0.0, best)


@njit(cache=True, nogil=True)
def _pieces(mid, velocity, length, faces, ray, rounded, capacity):
    # Scratch is per call. Append in row-major order to match NumPy nonzero.
    owner = np.empty(capacity, dtype=np.intp)
    fraction = np.empty(capacity)
    path0 = np.empty((capacity, 1))
    path1 = np.empty((capacity, 1))
    start = np.empty(3)
    end = np.empty(3)
    cuts = np.empty(5)
    n = 0
    for row in range(len(length)):
        for k in range(3):
            offset = (0.5 * length[row]) * velocity[row, k]
            start[k] = mid[row, k] - offset
            end[k] = mid[row, k] + offset
        count = _face_cuts(start, end, faces, ray, cuts)
        for p in range(count):
            width = cuts[p + 1] - cuts[p]
            if width <= 1e-12:
                continue
            q = _distance(start, end, cuts[p] + 0.25 * width, faces, rounded)
            r = _distance(start, end, cuts[p] + 0.75 * width, faces, rounded)
            owner[n] = row
            fraction[n] = width
            path0[n, 0] = np.maximum(1.5 * q - 0.5 * r, 0.0)
            path1[n, 0] = np.maximum(1.5 * r - 0.5 * q, 0.0)
            n += 1
    return owner[:n], fraction[:n], path0[:n], path1[:n]


def cpu_box_escape(mid, velocity, length, ray, real, segments):
    """At most one crossing per active face pair plus one piece per row."""
    width, height = validate_transverse_dimensions(
        segments["crystal_width_ang"], segments["crystal_height_ang"], unit="Ang"
    )
    assert width is not None and height is not None
    ray = np.asarray(ray, dtype=np.float64)
    # Only the exit queries round the direction to the scoring precision.
    rounded = ray.astype(real).astype(np.float64)
    faces = np.where(
        ray > 0,
        [width / 2, height / 2, float(segments["thickness_ang"])],
        [-width / 2, -height / 2, 0.0],
    )
    axes = int(np.count_nonzero(np.abs(ray) > 1e-12))
    capacity = len(length) * (1 + axes * (axes - 1) // 2)
    return _pieces(mid, velocity, length, faces, ray, rounded, capacity)
