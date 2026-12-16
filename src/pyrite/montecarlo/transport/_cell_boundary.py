"""CPU flight boundaries for one homogeneous union of rectilinear cells."""

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..geometry import X_MIN, Z_MAX, Z_MIN
from .photon_navigation import PhotonBox


@dataclass(frozen=True, slots=True)
class CellBody(PhotonBox):
    """One occurrence with local half-open boxes in Å, measured from the front."""

    cells: tuple


@njit(cache=True)
def first_span(cells, position, direction, previous):
    """First maximal forward material interval in Å, and entry cell index.

    ADR-0025 half-open ownership and PENELOPE §1.4.4. Clip the unit
    ray against each box and merge touching chords before skipping the
    just-exited interval. One cell gives the ordinary prism chord.
    Validation: photon-charged-reentry
    """
    spans = np.empty((len(cells), 2))
    indices = np.empty(len(cells), np.int64)
    count = 0
    for index, cell in enumerate(cells):
        lo, hi = 0.0, np.inf
        for k in range(3):
            a, b = cell[0, k], cell[1, k]
            p, d = position[k], direction[k]
            if d == 0:
                if not a <= p < b:
                    hi = 0.0
                    break
            else:
                u, v = (a - p) / d, (b - p) / d
                lo, hi = max(lo, min(u, v)), min(hi, max(u, v))
        if hi > lo:
            i = count
            while i and spans[i - 1, 0] > lo:
                spans[i, 0], spans[i, 1] = spans[i - 1, 0], spans[i - 1, 1]
                indices[i] = indices[i - 1]
                i -= 1
            spans[i, 0], spans[i, 1] = lo, hi
            indices[i] = index
            count += 1
    start, end, owner = np.inf, -np.inf, -1
    for i in range(count):
        if spans[i, 0] > end:
            if start < np.inf and not (previous and start == 0):
                return start, end, owner
            start, owner = spans[i, 0], indices[i]
        end = max(end, spans[i, 1])
    if start == np.inf or (previous and start == 0):
        return np.inf, np.inf, -1
    return start, end, owner


@njit(cache=True)
def cell_exit(px, py, pz, dx, dy, dz, z_min, z_max, shape, cells, height):
    """PENELOPE §1.4.4. Only the end of a continuous span interrupts a flight.

    Local origin at the front. A full-depth chord recovers the slab exit.
    Validation: photon-charged-reentry
    """
    start, end, _ = first_span(cells, (px, py, pz), (dx, dy, dz), False)
    # Roundoff in p + entry*d can leave a selected launch outside its face.
    if start > 64 * np.finfo(np.float64).eps * max(abs(px), abs(py), z_max):
        raise ValueError("charged launch outside selected material span")
    if dz > 0 and end == (z_max - pz) / dz:
        return end, Z_MAX
    if dz < 0 and end == (z_min - pz) / dz:
        return end, Z_MIN
    return end, X_MIN


def entry_points(box, origins, directions, distance, previous):
    """Land an admitted launch on the selected cell, before world rounding.

    PENELOPE §1.4.4, p+s d in local Å. Clip only to the already selected
    cell to remove roundoff. A zero gap preserves interior coordinates.
    Validation: photon-charged-reentry
    """
    cells = np.asarray(box.cells)
    result = origins + directions * distance[:, None]
    for i, p in enumerate(origins):
        start, _, owner = first_span(cells, p, directions[i], previous[i])
        if owner < 0 or start != distance[i]:
            raise RuntimeError("lost selected cell entry")
        result[i] = np.clip(result[i], *cells[owner])
    return result
