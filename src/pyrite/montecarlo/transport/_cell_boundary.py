"""CPU flight boundaries for one homogeneous union of rectilinear cells."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from ..geometry import X_MIN, Z_MAX, Z_MIN
from .photon_navigation import PhotonBox


@dataclass(frozen=True, slots=True)
class SpanBody(PhotonBox):
    """Exact host boundary inside a conservative envelope."""


@dataclass(frozen=True, slots=True)
class CellBody(SpanBody):
    """One occurrence with local half-open boxes in Å, measured from the front."""

    cells: tuple


@dataclass(frozen=True, slots=True)
class RayBody(SpanBody):
    """Reuse the prepared photon navigator on the reference CPU core."""

    identity: str
    visits_mm: Callable = field(compare=False, repr=False)

    def span(self, position, direction, previous=False):
        """ADR-0025, PENELOPE §1.4.4. Transform a local unit ray to
        sample mm and return the first forward material chord in Å.
        Discard only an outgoing boundary residual on continuation.
        A convex body contributes at most one chord.
        Validation: photon-charged-reentry, photon-primary-charged-reentry
        """
        from ._photon_geometry import _distances

        axes = np.asarray(self.axes)
        origin = self.center_ang - self.half_extent_ang[2] * axes[2]
        p = (position @ axes + origin) / 1e7
        d = direction @ axes
        visits = list(self.visits_mm(p, d))
        if visits:
            for start, end in _distances(visits):
                if not previous or start > 0:
                    return start, end
        return np.inf, np.inf


def ray_exit(px, py, pz, dx, dy, dz, z_min, z_max, shape, body, height):
    """PENELOPE §1.4.4. Stop at the current material exit in Å.
    A missed launch must never jump across a void into another chord.
    A planar front-to-back flight recovers the slab length.
    Validation: photon-charged-reentry, photon-primary-charged-reentry
    """
    start, end = body.span(np.array([px, py, pz]), np.array([dx, dy, dz]))
    scale = max(max(map(abs, body.center_ang)), max(body.half_extent_ang))
    if start > 128 * np.finfo(float).eps * scale:
        raise ValueError("charged launch outside selected ray span")
    return end, X_MIN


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
    Validation: photon-charged-reentry, photon-primary-charged-reentry
    """
    result = origins + directions * distance[:, None]
    if isinstance(box, RayBody):
        for i, (p, d) in enumerate(zip(origins, directions, strict=True)):
            if distance[i] == 0:
                continue
            start, end = box.span(p, d, previous[i])
            # Rebase at a known interior point. Subtraction of a long
            # vacuum flight can otherwise leave a thin target entirely.
            half = (end - start) / 2
            error = (
                128 * np.finfo(float).eps * max(abs(p).max(), end, max(map(abs, box.center_ang)))
            )
            if start != distance[i] or half <= error:
                raise ValueError("unresolved charged entry chord")
            mid = result[i] + half * d
            inside, back = box.span(mid, -d)
            if inside != 0 or abs(back - half) > error:
                raise ValueError("ambiguous charged entry chord")
            result[i] = mid - back * d
        return result
    cells = np.asarray(box.cells)
    for i, p in enumerate(origins):
        start, _, owner = first_span(cells, p, directions[i], previous[i])
        if owner < 0 or start != distance[i]:
            raise RuntimeError("lost selected cell entry")
        result[i] = np.clip(result[i], *cells[owner])
    return result
