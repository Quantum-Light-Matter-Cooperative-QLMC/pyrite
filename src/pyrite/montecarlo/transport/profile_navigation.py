"""Forward ray intervals in extruded piecewise linear profiles."""

import math
from dataclasses import dataclass

import numpy as np

from .photon_navigation import _clip_axes


def _side(x, z, x0, z0, x1, z1):
    """Signed front half-space scaled by the positive cell width."""
    return (z - z0) * (x1 - x0) - (x - x0) * (z1 - z0)


def profile_contains(x, y, z, knots, height, back, *, xp=np):
    """Half-open local point ownership, using the same facet as the ray test.

    Validation: general-profile-navigation
    """
    px, pz = xp.asarray(knots, dtype=float).T
    i = xp.clip(xp.searchsorted(px, x, side="right") - 1, 0, len(px) - 2)
    return (
        (x >= px[0])
        & (x < px[-1])
        & (y >= -height / 2)
        & (y < height / 2)
        & (z < back)
        & (_side(x, z, px[i], pz[i], px[i + 1], pz[i + 1]) >= 0)
    )


def profile_intervals(origins, directions, knots, height, back, *, xp=np, limits=None):
    """Clip N local rays against K profile cells, returning two N by K arrays.

    Lengths use one consistent unit. Each x band is half-open. Clip its
    bounding box first. The signed depth z - front(x) is affine along
    the chord, hence a sign change gives exactly one crossing by linear
    interpolation. A flat entrance reduces to ordinary box clipping.
    A shared x boundary is the same computed endpoint in both cells.
    Parallel rays on the entrance are inside. Non-hits return (0, 0).
    Validation: general-profile-navigation, periodic-profile-flights
    """
    x, z = xp.asarray(knots, dtype=float).T
    bounds = [
        (0, x[:-1], x[1:]),
        (1, -height / 2, height / 2),
        (2, xp.minimum(z[:-1], z[1:]), back),
    ]
    start, end = _clip_axes(origins, directions, bounds, len(x) - 1, xp=xp)

    if limits is not None:
        start = xp.maximum(start, limits[0])
        end = xp.minimum(end, limits[1])
        hit = end > start
        start, end = xp.where(hit, start, 0.0), xp.where(hit, end, 0.0)

    def depth(t):
        # Use the knot values themselves on either side of a shared seam.
        horizontal = origins[:, 0, None] + t * directions[:, 0, None]
        vertical = origins[:, 2, None] + t * directions[:, 2, None]
        horizontal = xp.clip(horizontal, x[:-1], x[1:])
        value = _side(horizontal, vertical, x[:-1], z[:-1], x[1:], z[1:])
        return xp.where(horizontal == x[1:], (vertical - z[1:]) * (x[1:] - x[:-1]), value)

    a, b = depth(start), depth(end)
    if limits is not None:
        # A ray launched exactly on a facet can lose the whole facet when
        # separately rounded slope and direction disagree by a few ulps.
        # Resolve only the angular tie, never expand a spatial interval.
        left = directions[:, 2, None] * (x[1:] - x[:-1])
        right = directions[:, 0, None] * (z[1:] - z[:-1])
        # For an exactly parallel ray, signed depth is constant. Evaluate
        # it before clipping x to the cell, even for a distant facet.
        initial = _side(origins[:, 0, None], origins[:, 2, None], x[:-1], z[:-1], x[1:], z[1:])
        a = xp.where(left == right, initial, a)
        b = xp.where(left == right, initial, b)
        parallel = xp.abs(left - right) <= 4 * np.finfo(float).eps * (xp.abs(left) + xp.abs(right))
        b = xp.where((start == 0) & (a == 0) & parallel, 0.0, b)
    change = (a < 0) != (b < 0)
    fraction = xp.where(change, a, 0.0) / xp.where(change, a - b, 1.0)
    cut = xp.where(b == 0, end, start + fraction * (end - start))
    lo = xp.where(a < 0, cut, start)
    hi = xp.where(b < 0, cut, end)
    hit = hi > lo
    return xp.where(hit, lo, 0.0), xp.where(hit, hi, 0.0)


def profile_visits(origins, directions, knots, height, back, *, xp=np, limits=None):
    """Pack ordered material visits on the selected array backend.

    A ray moves monotonically through x bands in one of two orders.
    Drop both endpoints of an exact internal join. Sorting the remaining
    starts and ends separately pairs the maximal intervals, with unused
    columns zero-filled. Validation: general-profile-navigation
    """
    lo, hi = profile_intervals(origins, directions, knots, height, back, xp=xp, limits=limits)
    forward = directions[:, 0, None] >= 0
    lo = xp.where(forward, lo, lo[:, ::-1])
    hi = xp.where(forward, hi, hi[:, ::-1])
    hit = hi > lo
    joins = hit[:, :-1] & hit[:, 1:] & (hi[:, :-1] == lo[:, 1:])
    starts, ends = hit.copy(), hit.copy()
    starts[:, 1:] &= ~joins
    ends[:, :-1] &= ~joins
    start = xp.sort(xp.where(starts, lo, xp.inf), axis=1)
    end = xp.sort(xp.where(ends, hi, xp.inf), axis=1)
    return xp.where(xp.isfinite(start), start, 0.0), xp.where(xp.isfinite(end), end, 0.0)


@dataclass(frozen=True, slots=True)
class PeriodicProfile:
    """One continuous repeating cell in sample-frame Å, with optional real sides.

    Knot x runs from zero to the pitch. Phase is the x coordinate of a
    cell origin, independent of the centered rectangular footprint.
    Validation: periodic-profile-flights
    """

    knots_ang: tuple[tuple[float, float], ...]
    back_ang: float
    phase_ang: float = 0.0
    width_ang: float | None = None
    height_ang: float | None = None

    def __post_init__(self):
        knots = np.asarray(self.knots_ang, dtype=float)
        if knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2 or not np.isfinite(knots).all():
            raise ValueError("expected finite (x, z) pairs for one period")
        x, z = knots.T
        if x[0] != 0 or not np.all(np.diff(x) > 0) or z[0] != z[-1]:
            raise ValueError("period must increase from x=0 and close at the same depth")
        if not math.isfinite(self.back_ang) or self.back_ang <= z.max():
            raise ValueError("back plane must lie beyond the profile")
        if not math.isfinite(self.phase_ang):
            raise ValueError("phase must be finite")
        if (self.width_ang is None) != (self.height_ang is None):
            raise ValueError("provide both footprint dimensions or neither")
        for size in (self.width_ang, self.height_ang):
            if size is not None and not (math.isfinite(size) and size > 0):
                raise ValueError("footprint dimensions must be finite and positive")
        object.__setattr__(self, "knots_ang", tuple((float(a), float(b)) for a, b in knots))

    @classmethod
    def from_case(cls, case):
        """Lower a resolved legacy blaze without an inspection window."""
        from ..groove import SlabGeometry, _blaze_cell_ang

        cell = _blaze_cell_ang(SlabGeometry.blaze_from_case(case))
        width, height = case.get("crystal_width_mm"), case.get("crystal_height_mm")
        return cls(
            cell,
            case["thickness_ang"],
            width_ang=None if width is None else width * 1e7,
            height_ang=None if height is None else height * 1e7,
        )

    def visits(self, origins, directions, distance_ang, *, xp=np):
        """Trace unit rays up to a finite flight budget, in Å.

        After folding x into [0,L), |dx| <= 1 bounds the reachable cells
        by ±ceil(distance/L). Clip physical sides in the original frame.
        The budget endpoint is a continuation point, never an inferred exit.
        A level cell gives a planar slab. Validation: periodic-profile-flights
        """
        if not math.isfinite(distance_ang) or distance_ang <= 0:
            raise ValueError("flight distance must be finite and positive")
        pitch = self.knots_ang[-1][0]
        count = math.ceil(distance_ang / pitch)
        # Dense reference scratch scales with rays times reachable facets.
        # Refuse oversize requests before allocating. Split rays or flight length.
        if (2 * count + 1) * (len(self.knots_ang) - 1) * max(1, len(origins)) > 2**22:
            raise ValueError("periodic batch too large, split rays or shorten the flight")
        cell = xp.asarray(self.knots_ang[:-1])
        offsets = xp.arange(-count, count + 1) * pitch
        x = (offsets[:, None] + cell[:, 0]).ravel()
        z = xp.tile(cell[:, 1], len(offsets))
        knots = xp.stack((xp.append(x, (count + 1) * pitch), xp.append(z, cell[0, 1])), axis=1)
        local = xp.asarray(origins, dtype=float).copy()
        local[:, 0] = (local[:, 0] - self.phase_ang) % pitch
        limits = (0.0, distance_ang)
        if self.width_ang is not None and self.height_ang is not None:
            bounds = [
                (0, -self.width_ang / 2, self.width_ang / 2),
                (1, -self.height_ang / 2, self.height_ang / 2),
            ]
            start, end = _clip_axes(origins, directions, bounds, 1, xp=xp)
            limits = (start, xp.minimum(end, distance_ang))
        return profile_visits(
            local, directions, knots, math.inf, self.back_ang, xp=xp, limits=limits
        )
