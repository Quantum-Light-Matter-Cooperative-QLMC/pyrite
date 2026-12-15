"""Forward ray intervals in extruded piecewise linear profiles."""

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


def profile_intervals(origins, directions, knots, height, back, *, xp=np):
    """Clip N local rays against K profile cells, returning two N by K arrays.

    Lengths use one consistent unit. Each x band is half-open. Clip its
    bounding box first. The signed depth z - front(x) is affine along
    the chord, hence a sign change gives exactly one crossing by linear
    interpolation. A flat entrance reduces to ordinary box clipping.
    A shared x boundary is the same computed endpoint in both cells.
    Parallel rays on the entrance are inside. Non-hits return (0, 0).
    Validation: general-profile-navigation
    """
    x, z = xp.asarray(knots, dtype=float).T
    bounds = [
        (0, x[:-1], x[1:]),
        (1, -height / 2, height / 2),
        (2, xp.minimum(z[:-1], z[1:]), back),
    ]
    start, end = _clip_axes(origins, directions, bounds, len(x) - 1, xp=xp)

    def depth(t):
        # Use the knot values themselves on either side of a shared seam.
        horizontal = origins[:, 0, None] + t * directions[:, 0, None]
        vertical = origins[:, 2, None] + t * directions[:, 2, None]
        horizontal = xp.clip(horizontal, x[:-1], x[1:])
        value = _side(horizontal, vertical, x[:-1], z[:-1], x[1:], z[1:])
        return xp.where(horizontal == x[1:], (vertical - z[1:]) * (x[1:] - x[:-1]), value)

    a, b = depth(start), depth(end)
    change = (a < 0) != (b < 0)
    fraction = xp.where(change, a, 0.0) / xp.where(change, a - b, 1.0)
    cut = xp.where(b == 0, end, start + fraction * (end - start))
    lo = xp.where(a < 0, cut, start)
    hi = xp.where(b < 0, cut, end)
    hit = hi > lo
    return xp.where(hit, lo, 0.0), xp.where(hit, hi, 0.0)


def profile_visits(origins, directions, knots, height, back, *, xp=np):
    """Pack ordered material visits on the selected array backend.

    A ray moves monotonically through x bands in one of two orders.
    Drop both endpoints of an exact internal join. Sorting the remaining
    starts and ends separately pairs the maximal intervals, with unused
    columns zero-filled. Validation: general-profile-navigation
    """
    lo, hi = profile_intervals(origins, directions, knots, height, back, xp=xp)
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
