"""Integrals of a projected two-dimensional source over a clear rectangle."""

from __future__ import annotations

from itertools import combinations
from math import exp, pi, sqrt

import numpy as np
from scipy.special import ndtr


def _mass(lo: float, hi: float, gaussian: bool) -> float:
    if hi <= lo:
        return 0.0
    if not gaussian:
        return max(0.0, min(hi, 1.0) - max(lo, -1.0)) / 2
    # Subtract survival probabilities in the upper tail.
    if lo > 0:
        return float(ndtr(-lo) - ndtr(-hi))
    return float(ndtr(hi) - ndtr(lo))


def rectangle_probability(matrix, limits, fwhm_mm, uniform_size_mm):
    """P(M u <= limits) for the four sides and upstream face at one depth.

    Aligned slits use the product of one-dimensional CDF differences.
    A rotated rectangle cuts the original independent axes into intervals
    with piecewise linear boundaries. Integrate these intervals conditional
    on the first coordinate to preserve the correlation after projection.

    Validation: slit-finite-source-kernel
    """
    if fwhm_mm is None and uniform_size_mm is None:
        return float(np.all(limits >= 0))
    gaussian = fwhm_mm is not None
    scale = np.array(fwhm_mm) / sqrt(8 * np.log(2)) if gaussian else np.array(uniform_size_mm) / 2
    # Linear inequalities in standardized (u,v). Omit only Gaussian
    # tails beyond 12 sigma (less than 8e-33 total probability).
    limit = 12.0 if gaussian else 1.0
    left, right = -limit, limit
    lower, upper = [(0.0, left)], [(0.0, right)]
    for (a, b), h in zip(matrix * scale, limits, strict=True):
        if abs(b) <= 8 * np.finfo(float).eps * abs(a):
            if a > 0:
                right = min(right, h / a)
            elif a < 0:
                left = max(left, h / a)
            elif h < 0:
                return 0.0
        else:
            (upper if b > 0 else lower).append((-a / b, h / b))
    if left >= right:
        return 0.0

    def conditional(u):
        lo = max(m * u + b for m, b in lower)
        hi = min(m * u + b for m, b in upper)
        return _mass(lo, hi, gaussian)

    edges = lower + upper
    if all(m == 0 for m, _ in edges):
        return _mass(left, right, gaussian) * conditional(0)
    # Include every crossing so adaptive integration cannot skip a narrow
    # supported interval. Uniform density gives linear pieces exactly.
    points = sorted(
        {
            (d - b) / (a - c)
            for (a, b), (c, d) in combinations(edges, 2)
            if a != c and left < (d - b) / (a - c) < right
        }
    )
    if not gaussian:
        xs = [left, *points, right]
        return sum(
            (b - a) * conditional((a + b) / 2) / 2 for a, b in zip(xs[:-1], xs[1:], strict=True)
        )

    from scipy.integrate import quad

    integral, _ = quad(
        lambda u: exp(-u * u / 2) * conditional(u) / sqrt(2 * pi),
        left,
        right,
        points=points,
        epsabs=1e-13,
        epsrel=1e-11,
    )
    return float(np.clip(integral, 0, 1))
