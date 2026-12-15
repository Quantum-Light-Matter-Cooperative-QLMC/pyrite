"""Bounded implicit CPU probes. Validation: bounded-quadric-navigation."""

import math
from fractions import Fraction

import numpy as np

from .assembly import Quadric


def _value(coefficients, x, y, z):
    a, b, c, xy, xz, yz, u, v, w, k = coefficients
    return x * (a * x + xy * y + xz * z + u) + y * (b * y + yz * z + v) + z * (c * z + w) + k


def _gradient(coefficients, x, y, z):
    a, b, c, xy, xz, yz, u, v, w, _ = coefficients
    return (
        2 * a * x + xy * y + xz * z + u,
        2 * b * y + xy * x + yz * z + v,
        2 * c * z + xz * x + yz * y + w,
    )


def contains(shape: Quadric, x, y, z):
    """Evaluate section samples inside the clip box. Validation: bounded-quadric-navigation."""
    # At most ten rounded operations along a term's path. Bound their
    # accumulated error by 16 eps times the sum of absolute terms.
    with np.errstate(all="ignore"):
        f = _value(shape.coefficients, x, y, z)
        magnitude = _value(tuple(map(abs, shape.coefficients)), abs(x), abs(y), abs(z))
        floor = np.finfo(float).tiny * (1 + abs(x) + abs(y) + abs(z))
        uncertain = ~(abs(f) > 16 * np.finfo(float).eps * magnitude + floor)
    result = f <= 0 if shape.include_surface else f < 0
    coeff = tuple(Fraction(value) for value in shape.coefficients)
    for i in np.flatnonzero(uncertain):
        exact = _value(coeff, Fraction(x[i]), Fraction(y[i]), Fraction(z[i]))
        result[i] = exact <= 0 if shape.include_surface else exact < 0
    return result


def _polynomial(shape, p, d):
    # Keep exact signs for the binary64 local ray, including distant tangencies.
    coeff = tuple(Fraction(value) for value in shape.coefficients)
    point = tuple(Fraction(value) for value in p)
    direction = tuple(Fraction(value) for value in d)
    a = _value((*coeff[:6], 0, 0, 0, 0), *direction)
    b = sum(g * s for g, s in zip(_gradient(coeff, *point), direction, strict=True))
    return a, b, _value(coeff, *point)


def _intervals(a, b, c, inclusive):
    """Solve a t² + b t + c < 0 on the line. Validation: bounded-quadric-navigation.

    For a double root the sign on both open sides is the sign of a.
    Only a ray lying on the surface for its entire length needs the equality rule.
    """
    if not a:
        if not b:
            if c < 0 or (not c and inclusive):
                yield -math.inf, math.inf
            return
        root = -c / b
        yield (-math.inf, root) if b > 0 else (root, math.inf)
        return

    # Clear dyadic denominators before forming the discriminant. Evaluate
    # the larger-magnitude root without cancellation and use the product
    # of the roots for the other. Keep guard digits until clipping.
    scale = max(a.denominator, b.denominator, c.denominator)
    A, B, C = (int(v * scale) for v in (a, b, c))
    disc = B * B - 4 * A * C
    if disc <= 0:
        if A < 0:
            yield -math.inf, math.inf
        return
    # 128 fractional bits beyond the integer square root. Perfect squares
    # stay exact, including roots shared with a rational clipping plane.
    radical = Fraction(math.isqrt(disc << 256), 1 << 128)
    q = -(B + (radical if B >= 0 else -radical)) / 2
    low, high = sorted((q / A, C / q))
    if A > 0:
        yield low, high
    else:
        yield -math.inf, low
        yield high, math.inf


def plane_distance(bound, coordinate, direction):
    """Evaluate the clipping ratio before rounding either difference or quotient."""
    return (Fraction(bound) - Fraction(coordinate)) / Fraction(direction)


def _clip(size, p, d):
    start, end = Fraction(0), math.inf
    for side, x, v in zip(size, p, d, strict=True):
        half = side / 2
        if v == 0:
            if not -half <= x < half:
                return 0, 0
            continue
        a, b = plane_distance(-half, x, v), plane_distance(half, x, v)
        start, end = max(start, min(a, b)), min(end, max(a, b))
    return start, end


def chords(shape: Quadric, p, d):
    """Intersect a local unit ray with a bounded polynomial in mm.

    For F(x)=xᵀQx+uᵀx+k use F(p+td)=F(p)+t∇F(p)·d+t²dᵀQd.
    A plane gives at most one chord. Validation: bounded-quadric-navigation
    """
    if not np.isfinite([p, d]).all():
        raise ValueError("unrepresentable local quadric ray")
    start, end = _clip(shape.size_mm, p, d)
    if start >= end:
        return
    previous = None
    for lo, hi in _intervals(*_polynomial(shape, p, d), shape.include_surface):
        lo, hi = max(start, lo), min(end, hi)
        if hi > lo:
            left, right = float(lo), float(hi)
            if left == right or left == previous:
                raise ValueError("unresolved quadric distances, move the origin closer")
            yield left, right
            previous = right


def normal_at(shape: Quadric, p, d, distance):
    """Orient ∇F toward travel, reducing to a constant for a plane.

    Reject a root whose distance rounding can change the gradient appreciably.
    Validation: bounded-quadric-navigation
    """
    coeff = tuple(Fraction(value) for value in shape.coefficients)
    step = tuple(Fraction(value) for value in d)
    point = [Fraction(x) + Fraction(distance) * s for x, s in zip(p, step, strict=True)]
    gradient = _gradient(coeff, *point)
    scale = max(map(abs, gradient))
    change = _gradient((*coeff[:6], 0, 0, 0, 0), *step)
    if not scale or max(map(abs, change)) * Fraction(math.ulp(distance)) > scale * Fraction(1e-12):
        raise ValueError("unresolved quadric normal, move the origin closer")
    vector = np.array([float(g / scale) for g in gradient])
    dot = float(vector @ d)
    if dot == 0:
        raise ValueError("unresolved tangent normal")
    return vector * (math.copysign(1.0, dot) / math.hypot(*vector))
