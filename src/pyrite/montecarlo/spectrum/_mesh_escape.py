"""CPU one-sided escape through embedded, oriented triangle shells."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise, permutations

import numpy as np

from ..transport._mesh_predicates import _cross, _dot, _sub, _vector


def _exact(x):
    return Fraction(*x.as_integer_ratio())


def _extended(x):
    return np.longdouble(x.numerator) / np.longdouble(x.denominator)


def _positive(pairs):
    """Intersect affine nonnegative bands on the unit source interval.

    ADR-0025. A sign switch at a/(a-b) bounds one end. A persistent
    zero leaves the interval intact. Validation: segment-escape-average
    """
    lo, hi = Fraction(0), Fraction(1)
    for a, b in pairs:
        if max(a, b) < 0:
            return None
        if a < 0:
            lo = max(lo, a / (a - b))
        elif b < 0:
            hi = min(hi, a / (a - b))
    return (lo, hi) if hi > lo else None


def _shadow(face, points, ray):
    """Forward triangle projection using ADR-0025 signed volumes.

    Each projected edge and the signed depth are affine in source
    fraction. A parallel face gives no transverse crossing.
    Validation: segment-escape-average, general-mesh-navigation
    """
    a, b, c = face
    n = _cross(_sub(b, a), _sub(c, a))
    det = _dot(n, ray)
    offsets = tuple(_sub(a, p) for p in points)
    depth = tuple(_dot(n, u) for u in offsets)
    if not det:
        if not any(depth):
            sides = [tuple(_dot(n, _cross(ray, _sub(q, p))) for p in points) for q in face]
            if any(_positive((x, tuple(-s for s in y))) for x, y in permutations(sides, 2)):
                raise ValueError("coplanar mesh escape is ambiguous")
        return None
    sign = 1 if det > 0 else -1
    edges = [
        tuple(sign * _dot(ray, _cross(_sub(u, p), _sub(v, p))) for p in points)
        for u, v in pairwise((a, b, c, a))
    ]
    distances = tuple(t / det for t in depth)
    band = _positive([*edges, distances])
    if not band:
        return None
    if not any(distances):
        raise ValueError("source flight lies on a mesh face")
    scale = max(n, key=abs)
    return band, distances, sign, tuple(_extended(x / scale) for x in n)


@dataclass(frozen=True)
class MeshProjection:
    """Open-piece signed distances and face families in Å."""

    rows: list
    coordinates: dict

    def pieces(self, edges):
        """PENELOPE §1.4 and Zhai SI Eqs. 7–9.

        Sum exit distances minus entries. A source inside a single
        convex shell has just one forward exit. At a triangulation
        seam count coincident copies of the same plane once.
        Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
        """
        for lo, hi in pairwise(edges):
            active = {}
            for (a, b), pair, sign, normal in self.rows:
                if a >= hi or b <= lo:
                    continue
                if active.setdefault(pair, (sign, normal)) != (sign, normal):
                    raise ValueError("ambiguous mesh crossing normal")
            faces = Counter()
            first = last = Fraction(0)
            for (x, y), (sign, normal) in active.items():
                first += sign * x
                last += sign * y
                faces[normal] += sign
            left = self.coordinates.get(lo, _exact(lo))
            right = self.coordinates.get(hi, _exact(hi))
            slope = last - first
            yield faces, _extended(first + left * slope), _extended(first + right * slope)


def project_mesh(shell, endpoints, ray, cuts):
    """Project reviewed local mm vertices into assembly Å before clipping.

    ADR-0025. A rigid transform preserves distances. Shared vertices
    use the same exact coordinates. Validation: segment-escape-average
    """
    rotation = [_vector(row) for row in shell.pose]
    offset = _vector(shell.pose[:, 3])
    points = tuple(tuple(map(_exact, p)) for p in endpoints)
    unit = tuple(map(_exact, ray))
    vertices = {}

    def place(q):
        key = tuple(q)
        if key not in vertices:
            v = _vector(q)
            vertices[key] = tuple(
                (_dot(r, v) + t) * 10**7 for r, t in zip(rotation, offset, strict=True)
            )
        return vertices[key]

    rows = []
    converted = {}
    for triangle in shell.triangles:
        shadow = _shadow(tuple(map(place, triangle)), points, unit)
        if shadow is None:
            continue
        band, pair, sign, normal = shadow
        limits = tuple(map(_extended, band))
        for t, x in zip(limits, band, strict=True):
            if converted.setdefault(t, x) != x or (t in (0, 1) and x != int(t)):
                raise ValueError("unresolved projected mesh edge")
            cuts.add(t)
        rows.append((limits, pair, sign, normal))
    return MeshProjection(rows, converted)
