"""Exact signed-volume navigation shared by inspection and saved filter flights."""

from fractions import Fraction
from math import lcm

type _Triple[T] = tuple[T, T, T]
type Vector = _Triple[Fraction]


def _vector(row) -> Vector:
    return Fraction(float(row[0])), Fraction(float(row[1])), Fraction(float(row[2]))


def _sub[T: (int, Fraction)](a: _Triple[T], b: _Triple[T]) -> _Triple[T]:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _dot[T: (int, Fraction)](a: _Triple[T], b: _Triple[T]) -> T:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross[T: (int, Fraction)](a: _Triple[T], b: _Triple[T]) -> _Triple[T]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _intersection[T: (int, Fraction)](
    a: _Triple[T], b: _Triple[T], c: _Triple[T], o: _Triple[T], d: _Triple[T]
):
    """Intersect the whole line using exact signed volumes.

    For n=(b-a)×(c-a), t=n·(a-o)/(n·d). The three edge determinants
    have a common weak sign precisely inside the closed triangle.
    A transverse hit on a diagonal has one zero edge determinant.
    A parallel line outside the plane misses. See the signed-volume
    derivation in beam-transport/general-mesh-navigation.md.
    Validation: general-mesh-navigation
    """
    n = _cross(_sub(b, a), _sub(c, a))
    det = _dot(n, d)
    u, v, w = _sub(a, o), _sub(b, o), _sub(c, o)
    if not det:
        if not _dot(n, u):
            # A coplanar line meets the triangle iff its vertices straddle it.
            sides = [_dot(n, _cross(d, q)) for q in (u, v, w)]
            if min(sides) <= 0 <= max(sides):
                raise ValueError("coplanar mesh contact: change probe direction")
        return None
    edges = (_dot(d, _cross(u, v)), _dot(d, _cross(v, w)), _dot(d, _cross(w, u)))
    if min(edges) < 0 < max(edges):
        return None
    return Fraction(_dot(n, u), det), det < 0


def _placed_faces(triangles, pose):
    rows = [_vector(row) for row in pose]
    offset = _vector([row[3] for row in pose])
    vertices = {}

    def place(point):
        key = tuple(point)
        if key not in vertices:
            p = _vector(point)
            vertices[key] = tuple(_dot(row, p) + x for row, x in zip(rows, offset, strict=True))
        return vertices[key]

    for triangle in triangles:
        yield tuple(map(place, triangle))


def _chords(triangles, pose, origin: Vector, direction: Vector):
    yield from _ordered_chords(_placed_faces(triangles, pose), origin, direction)


def _scaled(point, scale):
    return tuple(x.numerator * (scale // x.denominator) for x in point)


def prepare_mesh(triangles, pose):
    """Place shared vertices exactly once, retaining triangle order and winding."""
    indices = {}
    faces = tuple(
        tuple(indices.setdefault(p, len(indices)) for p in face)
        for face in _placed_faces(triangles, pose)
    )
    # All coordinates are dyadic, including products and sums of the pose entries.
    scale = max(x.denominator for point in indices for x in point)
    return tuple(_scaled(p, scale) for p in indices), faces, scale


def prepared_chords(mesh, position, direction):
    """Clear denominators before testing exact signed volumes.

    Multiplying all coordinates and the direction by S multiplies both
    determinants by S³. Signs, exact ties and the distance ratio are unchanged.
    Python integers avoid overflow even for subnormal ray components.
    Validation: general-mesh-navigation, assembly-photon-flights
    """
    vertices, faces, scale = mesh
    p, d = _vector(position), _vector(direction)
    common = lcm(scale, *(x.denominator for x in (*p, *d)))
    factor = common // scale
    if factor != 1:
        vertices = [(x * factor, y * factor, z * factor) for x, y, z in vertices]
    triangles = ((vertices[a], vertices[b], vertices[c]) for a, b, c in faces)
    yield from _ordered_chords(triangles, _scaled(p, common), _scaled(d, common))


def _ordered_chords(triangles, origin, direction):
    """Group exact face ties and require alternating outward crossings.

    On an oriented closed shell, n·d < 0 enters and n·d > 0 exits.
    Starting inside clips the first surviving pair at zero (ADR-0025).
    Validation: general-mesh-navigation
    """
    hits = {}
    for a, b, c in triangles:
        hit = _intersection(a, b, c, origin, direction)
        if hit is None:
            continue
        distance, entering = hit
        if hits.setdefault(distance, entering) != entering:
            raise ValueError("ambiguous mesh edge or vertex: change probe direction")
    start = None
    for distance, entering in sorted(hits.items()):
        if entering != (start is None):
            raise ValueError("mesh crossings do not alternate: check winding and intersections")
        if entering:
            start = distance
        else:
            assert start is not None
            if distance > 0:
                yield max(Fraction(0), start), distance
            start = None
    if start is not None:
        raise ValueError("unpaired mesh entry")


def shell_chords(triangles, pose, origin, direction):
    """Transform vertices once per ray with the stored rigid pose in mm.

    ADR-0025. A unit ray retains its distance parameter in the lab.
    An identity pose recovers the original shell. Reject an unresolved gap.
    Validation: general-mesh-navigation, assembly-photon-flights
    """
    matrix = tuple(zip(pose.x_axis, pose.y_axis, pose.normal, pose.center_mm, strict=True))
    last = -1.0
    for a, b in _chords(triangles, matrix, _vector(origin), _vector(direction)):
        lo, hi = float(a), float(b)
        if not last < lo < hi or (a > 0 and lo == 0):
            raise ValueError("unresolved triangle shell chord or gap")
        yield lo, hi
        last = hi
