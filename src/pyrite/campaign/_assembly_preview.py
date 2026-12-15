"""CPU geometry probes. No material resolution, physics dispatch or sampling."""

import math
from collections.abc import Sequence

import numpy as np

from .._planar_geometry import PlanarPose
from ..montecarlo.transport.photon_navigation import PhotonCylinder, _clip_axes, _cylinder_intervals
from ..montecarlo.transport.profile_navigation import profile_contains, profile_visits
from ._assembly_csg import compile_solid
from .assembly import Assembly, Box, Cylinder, Placement, ProfileSlab, Quadric, RaySpan, Sphere


def _axes(pose: PlanarPose) -> np.ndarray:
    return np.asarray((pose.x_axis, pose.y_axis, pose.normal))


def _vector(values: Sequence[float], size: int | None = None) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("expected a nonempty finite coordinate vector in mm")
    if size is not None and vector.size != size:
        raise ValueError(f"expected {size} coordinates")
    return vector


def _cylinder_shift(item: Cylinder, p: np.ndarray, d: np.ndarray) -> float | None:
    """Return the same rebasing distance for chord and cap classification."""
    extents = (item.radius_mm, item.radius_mm, item.length_mm / 2)
    # Start just before the bounding box. Otherwise the radial discriminant
    # can lose r² when a thin wire is far from the probe origin (#2113).
    bounds = [(i, -half, half) for i, half in enumerate(extents)]
    near, far = _clip_axes(p[None, :], d[None, :], bounds, 1)
    if far[0, 0] <= near[0, 0]:
        return None
    return max(0.0, float(near[0, 0]) - item.radius_mm)


def _interval(part: Placement, origin: np.ndarray, direction: np.ndarray) -> tuple[float, float]:
    """Clip in local mm. The existing box and cylinder equations are scale invariant.

    For unit d and sphere-relative p, the ray projects to t = -p dot d.
    At radial distance h = |p + td| the half-chord is sqrt(r² - h²).
    A tangent contributes no length. Validation: general-csg-navigation
    """
    item = part.item
    p = origin - part.pose.center_mm
    if isinstance(item, Sphere):
        # Rotation cannot affect sphere ownership. Project onto the line first
        # so the chord uses r² - distance_to_line², independent of flight length.
        along = float(-p @ direction)
        radial = math.hypot(*(p + along * direction))
        if radial >= item.radius_mm:
            return 0.0, 0.0
        # Scale both lengths by a common power of two before squaring.
        radius, exponent = math.frexp(item.radius_mm)
        h = math.ldexp(radial, -exponent)
        half = math.ldexp(math.sqrt((radius - h) * (radius + h)), exponent)
        return max(0.0, along - half), along + half
    axes = _axes(part.pose)
    p = axes @ p
    d = axes @ direction
    shift = 0.0
    if isinstance(item, Box):
        bounds = [(i, -size / 2, size / 2) for i, size in enumerate(item.size_mm)]
        lo, hi = _clip_axes(p[None, :], d[None, :], bounds, 1)
    else:
        assert isinstance(item, Cylinder)
        shift = _cylinder_shift(item, p, d)
        if shift is None:
            return 0.0, 0.0
        p = p + shift * d
        radius, exponent = math.frexp(item.radius_mm)
        half = math.ldexp(item.length_mm, -exponent - 1)
        cylinder = PhotonCylinder((0.0, 0.0, 0.0), radius, half, ())
        with np.errstate(over="raise"):
            local = np.ldexp(p, -exponent)
        lo, hi = _cylinder_intervals(local[None, :], d[None, :], cylinder)
        lo, hi = np.ldexp(lo, exponent), np.ldexp(hi, exponent)
    return shift + float(lo[0, 0]), shift + float(hi[0, 0])


def _chords(part: Placement, origin: np.ndarray, unit: np.ndarray):
    if isinstance(part.item, Quadric):
        from ._quadric import chords

        axes = _axes(part.pose)
        yield from chords(part.item, axes @ (origin - part.pose.center_mm), axes @ unit)
    else:
        yield _interval(part, origin, unit)


def _visits(part: Placement, origin: np.ndarray, unit: np.ndarray):
    """Join touching x bands without emitting artificial material events.

    Validation: general-profile-navigation
    """
    item = part.item
    if not isinstance(item, ProfileSlab):
        yield from compile_solid(part).intervals(lambda leaf: _chords(leaf, origin, unit))
        return
    axes = _axes(part.pose)
    p, d = axes @ (origin - part.pose.center_mm), axes @ unit
    lo, hi = profile_visits(p[None, :], d[None, :], item.knots_mm, item.height_mm, item.back_mm)
    for a, b in zip(lo[0], hi[0], strict=True):
        if b > a:
            yield float(a), float(b)


def _ray(origin_mm: Sequence[float], direction: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    origin, unit = _vector(origin_mm, 3), _vector(direction, 3)
    if abs(math.hypot(*unit) - 1.0) > 1e-12:
        raise ValueError("direction must be a unit vector")
    unit = unit / math.hypot(*unit)
    return origin, unit


def trace(
    assembly: Assembly, origin_mm: Sequence[float], direction: Sequence[float]
) -> tuple[RaySpan, ...]:
    """Sweep tied endpoints as one event. Include vacuum before the last exit.

    Each occupied interval is half-open. Endpoints switch occupancy once
    per path, so touching cells exchange owners at a single event.
    Validation: general-csg-navigation
    """
    origin, unit = _ray(origin_mm, direction)
    events: dict[float, list[str]] = {}
    parts = assembly.occurrences()
    for path, part in parts.items():
        for lo, hi in _visits(part, origin, unit):
            events.setdefault(lo, []).append(path)
            events.setdefault(hi, []).append(path)
    result = []
    active: set[str] = set()
    previous = 0.0
    order = {key: i for i, key in enumerate(parts)}
    for distance, paths in sorted(events.items()):
        if distance > previous:
            result.append(
                RaySpan(
                    previous,
                    distance,
                    tuple((origin + previous * unit).tolist()),
                    tuple((origin + distance * unit).tolist()),
                    tuple(sorted(active, key=order.__getitem__)),
                )
            )
        active.symmetric_difference_update(paths)
        previous = distance
    return tuple(result)


def section(
    assembly: Assembly, plane: PlanarPose, x_mm: Sequence[float], y_mm: Sequence[float]
) -> np.ndarray:
    """Sample point membership, with lower-inclusive, upper-exclusive slabs.

    Apply inverse pose to plane samples and test each primitive directly.
    Curved surfaces use strict radial containment. Finite spacing can miss
    narrow features. Validation: general-csg-navigation, general-profile-navigation
    """
    x, y = _vector(x_mm), _vector(y_mm)
    labels = np.full((len(y), len(x)), -1, dtype=np.int64)

    def membership(part: Placement) -> np.ndarray:
        axes = _axes(part.pose)
        offset = axes @ (np.asarray(plane.center_mm) - part.pose.center_mm)
        u, v = axes @ plane.x_axis, axes @ plane.y_axis
        a, b, c = (offset[i] + u[i] * x[None, :] + v[i] * y[:, None] for i in range(3))
        item = part.item
        if isinstance(item, (Box, Quadric)):
            hit = np.ones(labels.shape, dtype=bool)
            for coordinate, size in zip((a, b, c), item.size_mm, strict=True):
                hit &= (coordinate >= -size / 2) & (coordinate < size / 2)
            if isinstance(item, Quadric):
                from ._quadric import contains

                hit[hit] = contains(item, a[hit], b[hit], c[hit])
        elif isinstance(item, ProfileSlab):
            hit = profile_contains(a, b, c, item.knots_mm, item.height_mm, item.back_mm)
        elif isinstance(item, Cylinder):
            hit = (
                (np.hypot(a, b) < item.radius_mm)
                & (c >= -item.length_mm / 2)
                & (c < item.length_mm / 2)
            )
        else:
            assert isinstance(item, Sphere)
            hit = np.hypot(np.hypot(a, b), c) < item.radius_mm
        return hit

    for index, part in enumerate(assembly.occurrences().values()):
        program = compile_solid(part)
        hit = program.evaluate(membership(leaf) for leaf in program.leaves)
        labels[hit] = np.where(labels[hit] == -1, index, -2)
    return labels
