"""CPU geometry probes. No material resolution, physics dispatch or sampling."""

import math
from collections.abc import Sequence

import numpy as np

from .._planar_geometry import PlanarPose
from ..montecarlo.transport._boolean import _axes, primitive_chords
from ..montecarlo.transport._quadric import contains as quadric_contains
from ..montecarlo.transport.profile_navigation import profile_contains, profile_visits
from ._assembly_csg import compile_solid, primitive_kind
from .assembly import (
    Assembly,
    Box,
    Cylinder,
    Placement,
    ProfileSlab,
    Quadric,
    RaySpan,
    Sphere,
    TriangleShell,
)


def _vector(values: Sequence[float], size: int | None = None) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("expected a nonempty finite coordinate vector in mm")
    if size is not None and vector.size != size:
        raise ValueError(f"expected {size} coordinates")
    return vector


def _chords(part: Placement, origin: np.ndarray, unit: np.ndarray):
    yield from primitive_chords(primitive_kind(part.item), part.item, part.pose, origin, unit)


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
                hit[hit] = quadric_contains(item, a[hit], b[hit], c[hit])
        elif isinstance(item, TriangleShell):
            hit = np.zeros(labels.shape, dtype=bool)
            for i, j in np.ndindex(labels.shape):
                point = (
                    np.asarray(plane.center_mm)
                    + x[j] * np.asarray(plane.x_axis)
                    + y[i] * np.asarray(plane.y_axis)
                )
                first = next(_chords(part, point, np.array([1.0, 0.0, 0.0])), None)
                hit[i, j] = first is not None and first[0] == 0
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
