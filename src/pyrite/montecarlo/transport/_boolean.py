"""Bounded Boolean visits through placed analytic primitives on CPU."""

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..._planar_geometry import PlanarPose
from .photon_navigation import (
    PhotonCylinder,
    _BooleanRegion,
    _clip_axes,
    _cylinder_intervals,
    _cylinder_local,
)


def _axes(pose: PlanarPose) -> np.ndarray:
    return np.asarray((pose.x_axis, pose.y_axis, pose.normal))


_UNION, _INTERSECTION, _DIFFERENCE = -1, -2, -3


@dataclass(frozen=True, slots=True)
class Program[Leaf]:
    """Postfix expression. Nonnegative instructions index placed primitives."""

    leaves: tuple[Leaf, ...]
    code: tuple[int, ...]

    def evaluate(self, membership: Iterator[bool | np.ndarray]):
        """Point or raster membership, evaluating the same bounded set expression.

        Set indicators use OR, AND and left AND NOT right. Equal operands
        give an empty difference. Validation: general-csg-navigation
        """
        stack: list[bool | np.ndarray] = []
        for op in self.code:
            if op >= 0:
                stack.append(next(membership))
                continue
            right, left = stack.pop(), stack.pop()
            if op == _UNION:
                stack.append(left | right)
            elif op == _INTERSECTION:
                stack.append(left & right)
            else:
                # A minus B = A intersect (A symmetric difference B).
                stack.append(left & (left ^ right))
        return stack[0]

    def events(
        self, clip: Callable[[Leaf], Iterable[tuple[float, float]]]
    ) -> dict[float, list[int]]:
        """Group simultaneous changes by exact forward distance in mm.

        ADR-0025 uses half-open forward intervals. Each finite chord
        contributes two endpoints when hi > lo, none for a tangent.
        Validation: general-csg-boundaries
        """
        events: dict[float, list[int]] = {}
        for i, leaf in enumerate(self.leaves):
            for lo, hi in clip(leaf):
                if not np.isfinite([lo, hi]).all():
                    raise ValueError("CSG requires representable crossing distances")
                if hi > lo:
                    events.setdefault(lo, []).append(i)
                    events.setdefault(hi, []).append(i)
        return events

    def intervals(
        self, clip: Callable[[Leaf], Iterable[tuple[float, float]]]
    ) -> Iterator[tuple[float, float]]:
        """Emit each maximal forward material span, in order, in mm.

        A primitive contributes [lo, hi). All changes at an identical endpoint
        are simultaneous. Only a change of final membership creates a boundary.
        A clipped quadric has at most four endpoints, hence at most 256 analytic events.
        A stored triangle shell can contribute more crossings.
        Validation: general-csg-navigation
        """
        events = self.events(clip)
        active = [False] * len(self.leaves)
        start = None
        for distance, changes in sorted(events.items()):
            for index in changes:
                active[index] = not active[index]
            inside = self.evaluate(iter(active))
            if inside and start is None:
                start = distance
            elif not inside and start is not None:
                yield start, distance
                start = None


def _cylinder_shift(item, p: np.ndarray, d: np.ndarray) -> float | None:
    """Return the same rebasing distance for chord and cap classification."""
    extents = (item.radius_mm, item.radius_mm, item.length_mm / 2)
    # Start just before the bounding box. Otherwise the radial discriminant
    # can lose r² when a thin wire is far from the probe origin (#2113).
    bounds = [(i, -half, half) for i, half in enumerate(extents)]
    near, far = _clip_axes(p[None, :], d[None, :], bounds, 1)
    if far[0, 0] <= near[0, 0]:
        return None
    return max(0.0, float(near[0, 0]) - item.radius_mm)


def _local_ray(shape, axes, offset, direction):
    if shape == "cylinder":
        return _cylinder_local(axes, offset), _cylinder_local(axes, direction)
    return axes @ offset, axes @ direction


def _interval(kind, item, pose, origin: np.ndarray, direction: np.ndarray) -> tuple[float, float]:
    """Clip in local mm. The existing box and cylinder equations are scale invariant.

    For unit d and sphere-relative p, the ray projects to t = -p dot d.
    At radial distance h = |p + td| the half-chord is sqrt(r² - h²).
    A tangent contributes no length. Validation: general-csg-navigation
    """
    p = origin - pose.center_mm
    if kind == "sphere":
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
    axes = _axes(pose)
    p, d = _local_ray(kind, axes, p, direction)
    shift = 0.0
    if kind == "box":
        bounds = [(i, -size / 2, size / 2) for i, size in enumerate(item.size_mm)]
        lo, hi = _clip_axes(p[None, :], d[None, :], bounds, 1)
    else:
        assert kind == "cylinder"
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


def primitive_chords(kind, item, pose, origin, unit):
    if kind == "triangleshell":
        from ._mesh_predicates import shell_chords

        yield from shell_chords(item.triangles_mm, pose, origin, unit)
    elif kind == "quadric":
        from ._quadric import chords

        axes = _axes(pose)
        yield from chords(item, axes @ (origin - pose.center_mm), axes @ unit)
    else:
        yield _interval(kind, item, pose, origin, unit)


def boolean_filter_region(box, solid):
    """Restore ordered visits from a data-only lab-frame clipping program.

    For sample row vectors, the lab ray is p @ R.T + t (d @ R.T);
    rotating the ray preserves the distances in mm. The saved sample-frame
    envelope has lab-aligned faces, so its axes are the rows of R.
    Validation: assembly-photon-flights
    """
    if solid.get("schema") != "pyrite.boolean-filter.v1":
        raise ValueError("unsupported Boolean filter clipping program")
    rows, code = solid["leaves"], tuple(solid["code"])
    _check_program(code, len(rows))
    leaves = []
    for primitive in rows:
        kind = primitive["kind"]
        if kind not in ("box", "cylinder", "sphere", "quadric", "triangleshell"):
            raise ValueError("unsupported Boolean filter primitive")
        pose = _stored_pose(**primitive["pose"])
        leaves.append((kind, SimpleNamespace(**primitive["shape"]), pose))
    program = Program(tuple(leaves), code)
    to_lab = np.asarray(box.axes).T

    def visits(p, d):
        origin, direction = p @ to_lab, d @ to_lab
        return program.intervals(lambda leaf: primitive_chords(*leaf, origin, direction))

    return _BooleanRegion(
        box.center_ang, box.axes, box.half_extent_ang, box.composition, solid, visits
    )


def _stored_pose(center_mm, normal, x_axis):
    """Validate a stored rigid frame without renormalizing the original axes."""
    pose = PlanarPose(center_mm, normal=normal, x_axis=x_axis)
    if not np.allclose([normal, x_axis], [pose.normal, pose.x_axis], rtol=0, atol=1e-14):
        raise ValueError("expected a rigid Boolean filter frame")
    object.__setattr__(pose, "normal", tuple(normal))
    object.__setattr__(pose, "x_axis", tuple(x_axis))
    return pose


def _check_program(code, leaves):
    """Require one left-to-right postfix use of each bounded primitive."""
    if not 1 <= leaves <= 64 or len(code) != 2 * leaves - 1:
        raise ValueError("invalid Boolean filter program size")
    depth = next_leaf = 0
    for op in code:
        if type(op) is not int:
            raise ValueError("invalid Boolean filter instruction")
        if op == next_leaf:
            depth += 1
            next_leaf += 1
        elif op in (_UNION, _INTERSECTION, _DIFFERENCE) and depth >= 2:
            depth -= 1
        else:
            raise ValueError("invalid Boolean filter instruction")
    if depth != 1 or next_leaf != leaves:
        raise ValueError("incomplete Boolean filter program")
