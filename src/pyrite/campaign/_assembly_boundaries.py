"""Directional adjacency for CPU inspection. Validation: general-csg-boundaries."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from ..montecarlo.transport._boolean import _axes, _cylinder_shift, _local_ray
from ..montecarlo.transport._quadric import normal_at, plane_distance
from ._assembly_csg import _INTERSECTION, _UNION, Program, compile_solid, primitive_kind
from ._assembly_preview import _chords, _ray
from .assembly import (
    Assembly,
    Box,
    Cylinder,
    Placement,
    ProfileSlab,
    Quadric,
    RayCrossing,
    Sphere,
    TriangleShell,
)


def _witness(program: Program, states: list[int]) -> tuple[int, int]:
    """Propagate the before and after membership bits and a changing leaf.

    Bits 1 and 2 represent the open spans immediately before and after
    the endpoint. A changing parent must have a changing child. Prefer
    the left one on ties, ignoring changes hidden inside a constant child.
    Validation: general-csg-boundaries
    """
    stack: list[tuple[int, int]] = []
    for op in program.code:
        if op >= 0:
            stack.append((states[op], op))
            continue
        right, j = stack.pop()
        left, i = stack.pop()
        if op == _UNION:
            result = left | right
        elif op == _INTERSECTION:
            result = left & right
        else:
            result = left & ~right
        stack.append((result, i if left in (1, 2) else j))
    return stack[0]


def _plane_face(shape, axes, p, d, bounds, shift, distance, entering):
    """Use the leaf's clipping arithmetic and canonical plane order at rims."""
    for axis, half in bounds:
        if d[axis] == 0:
            continue
        positive = (d[axis] < 0) == entering
        bound = half if positive else -half
        if isinstance(shape, Quadric):
            try:
                root = float(plane_distance(bound, p[axis], d[axis]))
            except OverflowError:
                # A nearly parallel plane cannot own this finite endpoint.
                continue
        else:
            root = (bound - p[axis]) / d[axis]
        if shift + root == distance:
            name = ("+" if positive else "-") + "xyz"[axis]
            return name, axes[axis] if d[axis] > 0 else -axes[axis]
    return None


def _face(leaf: Placement, origin: np.ndarray, unit: np.ndarray, distance: float, entering: bool):
    """Resolve a local plane or radial quadric at a known chord endpoint.

    In local coordinates q, a plane has normal ±e_i and a radial surface
    has gradient 2Pq, P projecting onto xy (cylinder) or xyz (sphere).
    Reuse the clipping frame to avoid subtracting two distant lab points.
    Validation: general-csg-boundaries
    """
    shape = leaf.item
    if isinstance(shape, TriangleShell):
        raise ValueError(
            "triangle shell normals unavailable; use Assembly.trace for material spans"
        )
    axes = np.eye(3) if isinstance(shape, Sphere) else _axes(leaf.pose)
    p, d = _local_ray(primitive_kind(shape), axes, origin - leaf.pose.center_mm, unit)
    shift = 0.0
    if isinstance(shape, (Box, Quadric)):
        bounds = enumerate(np.asarray(shape.size_mm) / 2)
    elif isinstance(shape, Cylinder):
        shift = _cylinder_shift(shape, p, d)
        assert shift is not None
        p = p + shift * d
        bounds = iter(((2, shape.length_mm / 2),))
    else:
        assert isinstance(shape, Sphere)
        bounds = iter(())
    face = _plane_face(shape, axes, p, d, bounds, shift, distance, entering)
    if face is not None:
        return face
    if isinstance(shape, Box):
        raise ValueError("unresolved box face")
    q = p + (distance - shift) * d
    if isinstance(shape, Quadric):
        return "quadric", normal_at(shape, p, d, distance) @ axes
    if isinstance(shape, Cylinder):
        q[2] = 0
    length = math.hypot(*q)
    if not length or not math.isclose(length, shape.radius_mm, rel_tol=1e-12):
        raise ValueError("unresolved radial normal, move the origin closer")
    normal = axes.T @ (q / length)
    dot = float(normal @ unit)
    if not math.isfinite(dot) or dot == 0:
        raise ValueError("unresolved tangent normal")
    return ("sphere" if isinstance(shape, Sphere) else "side"), normal if dot > 0 else -normal


def _changes(part: Placement, origin: np.ndarray, unit: np.ndarray):
    if isinstance(part.item, ProfileSlab):
        raise ValueError("ProfileSlab crossings are unsupported, use trace()")
    program = compile_solid(part)
    events = program.events(lambda leaf: _chords(leaf, origin, unit))
    states = [0] * len(program.leaves)
    for distance, indices in sorted(events.items()):
        for i in indices:
            states[i] ^= 2
        state, index = _witness(program, states)
        if state in (1, 2):
            yield distance, index, program.leaves[index], states[index] == 2
        for i in indices:
            states[i] = 3 if states[i] == 2 else 0


def crossings(
    assembly: Assembly, origin_mm: Sequence[float], direction: Sequence[float]
) -> tuple[RayCrossing, ...]:
    """Exchange owners once per tied event. Validation: general-csg-boundaries."""
    origin, unit = _ray(origin_mm, direction)
    events = defaultdict(dict)
    for path, part in assembly.occurrences().items():
        for distance, index, leaf, entering in _changes(part, origin, unit):
            events[distance][path] = (index, leaf, entering)
    result = []
    owner = None
    for distance, changes in sorted(events.items()):
        active = set(changes)
        if owner is not None:
            active.symmetric_difference_update((owner,))
        if len(active) > 1:
            raise ValueError(f"overlap after {distance:g} mm between {', '.join(sorted(active))}")
        after = next(iter(active), None)
        if distance > 0:
            faces = []
            normals = []
            for path, (index, leaf, entering) in sorted(changes.items()):
                name, normal = _face(leaf, origin, unit, distance, entering)
                faces.append((path, index, name))
                normals.append(normal)
            point = origin + distance * unit
            if not np.isfinite(point).all():
                raise ValueError("unrepresentable lab crossing")
            result.append(
                RayCrossing(
                    distance,
                    tuple(point.tolist()),
                    owner,
                    after,
                    tuple(faces),
                    tuple(normals[0].tolist()),
                )
            )
        owner = after
    return tuple(result)
