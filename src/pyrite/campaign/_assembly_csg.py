"""Bounded constructive solid geometry for CPU assembly inspection.

Validation: general-csg-navigation
"""

from dataclasses import replace

import numpy as np

from .._planar_geometry import PlanarPose
from ..montecarlo.transport._boolean import _DIFFERENCE, _INTERSECTION, _UNION, Program
from .assembly import CSG, Box, Cylinder, Placement, Quadric, Sphere, _compose

_OP = {"union": _UNION, "intersection": _INTERSECTION, "difference": _DIFFERENCE}


def primitive_kind(item):
    for shape, kind in (
        (Box, "box"),
        (Cylinder, "cylinder"),
        (Sphere, "sphere"),
        (Quadric, "quadric"),
    ):
        if isinstance(item, shape):
            return kind
    raise TypeError("expected a bounded analytic primitive")


def compile_solid(part: Placement) -> Program[Placement]:
    """Compose child-to-parent poses and flatten a validated solid expression.

    One leaf per use in left-to-right postfix order, even for shared
    subtrees. A primitive uses one instruction. Validation: general-csg-navigation
    """
    leaves = []
    code = []

    def emit(node: Placement) -> None:
        item = node.item
        if isinstance(item, CSG):
            emit(replace(node, item=item.left, pose=_compose(node.pose, item.left_pose)))
            emit(replace(node, item=item.right, pose=_compose(node.pose, item.right_pose)))
            code.append(_OP[item.operation])
        else:
            code.append(len(leaves))
            leaves.append(node)

    emit(part)
    return Program(tuple(leaves), tuple(code))


def _single_cylinder(program):
    """Recognize one filled cylinder in a common rigid frame (mm).

    Each concentric leaf is a prefix on both radius and absolute axial
    distance. Evaluate the Boolean expression on every pair of threshold
    bands, indexed by their upper bounds. Outside the largest bounds all
    leaves are false. Common cap and tangent conventions select the same
    adjacent band at ties (PENELOPE §1.4.4 continuation). An intersection
    selects the smaller radius and shorter length independently.
    Validation: cylinder-scene-boundary, photon-charged-reentry
    """
    first = program.leaves[0]
    if any(
        not isinstance(leaf.item, Cylinder) or leaf.pose != first.pose for leaf in program.leaves
    ):
        return None
    if len(program.leaves) == 1:
        return first
    radii = np.unique([leaf.item.radius_mm for leaf in program.leaves])
    lengths = np.unique([leaf.item.length_mm for leaf in program.leaves])

    def bands(rod):
        return (radii[:, None] <= rod.radius_mm) & (lengths <= rod.length_mm)

    occupied = program.evaluate(bands(leaf.item) for leaf in program.leaves)
    radial, axial = np.nonzero(occupied)
    if not radial.size:
        return None
    rod = Cylinder(float(radii[radial.max()]), float(lengths[axial.max()]))
    return replace(first, item=rod) if np.array_equal(occupied, bands(rod)) else None


def _bounds(item, pose: PlanarPose) -> tuple[np.ndarray, np.ndarray]:
    """Conservative local bounds. A cutter cannot enlarge its host."""
    if isinstance(item, CSG):
        left = _bounds(item.left, _compose(pose, item.left_pose))
        if item.operation == "difference":
            return left
        right = _bounds(item.right, _compose(pose, item.right_pose))
        if item.operation == "union":
            return np.minimum(left[0], right[0]), np.maximum(left[1], right[1])
        return np.maximum(left[0], right[0]), np.minimum(left[1], right[1])
    center = np.asarray(pose.center_mm)
    if isinstance(item, (Box, Quadric)):
        axes = np.asarray((pose.x_axis, pose.y_axis, pose.normal))
        radius = np.asarray(item.size_mm) @ np.abs(axes) / 2
    elif isinstance(item, Cylinder):
        transverse = np.hypot(pose.x_axis, pose.y_axis)
        radius = item.radius_mm * transverse + item.length_mm / 2 * np.abs(pose.normal)
    else:
        radius = item.radius_mm
    return center - radius, center + radius


def _rectangular_bands(operation, left, right):
    """Exact half-open set operations on nonempty boxes in mm.

    A union fills its enclosing box iff the volumes agree. A cut can
    leave one box only when the overlap removes a full face slab.
    Validation: general-csg-navigation
    """
    from math import prod

    pairs = tuple(zip(left, right, strict=True))
    overlap = tuple((max(a, c), min(b, d)) for (a, b), (c, d) in pairs)
    disjoint = any(a >= b for a, b in overlap)
    if operation == "intersection":
        if disjoint:
            raise ValueError("empty CSG intersection")
        return overlap
    if operation == "union":

        def volume(bands):
            return prod(b - a for a, b in bands)

        hull = tuple((min(a, c), max(b, d)) for (a, b), (c, d) in pairs)
        common = 0 if disjoint else volume(overlap)
        if volume(hull) != volume(left) + volume(right) - common:
            raise ValueError("nonrectangular CSG union")
        return hull
    if disjoint:
        return left
    # Every remaining band on either side of the overlap defines a
    # possible full slab. Two or more would leave a split or a notch.
    slabs = []
    for i, ((a, b), (c, d)) in enumerate(zip(left, overlap, strict=True)):
        for low, high in ((a, c), (d, b)):
            if low < high:
                slabs.append((*left[:i], (low, high), *left[i + 1 :]))
    if len(slabs) != 1:
        raise ValueError("empty or nonrectangular CSG difference")
    return slabs[0]


def _rectangular_box(solid: CSG):
    """Reduce a translated Boolean solid to one box in the solid frame (mm).

    Require every intermediate result to be a single nonempty box.
    Validation: general-csg-navigation
    """
    from fractions import Fraction

    def intervals(item, offset):
        if isinstance(item, Box):
            for i, side in enumerate(item.size_mm):
                half = Fraction(side) / 2
                yield offset[i] - half, offset[i] + half
            return
        if not isinstance(item, CSG):
            raise ValueError("CSG requires translated boxes")

        def child_bounds(child, pose):
            if pose.normal != (0, 0, 1) or pose.x_axis != (1, 0, 0):
                raise ValueError("CSG operands must have identity rotation")
            center = tuple(x + Fraction(y) for x, y in zip(offset, pose.center_mm, strict=True))
            return intervals(child, center)

        left = tuple(child_bounds(item.left, item.left_pose))
        right = tuple(child_bounds(item.right, item.right_pose))
        yield from _rectangular_bands(item.operation, left, right)

    return _exact_box(intervals(solid, (0, 0, 0)))


def _exact_box(intervals):
    sizes, centers = [], []
    for low, high in intervals:
        middle = (low + high) / 2
        try:
            width, center = float(high - low), float(middle)
        except OverflowError as error:
            raise ValueError("unrepresentable CSG box") from error
        if width != high - low or center != middle or width / 2 != (high - low) / 2:
            raise ValueError("unrepresentable CSG box")
        sizes.append(width)
        centers.append(center)
    return Box(tuple(sizes)), tuple(centers)


def rectangular_placement(part: Placement) -> tuple[Box, PlanarPose]:
    """One common rigid placement for Scene and coupled queues, in mm.

    Validation: general-csg-navigation, photon-charged-reentry
    """
    if isinstance(part.item, Box):
        return part.item, part.pose
    if not isinstance(part.item, CSG):
        raise ValueError("expected a box or rectangular Boolean solid")
    box, center = _rectangular_box(part.item)
    return box, _compose(part.pose, PlanarPose(center))


def local_boxes(part, program):
    """Reduce translated leaves before rotating a filled component into place.

    Common rigid motion preserves half-open membership. Sum translations as
    exact fractions in mm. Refuse a different composed world frame or an inexact local
    offset. Identity placement recovers the original axis-aligned grid.
    Validation: general-csg-navigation, photon-charged-reentry, photon-charged-coupling
    """
    from fractions import Fraction

    if not all(isinstance(leaf.item, Box) for leaf in program.leaves):
        return ()

    def centers(item, offset):
        if isinstance(item, Box):
            yield offset
            return
        for child, pose in ((item.left, item.left_pose), (item.right, item.right_pose)):
            if pose.normal != (0, 0, 1) or pose.x_axis != (1, 0, 0):
                raise ValueError("expected translated leaves")
            yield from centers(
                child, tuple(a + Fraction(b) for a, b in zip(offset, pose.center_mm, strict=True))
            )

    leaves = []
    try:
        for leaf, center in zip(program.leaves, centers(part.item, (0, 0, 0)), strict=True):
            x, y, z = map(float, center)
            pose = PlanarPose((x, y, z))
            if pose.center_mm != center or _compose(part.pose, pose) != leaf.pose:
                return ()
            leaves.append(replace(leaf, pose=pose))
    except (ValueError, OverflowError):
        return ()
    blocks = separated_boxes(Program(tuple(leaves), program.code))
    return tuple(replace(block, pose=_compose(part.pose, block.pose)) for block in blocks)


def separated_boxes(program):
    """Recognize disjoint filled orthotopes in a translated box program (mm).

    Every face is a grid cut. Half-open membership is constant on each
    cell, so a filled block equals its enclosing box. The caller must
    prove positive pairwise gaps before using any blocks as visits.
    Validation: general-csg-navigation, photon-charged-reentry
    """
    from fractions import Fraction

    if any(
        not isinstance(p.item, Box) or p.pose.normal != (0, 0, 1) or p.pose.x_axis != (1, 0, 0)
        for p in program.leaves
    ):
        return ()

    def band(center, width):
        x, h = Fraction(center), Fraction(width) / 2
        return x - h, x + h

    bounds = [
        tuple(band(c, w) for c, w in zip(p.pose.center_mm, p.item.size_mm, strict=True))
        for p in program.leaves
    ]
    cuts = [sorted({v for pair in axis for v in pair}) for axis in zip(*bounds, strict=True)]
    shape = tuple(len(axis) - 1 for axis in cuts)
    # Bound the full mask stack by the previous worst case of 16
    # leaves with 32 distinct cuts on each axis. Shared cuts cost less.
    if len(bounds) * np.prod(shape) > 16 * 31**3:
        return ()

    def mask(box):
        cells = np.zeros(shape, dtype=bool)
        cells[
            tuple(
                slice(axis.index(a), axis.index(b)) for axis, (a, b) in zip(cuts, box, strict=True)
            )
        ] = True
        return cells

    occupied = program.evaluate(mask(box) for box in bounds)
    parts = []
    for block in _filled_blocks(occupied):
        if len(parts) == 64:
            return ()
        intervals = [(axis[s.start], axis[s.stop]) for axis, s in zip(cuts, block, strict=True)]
        try:
            item, center = _exact_box(intervals)
        except ValueError:
            return ()
        parts.append(replace(program.leaves[0], item=item, pose=PlanarPose(center)))
    return tuple(parts)


def _filled_blocks(occupied):
    """Grow from the first remaining cell along each axis without crossing a void.

    Validation: photon-charged-reentry, general-csg-navigation
    """
    while occupied.any():
        start = np.unravel_index(occupied.argmax(), occupied.shape)
        block = [slice(i, i + 1) for i in start]
        for axis, i in enumerate(start):
            for j in range(i + 1, occupied.shape[axis]):
                block[axis] = slice(j, j + 1)
                if not occupied[tuple(block)].all():
                    block[axis] = slice(i, j)
                    break
                block[axis] = slice(i, j + 1)
        occupied[tuple(block)] = False
        yield block
