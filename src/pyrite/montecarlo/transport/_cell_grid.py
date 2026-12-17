"""Exact half-open occupancy for translated box programs in lab mm."""

from dataclasses import replace
from fractions import Fraction

import numpy as np

from ._cell_boundary import CellBody, RayBody


def occupied_blocks(leaves, evaluate):
    """ADR-0025. On each half-open Cartesian cell all leaf predicates
    are constant. A single box fills its entire grid.
    Validation: general-csg-navigation, photon-charged-reentry
    """

    def band(center, width):
        x, h = Fraction(center), Fraction(width) / 2
        return x - h, x + h

    bounds = [
        tuple(band(c, w) for c, w in zip(center, size, strict=True)) for center, size in leaves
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

    occupied = evaluate(mask(box) for box in bounds)
    parts = []
    for block in _filled_blocks(occupied):
        if len(parts) == 64:
            return ()
        parts.append(
            tuple((axis[s.start], axis[s.stop]) for axis, s in zip(cuts, block, strict=True))
        )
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


def cell_body(bounds, composition):
    """Store each exact cut once in local Å. Reject unresolved separations.

    ADR-0025. The midpoint of the front face is the origin. A single
    block reproduces the prism dimensions. Validation: photon-charged-reentry
    """
    axes = [
        sorted(set(values))
        for values in zip(*(edge for pair in bounds for edge in pair), strict=True)
    ]
    for axis in axes:
        if min(np.diff(np.asarray(axis, float))) <= 128 * np.finfo(float).eps * max(
            abs(float(axis[0])), abs(float(axis[-1]))
        ):
            return None
    middle = [(a[-1] + a[0]) / 2 for a in axes]
    x, y, z = (float(x * 10**7) for x in middle)
    hx, hy, hz = (float((a[-1] - a[0]) * 5_000_000) for a in axes)
    middle[2] = axes[2][0]
    cells = tuple(
        tuple(
            tuple(float((x - c) * 10**7) for x, c in zip(edge, middle, strict=True))
            for edge in pair
        )
        for pair in bounds
    )
    return CellBody(
        (x, y, z),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (hx, hy, hz),
        composition,
        cells,
    )


def filter_cells(box):
    """Rebuild lab-aligned occupied blocks from the persisted Boolean recipe.

    ADR-0025. For lab = R sample the sample centre is R.T lab_centre,
    and the rows of R are the local unit axes. Identity recovers lab Å.
    Validation: photon-charged-reentry, photon-primary-charged-reentry
    """
    from ._boolean import Program

    leaves = []
    for leaf in box.solid["leaves"]:
        pose = leaf["pose"]
        if (
            leaf["kind"] != "box"
            or tuple(pose["normal"]) != (0, 0, 1)
            or tuple(pose["x_axis"]) != (1, 0, 0)
        ):
            from ..._util.hashing import canonical_json_digest

            return RayBody(
                box.center_ang,
                box.axes,
                box.half_extent_ang,
                box.composition,
                canonical_json_digest(box.solid),
                box.visits_mm,
            )
        leaves.append((pose["center_mm"], leaf["shape"]["size_mm"]))
    program = Program(tuple(leaves), tuple(box.solid["code"]))
    blocks = occupied_blocks(leaves, program.evaluate)
    bounds = [tuple(zip(*block, strict=True)) for block in blocks]
    body = cell_body(bounds, box.composition) if bounds else None
    if body is None:
        raise ValueError("charged feedback requires resolved nonempty box cells")
    axes = np.asarray(box.axes)
    center = np.asarray(body.center_ang) @ axes
    offset = np.abs((center - box.center_ang) @ axes.T)
    scale = max(np.max(np.abs(center)), max(box.half_extent_ang))
    if np.any(
        offset + body.half_extent_ang
        > np.asarray(box.half_extent_ang) + 128 * np.finfo(float).eps * scale
    ):
        raise ValueError("charged cells exceed the saved filter bounds")
    return replace(body, center_ang=tuple(center.tolist()), axes=box.axes)
