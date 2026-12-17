"""Compile small closed rectilinear shells into the bounded filter program."""

import math
from collections import defaultdict
from itertools import permutations, product

import numpy as np

from . import _mesh_navigation as mesh
from .assembly import CSG, Quadric


def _tiles(triangles):
    """Require two nonoverlapping, equally wound half-rectangles per tile.

    The shared edge must join opposite rectangle corners and the other
    two vertices must differ. Validation: general-csg-navigation
    """
    pairs = defaultdict(list)
    for triangle in triangles:
        a, b, c = map(mesh._vector, triangle)
        normal = mesh._cross(mesh._sub(b, a), mesh._sub(c, a))
        axes = [i for i, n in enumerate(normal) if n]
        if len(axes) != 1:
            raise ValueError("STL requires a convex shell or rectangular tiles")
        axis = axes[0]
        bounds = tuple((min(v), max(v)) for v in zip(a, b, c, strict=True))
        pairs[axis, bounds, normal[axis] > 0].append({a, b, c})
    for (axis, bounds, outward), pair in pairs.items():
        corners = set(product(*bounds))
        if len(pair) != 2 or pair[0] | pair[1] != corners:
            raise ValueError("STL requires paired rectangular tiles")
        p, q = pair[0] & pair[1]
        if any(p[i] == q[i] for i in range(3) if i != axis):
            raise ValueError("STL tile triangles must share a diagonal")
        yield axis, bounds, outward


def checked_grid(triangles):
    """Check directional winding independently on all three grid sweeps.

    At each axis plane a negative outward normal adds one and a positive
    one subtracts one. Reject duplicate interfaces, non-binary winding
    and any disagreement about an open cell. Validation: general-csg-navigation
    """
    grids = [
        sorted(set(axis))
        for axis in zip(*(mesh._vector(p) for tri in triangles for p in tri), strict=True)
    ]
    shape = tuple(len(grid) for grid in grids)
    if math.prod(shape) > 1_000_000:
        raise ValueError("rectilinear STL exceeds the grid budget")
    indices = [{v: i for i, v in enumerate(grid)} for grid in grids]
    jumps = np.zeros((3, *shape), dtype=np.int8)
    for axis, bounds, outward in _tiles(triangles):
        slices = []
        for index, (low, high) in zip(indices, bounds, strict=True):
            start = index[low]
            slices.append(slice(start, max(start + 1, index[high])))
        view = jumps[axis][tuple(slices)]
        if view.any():
            raise ValueError("overlapping STL tiles")
        view[:] = -1 if outward else 1
    fields = [np.cumsum(jump, axis=i) for i, jump in enumerate(jumps)]
    inside = fields[0]
    if (
        (inside < 0).any()
        or (inside > 1).any()
        or any(not np.array_equal(inside, f) for f in fields[1:])
    ):
        raise ValueError("inconsistent STL cell winding")
    if len(triangles) > 64:
        # A plane with no normal tile has zero jump everywhere. Drop
        # subdivision seams only after validating every fine cell. Keep
        # previously accepted programs byte-for-byte unchanged.
        for axis, jump in enumerate(jumps):
            planes = np.moveaxis(jump, axis, 0).reshape(shape[axis], -1)
            keep = np.flatnonzero(planes.any(axis=1))
            grids[axis] = [grids[axis][k] for k in keep]
            inside = np.take(inside, keep, axis=axis)
    return grids, np.argwhere(inside)


def _blocks(grids, cells, *, merge):
    """Keep existing programs and the small-shell partition fallback stable.

    Grow a complete rectangular prefix along x, then y, then z. Each
    extension joins adjacent half-open intervals on every occupied line.
    Validation: general-csg-navigation, assembly-photon-flights
    """
    budget = 64 // 6
    if 1 <= len(cells) <= budget:
        return [(cell, cell + 1) for cell in cells]
    if not merge or not len(cells):
        raise ValueError("rectilinear STL exceeds the bounded cell budget")

    remaining = np.zeros(tuple(len(grid) - 1 for grid in grids), dtype=bool)
    remaining[tuple(cells.T)] = True
    blocks = []
    while remaining.any():
        if len(blocks) == budget:
            return None
        low = np.unravel_index(remaining.argmax(), remaining.shape)
        high = np.asarray(low) + 1
        region = [slice(a, b) for a, b in zip(low, high, strict=True)]
        for axis, start in enumerate(low):
            region[axis] = slice(start, None)
            slabs = np.moveaxis(remaining[tuple(region)], axis, 0)
            full = slabs.all(axis=(1, 2))
            high[axis] = start + (len(full) if full.all() else full.argmin())
            region[axis] = slice(start, high[axis])
        remaining[tuple(region)] = False
        blocks.append((low, high))
    return blocks


def _sections(field, axes, budget, plane):
    """Factor identical cross sections along an ordered set of axes.

    Each run contributes two half-open cuts. A solid line needs only
    those cuts. Empty lines contribute nothing. All lengths are in mm.
    Validation: general-csg-navigation, assembly-photon-flights
    """
    groups = defaultdict(list)
    for i, section in enumerate(field):
        if not section.any():
            continue
        spans = groups[section.tobytes()]
        if spans and spans[-1][1] == i:
            spans[-1][1] += 1
        else:
            budget -= 2
            if budget < 0:
                return None
            spans.append([i, i + 1])

    solid = None
    for spans in groups.values():
        band = None
        for low, high in spans:
            run = CSG("intersection", plane(axes[0], low, -1), plane(axes[0], high, 1))
            band = run if band is None else CSG("union", band, run)
        assert band is not None  # Each group starts with an occupied run.
        if len(axes) > 1:
            child = _sections(field[spans[0][0]], axes[1:], budget, plane)
            if child is None:
                return None
            section, budget = child
            band = CSG("intersection", band, section)
        solid = band if solid is None else CSG("union", solid, band)
    return solid, budget


def rectilinear_solid(triangles, origin, size):
    """Half-open grid cells in a common frame preserve coincident cuts.

    All planes use exact offsets from the same local centre in mm.
    Opposing sides use opposite signs and complementary ownership.
    Validation: general-csg-navigation, assembly-photon-flights
    """
    grids, cells = checked_grid(triangles)

    def plane(axis, index, sign):
        offset = sign * (origin[axis] - grids[axis][index])
        if float(offset) != offset:
            raise ValueError("inexact rectilinear STL plane")
        normal = [0, 0, 0]
        normal[axis] = sign
        return Quadric(size, (0,) * 6 + (*normal, float(offset)), include_surface=sign < 0)

    voids = None
    blocks = _blocks(grids, cells, merge=len(triangles) > 64)
    if blocks is None:
        occupied = np.zeros(tuple(len(grid) - 1 for grid in grids), dtype=bool)
        occupied[tuple(cells.T)] = True
        for axes in permutations(range(3)):
            result = _sections(occupied.transpose(axes), axes, 64, plane)
            if result is not None:
                return result[0]
        # A perforated plate can have many distinct occupied runs but
        # just one repeated void section. Reserve six planes for the
        # half-open envelope, including any fully occupied outer strips.
        empty = ~occupied
        for axes in permutations(range(3)):
            result = _sections(empty.transpose(axes), axes, 64 - 6, plane)
            if result is not None:
                voids = result[0]
                blocks = [((0, 0, 0), occupied.shape)]
                break
        else:
            raise ValueError("rectilinear STL exceeds the bounded cell budget")

    solid = None
    for low, high in blocks:
        block = None
        for axis in range(3):
            for index, sign in ((low[axis], -1), (high[axis], 1)):
                cut = plane(axis, index, sign)
                block = cut if block is None else CSG("intersection", block, cut)
        assert block is not None  # Six planes per 3D cell.
        solid = block if solid is None else CSG("union", solid, block)
    assert solid is not None  # A nonempty block list or the enclosing box.
    return solid if voids is None else CSG("difference", solid, voids)
