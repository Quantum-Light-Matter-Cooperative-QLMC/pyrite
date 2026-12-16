"""Exact plane partitions of small closed, oriented STL shells in local mm."""

import math

import numpy as np

from . import _mesh_navigation as mesh
from .assembly import CSG, Quadric


def _clip(points, normal, anchor):
    """Keep the closed negative side, including point and edge contacts.

    Linear interpolation at d0 / (d0 - d1) gives the exact zero on a
    straddling edge. Validation: general-csg-navigation
    """
    result = []
    a = points[-1]
    u = mesh._dot(normal, mesh._sub(a, anchor))
    for b in points:
        v = mesh._dot(normal, mesh._sub(b, anchor))
        if u * v < 0:
            result.append(tuple(x + (y - x) * u / (u - v) for x, y in zip(a, b, strict=True)))
        if v <= 0:
            result.append(b)
        a, u = b, v
    return result


def _opposite(normal):
    return tuple(-n for n in normal)


def _contact_pairs(faces, *, bounded=True):
    """Reject pairs only on strict separation of closed coordinate bands.

    Triangle coordinates are convex combinations of their vertex values.
    Min and max select original binary64 values in mm without arithmetic.
    A shared endpoint therefore still needs exact clipping. If all bands
    overlap this reduces to the original pair scan.
    Validation: general-csg-navigation, assembly-photon-flights
    """
    points = np.asarray([points for points, _ in faces], dtype=float)
    low, high = points.min(axis=1), points.max(axis=1)
    remaining = 4096
    for i, first in enumerate(faces):
        overlap = (low[i + 1 :] <= high[i]) & (high[i + 1 :] >= low[i])
        indices = np.flatnonzero(overlap.all(axis=1))
        remaining -= len(indices)
        if bounded and remaining < 0:
            raise _ContactBudget("STL shell exceeds 4096 candidate face pairs")
        for j in indices:
            yield first, faces[i + 1 + j]


def _check_contacts(faces, *, bounded=True):
    """Intersect two closed triangles by clipping to a plane and three edges.

    Only their shared simplex may survive. A manifold edge or vertex
    check alone cannot exclude a piercing. Validation: general-csg-navigation
    """
    for (first, normal), (second, _) in _contact_pairs(faces, bounded=bounded):
        points = _clip(second, normal, first[0])
        if not points:
            continue
        points = _clip(points, _opposite(normal), first[0])
        for a, b in zip(first, first[1:] + first[:1], strict=True):
            if not points:
                break
            points = _clip(points, mesh._cross(mesh._sub(b, a), normal), a)
        if any(p not in first or p not in second for p in points):
            raise ValueError("self-intersecting STL shell")


class _ContactBudget(ValueError):
    """Embeddedness still requires a full exact scan."""


class _PlaneBudget(ValueError):
    """Valid surface with too many planes for scoring or persistence."""


def _partition(faces, path):
    """Cut an open cell by an outward facet plane.

    A child without remaining surface has constant membership. Just
    behind the chosen facet is material, just ahead is vacuum. Otherwise
    propagate every positive-area facet fragment into its child.
    Validation: general-csg-navigation, assembly-photon-flights
    """
    _, normal, anchor = faces[0]
    for sign, n in ((-1, normal), (1, _opposite(normal))):
        child = []
        for points, outward, original in faces:
            if any(mesh._dot(n, mesh._sub(p, anchor)) < 0 for p in points):
                child.append((_clip(points, n, anchor), outward, original))
        branch = (*path, (n, anchor))
        if child:
            yield from _partition(child, branch)
        elif sign < 0:
            yield branch


def checked_faces(triangles, *, bounded):
    """Verify outward winding and embeddedness after manifold checks, in local mm.

    Validation: assembly-photon-flights, general-csg-navigation
    """
    if bounded and len(triangles) > 4096:
        raise _ContactBudget("STL contact scan exceeds 4096 triangles")
    faces = []
    for triangle in triangles:
        a, b, c = map(mesh._vector, triangle)
        normal = mesh._cross(mesh._sub(b, a), mesh._sub(c, a))
        if not any(normal):
            raise ValueError("degenerate STL triangle")
        faces.append(((a, b, c), normal, a))
    if sum(mesh._dot(n, a) for _, n, a in faces) <= 0:
        raise ValueError("expected outward STL winding")
    _check_contacts([(points, n) for points, n, _ in faces], bounded=bounded)
    return faces


def _checked_partition(triangles):
    """Return convex interiors in mm. Validation: assembly-photon-flights, general-csg-navigation"""
    faces = checked_faces(triangles, bounded=True)
    # Bound recursive depth by the number of distinct oriented planes.
    # Contact checks must finish before direct flights can skip partitioning.
    if len(faces) > 64:
        planes = {_reduced(n, (0, 0, 0), a) for _, n, a in faces}
        if len(planes) > 64:
            raise _PlaneBudget("STL partition exceeds 64 distinct oriented planes")
    return _partition(faces, ())


def checked_cells(triangles):
    """Limit line escape cells. Validation: general-csg-navigation, assembly-photon-flights"""
    cells = []
    budget = 64
    # Depth-first traversal visits every subtree consecutively. Charge
    # each oriented edge once, retaining the original cells for scoring.
    previous = ()
    for cell in _checked_partition(triangles):
        shared = 0
        for a, b in zip(previous, cell, strict=False):
            if a != b:
                break
            shared += 1
        budget -= len(cell) - shared
        previous = cell
        if budget < 0:
            raise _PlaneBudget("STL partition exceeds 64 plane uses")
        cells.append(cell)
    return tuple(cells)


def _reduced(normal, origin, anchor):
    """Binary inputs give dyadic plane terms. Validation: general-csg-navigation"""
    terms = (*normal, mesh._dot(normal, mesh._sub(origin, anchor)))
    denominator = max(term.denominator for term in terms)
    integers = [int(term * denominator) for term in terms]
    divisor = math.gcd(*integers)
    return tuple(n // divisor for n in integers)


def _plane(size, plane, *, include_surface=False):
    if any(n.bit_length() > 1023 or float(n) != n for n in plane):
        raise _PlaneBudget("STL filter plane requires inexact coefficients")
    return Quadric(size, (0,) * 6 + plane, include_surface=include_surface)


def _factored_solid(cells, origin, size):
    """Factor common cuts via (A & B) | (A & C) = A & (B | C).

    Partition paths end only at leaves. Each trie edge is one oriented
    half-space, including its tie rule. A single path reduces to the
    original intersection. Validation: general-csg-navigation, assembly-photon-flights
    """
    root = {}
    remaining = 64
    for cell in cells:
        node = root
        for normal, anchor in cell:
            key = _reduced(normal, origin, anchor)
            if key not in node:
                remaining -= 1
                if remaining < 0:
                    raise _PlaneBudget("STL partition exceeds 64 expanded planes")
                node[key] = {}
            node = node[key]

    def compile_node(node):
        result = None
        for terms, children in node.items():
            block = _plane(size, terms, include_surface=next(n for n in terms[:3] if n) < 0)
            if children:
                block = CSG("intersection", block, compile_node(children))
            result = block if result is None else CSG("union", result, block)
        return result

    return compile_node(root)


def polyhedral_solid(triangles, origin, size):
    """Compile cells with complementary ownership at every cut.

    At zero take the sign of the first nonzero normal component,
    equivalent to an infinitesimal positive x, then y, then z shift.
    Validation: general-csg-navigation, assembly-photon-flights
    """
    from itertools import chain

    # Preserve the manifest and digest of every previously accepted solid.
    paths = _checked_partition(triangles)
    cells = []
    remaining = 64
    for cell in paths:
        cells.append(cell)
        remaining -= len(cell)
        if remaining < 0:
            return _factored_solid(chain(cells, paths), origin, size)
    solid = None
    for cell in cells:
        block = None
        for normal, anchor in cell:
            terms = _reduced(normal, origin, anchor)
            plane = _plane(size, terms, include_surface=next(n for n in normal if n) < 0)
            block = plane if block is None else CSG("intersection", block, plane)
        assert block is not None
        solid = block if solid is None else CSG("union", solid, block)
    return solid
