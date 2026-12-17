"""Binary64 first-flight intervals for prepared assemblies."""

import numpy as np

from ._photon_geometry import _Facets
from .photon_navigation import PhotonCylinder, _box_intervals


class UnresolvedPlaneError(ValueError):
    """A binary64 plane predicate requires reference geometry."""


def _facet_interval(cell, origins, directions, xp):
    """Clip outward planes in assembly Å. Refuse unresolved projections.

    ADR-0025. For n·(o+td-a) <= 0, positive n·d limits the exit.
    A pair of opposing planes recovers the slab band.
    Validation: general-csg-navigation
    """
    normals = xp.asarray(np.asarray(cell.normals, dtype=float))
    anchors = xp.asarray(np.asarray(cell.anchors, dtype=float))
    delta = anchors - origins[:, None, :]
    offsets = delta * normals
    h = offsets.sum(axis=2)
    terms = directions[:, None, :] * normals
    speed = terms.sum(axis=2)
    # The reference uses higher precision predicates. Do not guess at
    # nearly parallel intersections or assign a coplanar ray to a cell.
    eps = 16 * np.finfo(float).eps
    parallel = speed == 0
    uncertain = (xp.abs(speed) <= eps * xp.abs(terms).sum(axis=2)) & (terms != 0).any(axis=2)
    # Even a transverse launch can acquire a false chord when signed
    # offsets cancel. Keep exact structural zeros for nonparallel rays.
    scale = xp.abs(offsets).sum(axis=2)
    uncertain |= (parallel | (scale > 0)) & (xp.abs(h) <= eps * scale)
    if bool(uncertain.any()):
        raise UnresolvedPlaneError("unresolved mesh plane in array flight")
    distance = h / xp.where(parallel, 1.0, speed)
    start = xp.where(speed < 0, distance, 0.0).max(axis=1)
    end = xp.where(speed > 0, distance, xp.inf).min(axis=1)
    hit = (end > start) & ~((h < 0) & parallel).any(axis=1)
    return xp.where(hit, start, 0.0), xp.where(hit, end, 0.0)


def _coalesce(lo, hi, evaluate, xp):
    """Evaluate half-open membership after every simultaneous event.

    ADR-0025. Exact duplicate edges all see the same state. Only a
    change opens or closes a visit. Self-difference is empty.
    Validation: general-csg-navigation, assembly-photon-flights
    """
    edges = xp.sort(xp.concatenate((lo, hi), axis=1), axis=1)
    masks = ((lo[:, j, None] <= edges) & (edges < hi[:, j, None]) for j in range(lo.shape[1]))
    if evaluate is any:
        inside = next(masks)
        for mask in masks:
            inside |= mask
    else:
        inside = evaluate(masks)
    before = xp.zeros_like(inside)
    before[:, 1:] = inside[:, :-1]

    def pack(changes):
        ordered = xp.sort(xp.where(changes, edges, xp.inf), axis=1)[:, : lo.shape[1]]
        return xp.where(xp.isfinite(ordered), ordered, 0.0)

    return pack(inside & ~before), pack(before & ~inside)


def _occurrence(body, origins, directions, xp):
    """Use the prepared Boolean expression or the union of convex STL cells.

    Each convex leaf supplies at most one chord. A single box retains
    its existing array clip. Validation: general-csg-navigation
    """
    if isinstance(body, PhotonCylinder):
        raise ValueError("array assembly flight requires planar bodies")
    if isinstance(body, _Facets):
        body = ((body,), any)
    if not isinstance(body, tuple):
        return _box_intervals(origins, directions, (body,), xp=xp)
    leaves, evaluate = body
    if isinstance(leaves[0], _Facets):
        intervals = [_facet_interval(cell, origins, directions, xp) for cell in leaves]
        lo, hi = (xp.stack(columns, axis=1) for columns in zip(*intervals, strict=True))
    else:
        lo, hi = _box_intervals(origins, directions, leaves, xp=xp)
    return _coalesce(lo, hi, evaluate, xp)


def assembly_intervals(geometry, origins, directions, *, xp=np):
    """Pack forward visits of validated unit rays in Å for first flights.

    PENELOPE §1.4. All columns for one body spend the same optical
    depth using its occurrence index. One chord gives one ordinary flight.
    Validation: assembly-photon-flights
    """
    origins = xp.asarray(origins, dtype=float)
    directions = xp.asarray(directions, dtype=float)
    starts, ends, owners = [], [], []
    for index, body in enumerate(geometry._escape_solids("array flight")):
        lo, hi = _occurrence(body, origins, directions, xp)
        starts.append(lo)
        ends.append(hi)
        owners.extend([index] * lo.shape[1])
    return xp.concatenate(starts, axis=1), xp.concatenate(ends, axis=1), owners
