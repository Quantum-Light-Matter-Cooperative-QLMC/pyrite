"""Slow exact line predicates for small inspection meshes.

Validation: general-mesh-navigation
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

from ..montecarlo.transport._mesh_predicates import _chords
from ..montecarlo.transport._mesh_predicates import _cross as _cross
from ..montecarlo.transport._mesh_predicates import _dot as _dot
from ..montecarlo.transport._mesh_predicates import _sub as _sub
from ..montecarlo.transport._mesh_predicates import _vector as _vector
from ._assembly_preview import _ray
from .assembly import RaySpan

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .assembly import Assembly
    from .cad import Record


def _distance(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("unresolved mesh distance") from exc


def _spans(intervals, origin: np.ndarray, unit: np.ndarray) -> tuple[RaySpan, ...]:
    """Refuse a lost chord or gap when rounding exact endpoints into mm.

    ADR-0025 requires positive lengths hi - lo and disjoint ownership.
    A touching pair has no intervening vacuum interval.
    Validation: general-mesh-navigation
    """
    result = []
    previous = Fraction(0)
    for start, end, path in sorted(intervals):
        if start < previous:
            raise ValueError(
                f"overlap between {result[-1].paths[0]} and {path} at {_distance(start)} mm"
            )
        for lo, hi, paths in ((previous, start, ()), (start, end, (path,))):
            if lo == hi:
                continue
            a, b = _distance(lo), _distance(hi)
            if not b > a:
                raise ValueError(f"unresolved distance at {path}: move the origin closer")
            points = origin + np.asarray([a, b])[:, None] * unit
            if not np.isfinite(points).all() or np.array_equal(*points):
                raise ValueError(f"unresolved lab points at {path}")
            result.append(
                RaySpan(a, b, tuple(points[0].tolist()), tuple(points[1].tolist()), paths)
            )
        previous = end
    return tuple(result)


def trace(
    snapshot: Record,
    origin_mm: Sequence[float],
    direction: Sequence[float],
    reference: Assembly | None,
) -> tuple[RaySpan, ...]:
    """Trace checked display triangles and analytic preview spans in lab mm.

    Merge ordered disjoint intervals per ADR-0025. An empty set of
    intersections returns no spans. This is a single unit-ray query.
    Validation: general-mesh-navigation
    """
    origin, unit = _ray(origin_mm, direction)
    o, d = _vector(origin), _vector(unit)
    data = snapshot["geometry"]
    intervals = []
    paths = set()
    for key, row in snapshot["bindings"]["assignments"].items():
        if "exclude" in row:
            continue
        path = row["path"]
        paths.add(path)
        node = data["nodes"][key]
        triangles = data["definitions"][node["definition"]]
        try:
            intervals.extend((a, b, path) for a, b in _chords(triangles, node["lab_mm"], o, d))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    if reference is not None:
        if shared := paths.intersection(reference.occurrences()):
            raise ValueError(f"duplicate mesh and analytic paths: {sorted(shared)}")
        for span in reference.trace(origin_mm, direction):
            if len(span.paths) > 1:
                raise ValueError(f"analytic overlap between {span.paths}")
            if span.paths:
                intervals.append((Fraction(span.entry_mm), Fraction(span.exit_mm), span.paths[0]))
    return _spans(intervals, origin, unit)
