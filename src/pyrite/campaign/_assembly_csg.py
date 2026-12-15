"""Bounded constructive solid geometry for CPU assembly inspection.

Validation: general-csg-navigation
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace

import numpy as np

from .assembly import CSG, Placement, _compose

_UNION, _INTERSECTION, _DIFFERENCE = -1, -2, -3
_OP = {"union": _UNION, "intersection": _INTERSECTION, "difference": _DIFFERENCE}


@dataclass(frozen=True, slots=True)
class Program:
    """Postfix expression. Nonnegative instructions index placed primitives."""

    leaves: tuple[Placement, ...]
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
        self, clip: Callable[[Placement], Iterable[tuple[float, float]]]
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
        self, clip: Callable[[Placement], Iterable[tuple[float, float]]]
    ) -> Iterator[tuple[float, float]]:
        """Emit each maximal forward material span, in order, in mm.

        A primitive contributes [lo, hi). All changes at an identical endpoint
        are simultaneous. Only a change of final membership creates a boundary.
        A clipped quadric has at most four endpoints, hence at most 256 events.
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


def compile_solid(part: Placement) -> Program:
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
