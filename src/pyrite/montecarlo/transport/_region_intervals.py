"""Batched navigation of disjoint convex regions, independent of particle type."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RegionIntervals:
    """Forward [start, end) distances in Å, indexed by ray and stable region ID.

    One interval per convex region. Misses have both endpoints zero. The
    clipping owner handles parallel faces and tangencies. All reductions stay
    on the originating array backend. No random draws or coordinate pushes.

    Validation: photon-scene-navigation, cylinder-scene-boundary
    """

    start: Any
    end: Any
    xp: Any

    def escape_path(self):
        """Path length [Å] in each region, including explicitly modeled voids."""
        return self.end - self.start

    def _owner(self, distance):
        xp = self.xp
        if self.start.shape[1] == 0:
            return xp.full(len(self.start), -1, dtype=xp.int64)
        inside = (self.start <= distance) & (distance < self.end)
        return xp.where(inside.any(axis=1), xp.argmax(inside, axis=1), -1)

    def locate(self):
        """Forward owner at the origin, or −1 in gaps and outside the scene."""
        return self._owner(0.0)

    def distance_to_boundary(self):
        """Nearest positive crossing [Å] and forward owner, or (inf, −1).

        From inside, the next candidate is the exit. Elsewhere only positive
        entries qualify. Evaluate ownership at the crossing itself so touching
        cells change hands in one step without erasing representable gaps.
        """
        xp = self.xp
        if self.start.shape[1] == 0:
            return xp.full(len(self.start), xp.inf), self.locate()
        candidate = xp.where(self.start > 0, self.start, self.end)
        distance = xp.min(xp.where(candidate > 0, candidate, xp.inf), axis=1)
        return distance, self._owner(distance[:, None])

    def next_material(self, indices, previous):
        """Select a charged launch by material-stage index, skipping the last exit.

        Distance infinity signals no launch. The stage index is meaningful
        only for a finite distance. Each convex body can be visited at most
        once on this straight ray.
        """
        xp = self.xp
        indices = xp.asarray(indices)
        lo, hi = self.start[:, indices], self.end[:, indices]
        distance = xp.where(hi > lo, lo, xp.inf)
        if previous is not None:
            previous = xp.asarray(previous)
            valid = previous >= 0
            distance[xp.flatnonzero(valid), previous[valid]] = xp.inf
        chosen = xp.argmin(distance, axis=1)
        return chosen, distance[xp.arange(len(chosen)), chosen]
