"""Retained CPU charged visits in the prepared sample frame."""

from dataclasses import dataclass

import numpy as np

from ..geometry import X_MIN, Z_MAX, Z_MIN
from ._cell_boundary import SpanBody
from ._photon_geometry import PhotonGeometry, _distances
from .kinematics import beta_from_keV_scalar


@dataclass(frozen=True, slots=True)
class SceneBoundary(SpanBody):
    """Use the entrance envelope for metadata only."""

    geometry: PhotonGeometry

    def visits(self, position, direction):
        """PENELOPE §1.4.4, ADR-0025. Ordered disjoint material spans
        in Å, with vacuum measured from the preceding exit. One convex
        occurrence gives at most one interval.
        Validation: general-scene-coupling
        """
        hits = []
        for index, volume in enumerate(self.geometry._volumes):
            row = list(volume.visits_mm(position / 1e7, direction))
            if row:
                hits.extend((a, b, index) for a, b in _distances(row))
        previous = 0.0
        spans = []
        for a, b, index in sorted(hits):
            if a < previous:
                raise ValueError("unresolved overlap between charged visits")
            spans.append((index, a - previous, b - a))
            previous = b
        return spans

    def entered(self, positions, directions):
        return np.array(
            [bool(self.visits(p, d)) for p, d in zip(positions, directions, strict=True)],
            dtype=bool,
        )

    def advance(self, position, direction, clock, electron, energy, pending):
        """PENELOPE §1.4.4. Field-free flight across g Å adds g/β
        to ct in Å at unchanged kinetic energy (keV). At contact the
        clock and position are unchanged. Carry the preselected next
        chord across the exit to avoid re-hitting a rounded surface.
        Validation: general-scene-coupling, adaptive-sample-size-stopping
        """
        spans = self.visits(position, direction) if pending is None else pending
        if not spans:
            raise ValueError("lost charged material visit")
        index, gap, chord = spans[0]
        if gap:
            position += gap * direction
            clock[electron] += gap / beta_from_keV_scalar(energy)
        return index, chord, spans[1:]

    @staticmethod
    def boundary(chord, following, z, dz, thickness):
        """ADR-0025. A later visit makes this an internal crossing.
        Otherwise only an exit on a sample end plane counts as a cap.
        A filled box recovers front, back and lateral exit counters.
        Validation: general-scene-coupling
        """
        if following:
            # Internal face in the core's layer convention, even for
            # repeated visits to the same occurrence.
            return chord, Z_MAX, 0.0, 0.0
        end = z + chord * dz
        tol = 32 * np.finfo(float).eps * thickness
        face = X_MIN
        if dz < 0 and abs(end) <= tol:
            face = Z_MIN
        elif dz > 0 and abs(end - thickness) <= tol:
            face = Z_MAX
        return chord, face, 0.0, thickness
