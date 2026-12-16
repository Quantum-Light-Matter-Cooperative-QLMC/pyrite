"""Prepared CPU photon regions with one rate per occurrence across all visits."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from .photon_navigation import (
    PhotonBox,
    PhotonCylinder,
    _interval_first_interactions,
    _validate_flights,
    _validate_rays,
    validate_photon_regions,
)


@dataclass(frozen=True, slots=True)
class _Shell:
    """Reviewed embedded shell with local mm vertices and rigid pose."""

    triangles: np.ndarray
    pose: np.ndarray


@dataclass(frozen=True, slots=True)
class _Facets:
    """Outward supporting planes of a reviewed convex shell in assembly Å."""

    anchors: np.ndarray
    normals: np.ndarray


@dataclass(frozen=True, slots=True)
class _Volume:
    path: str
    bounds: PhotonBox
    visits_mm: Callable[[np.ndarray, np.ndarray], Iterable[tuple[float, float]]] = field(repr=False)
    material: str
    oriented_box: Callable[[], PhotonBox] | None = field(default=None, repr=False)
    box_expression: Callable[[], tuple[tuple[PhotonBox, ...], Callable]] | None = field(
        default=None, repr=False
    )
    crystal: str | None = None
    facets: _Shell | _Facets | tuple[tuple[_Facets, ...], Callable] | None = field(
        default=None, repr=False, compare=False
    )
    cylinder: Callable[[], PhotonCylinder] | None = field(default=None, repr=False)

    charged_parts: tuple[Callable[[], PhotonBox | PhotonCylinder], ...] = field(
        default=(), repr=False
    )

    def body(self, purpose, *, charged=False):
        factory = self.cylinder if charged and self.cylinder is not None else self.oriented_box
        if factory is None:
            allowed = (
                "Box or cylinder occurrences"
                if charged
                else "a planar escape partition within 64 plane uses"
            )
            raise ValueError(f"{self.path}: {purpose} requires {allowed}")
        try:
            return factory()
        except ValueError as error:
            raise ValueError(f"{self.path}: {purpose}: {error}") from error


def layer_composition(layers, index):
    """Look up the emitting composition without replacing the escape geometry."""
    if isinstance(layers, PhotonGeometry):
        return layers._volumes[index].bounds.composition
    return layers[index][2]


def layer_compositions(layers):
    """Ordered optical columns for a stack or a prepared CPU assembly."""
    if isinstance(layers, PhotonGeometry):
        return tuple(layers._validate())
    return tuple(comp for _, _, comp in layers)


@dataclass(frozen=True, slots=True)
class PhotonGeometry:
    """Experimental CPU photon geometry from prepare_photon_geometry.

    Paths map interaction layer indices to occurrences. The digest covers
    geometry, bindings and resolved composition. Rebuild from the original
    manifests for replay. Coordinates share the assembly frame.
    """

    _volumes: tuple[_Volume, ...]
    digest: str

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(v.path for v in self._volumes)

    def _validate(self, surfaces=()):
        if not self._volumes or len(set(self.paths)) != len(self.paths):
            raise ValueError("expected nonempty geometry with distinct occurrence paths")
        validate_photon_regions((), [v.bounds for v in self._volumes], surfaces=surfaces)
        return [v.bounds.composition for v in self._volumes]

    def _charged_boxes(self, boxes, width_ang, height_ang, backend):
        """Physical feedback bodies in queue order. Validation: photon-charged-reentry"""
        return self._charged_layout(boxes, width_ang, height_ang, backend)[0]

    def _charged_layout(self, boxes, width_ang, height_ang, backend):
        """Use only exact oriented bodies, never their conservative envelopes.

        Validation: photon-charged-reentry, photon-charged-coupling
        """
        if backend != "cpu" or boxes or width_ang is not None or height_ang is not None:
            raise ValueError("charged assembly requires CPU without extra boxes or footprint")
        self._validate()
        bodies, owners = [], []
        for index, volume in enumerate(self._volumes):
            if volume.charged_parts:
                bodies.extend(factory() for factory in volume.charged_parts)
                owners.extend([index] * len(volume.charged_parts))
            else:
                bodies.append(volume.body("charged feedback", charged=True))
                owners.append(index)
        return tuple(bodies), tuple(owners)

    def _escape_solids(self, purpose):
        """Planar scoring needs the individual faces, including Boolean cutters."""
        self._validate()
        bodies = []
        for volume in self._volumes:
            if volume.facets is not None:
                bodies.append(volume.facets)
            elif volume.cylinder is not None:
                bodies.append(volume.cylinder())
            elif volume.box_expression is not None:
                bodies.append(volume.box_expression())
            else:
                bodies.append(volume.body(purpose))
        return tuple(bodies)

    def _check_materials(self, materials):
        if materials is None or tuple(materials) != tuple(v.material for v in self._volumes):
            raise ValueError("charged shell materials must match assembly occurrence order")

    def _event_paths(self, endpoints, incident, direction):
        """Return forward material lengths in Å for hard events.

        Require material immediately upstream along the incident track.
        PENELOPE-2024 §1.4 gives additive optical depth over visits, reducing to
        one chord for a convex emitter without filters.
        Validation: bremslib-radiative-event-spectrum
        """
        origins, backwards = _validate_rays(endpoints, -incident)
        _, rays = _validate_rays(origins, np.broadcast_to(direction, origins.shape))
        paths = np.zeros((len(origins), len(self._volumes)))
        for i, (p, back, ray) in enumerate(zip(origins / 1e7, backwards, rays, strict=True)):
            inside = False
            for j, volume in enumerate(self._volumes):
                upstream = list(volume.visits_mm(p, back))
                if upstream and _distances(upstream)[0, 0] == 0:
                    inside = True
                visits = list(volume.visits_mm(p, ray))
                if visits:
                    chords = _distances(visits)
                    paths[i, j] = np.sum(chords[:, 1] - chords[:, 0])
            if not inside:
                raise ValueError("hard-radiative event endpoint lies outside assembly material")
        return paths

    def _batch_visits(self, origins_mm, directions):
        for volume in self._volumes:
            yield [
                list(volume.visits_mm(p, d)) for p, d in zip(origins_mm, directions, strict=True)
            ]

    def first_interactions(self, origins, directions, energies_eV, uniforms):
        """Sample first photon interactions for N rays in Å with N pairs of uniforms.

        PENELOPE-2024 §1.4, piecewise homogeneous media. Each occurrence
        contributes mu times its total length in Å. Repeated intervals
        share one coefficient and one optical-depth draw across all regions.
        A single chord reduces to the ordinary homogeneous flight.
        Validation: assembly-photon-flights
        """
        origins, directions, energies, uniforms = _validate_flights(
            origins, directions, energies_eV, uniforms
        )
        starts, ends, regions = [], [], []
        for index, visits in enumerate(self._batch_visits(origins / 1e7, directions)):
            start, end = _visit_columns(visits)
            starts.append(start)
            ends.append(end)
            regions.extend([index] * start.shape[1])
        if not regions:
            empty = np.empty((len(origins), 0))
            return _interval_first_interactions(empty, empty, [], energies, uniforms)
        return _interval_first_interactions(
            np.concatenate(starts, axis=1),
            np.concatenate(ends, axis=1),
            [v.bounds.composition for v in self._volumes],
            energies,
            uniforms,
            visit_regions=regions,
        )


def _visit_columns(visits, *, minimum=0):
    count = max(minimum, max(map(len, visits), default=0))
    intervals = np.zeros((len(visits), count, 2))
    for i, row in enumerate(visits):
        if row:
            intervals[i, : len(row)] = _distances(row)
    return intervals[:, :, 0], intervals[:, :, 1]


def _distances(row):
    """Reject a lost chord or gap at the mm to Å boundary."""
    values = np.asarray(row, dtype=float) * 1e7
    if not np.isfinite(values).all() or values[0, 0] < 0 or np.any(np.diff(values.ravel()) <= 0):
        raise ValueError("unresolved photon chord or gap")
    return values
