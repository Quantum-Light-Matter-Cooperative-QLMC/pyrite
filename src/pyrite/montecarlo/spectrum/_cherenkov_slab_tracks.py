"""Internal CPU quadrature for first-pass slab optics on transported tracks.

The local-source approximation here is for investigating formation and
acceptance error against finite-slab fields. A formation-validity gate is
required before this calculation can be used in production.

Validation: cherenkov-optical-escape
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from ..._planar_geometry import PlanarPose
from ...materials.crystal import M_E_EV
from ...materials.optical_media import CherenkovMedium
from ._cherenkov_slab import (
    _check_downstream_rectangle,
    _cone_axes,
    _cone_face,
    _downstream_rectangle_hits,
    _first_pass_cone,
    _slab_point,
    _slab_size,
)
from .cherenkov import gated_refractive_index
from .cherenkov_tracks import (
    CherenkovTrackRows,
    CherenkovTrackSource,
    cherenkov_track_rows,
    cherenkov_track_source,
    row_cherenkov_yield,
)


@dataclass(frozen=True, eq=False)
class _SlabTrackTally:
    """First-pass node densities in photons/eV per incident primary.

    The four exclusive outcomes partition `source.photons_per_eV`.
    `aperture` counts the subset of downstream photons hitting the rectangle,
    before detector response. It is absent when no aperture is requested.
    """

    source: CherenkovTrackSource
    upstream: np.ndarray
    downstream: np.ndarray
    absorbed: np.ndarray
    retained: np.ndarray
    aperture: np.ndarray | None


def _beta_from_keV(kinetic_keV: np.ndarray | float) -> np.ndarray:
    gamma = 1 + kinetic_keV * (1e3 / M_E_EV)
    return np.asarray(np.sqrt((gamma - 1) * (gamma + 1)) / gamma)


def _emitting_end_fraction(start_keV: float, end_keV: float, index: float) -> float:
    if index <= 1:
        return 0.0
    threshold_keV = (index / np.sqrt((index - 1) * (index + 1)) - 1) * (M_E_EV / 1e3)
    if start_keV <= threshold_keV:
        return 0.0
    if end_keV >= threshold_keV:
        return 1.0
    return (start_keV - threshold_keV) / (start_keV - end_keV)


def _check_emitting_path(
    start: np.ndarray,
    end: np.ndarray,
    direction: np.ndarray,
    beta: float,
    index: float,
    size: np.ndarray,
) -> None:
    """Check both endpoints of the emitting interval using its widest cone.

    The signed side constraints in `_cone_face` are linear in emission
    position for a fixed photon direction. If the widest cone and its axis
    pass at both endpoints, their convex positive span covers all narrower
    cones. This also checks geometry between the quadrature nodes.

    Validation: cherenkov-optical-escape
    """
    u, c, sin_theta, basis = _cone_axes(direction, beta, index)
    # Midpoint-to-endpoint reconstruction can put a face point a few
    # FP64 ulps outside z=0 or z=thickness.
    tolerance = 16 * np.finfo(float).eps * max(size[2], np.linalg.norm(end - start))
    for position in (start, end):
        point = position.copy()
        if -tolerance <= point[2] <= size[2] + tolerance:
            point[2] = np.clip(point[2], 0, size[2])
        _slab_point(point, size)
        _cone_face(point, size, c * u, sin_theta * basis)


def _slab_track_tally(
    segments: Mapping[str, Any],
    medium: CherenkovMedium,
    energy_eV: np.ndarray,
    *,
    n_incident: int,
    size_mm: tuple[float, float, float],
    path_samples: int,
    azimuth_samples: int,
    aperture: tuple[PlanarPose, tuple[float, float]] | None = None,
) -> _SlabTrackTally:
    """Accumulate first-pass ray outcomes on midpoint rows in a single slab.

    Slab-local positions are converted from Å to mm. Per energy, split the
    emitting part of each linear-energy row into equal arclength cells.
    Weight each midpoint cone by the exact integrated Frank–Tamm yield of
    its cell (Geant4 Physics Reference Manual, Čerenkov Effect; the anchored
    linear-gamma integral in `row_cherenkov_yield`). Average the optical
    fractions over equally spaced midpoint azimuths in dphi/(2*pi).
    A zero-emission row contributes zero throughout. Path and azimuth
    resolution are explicit inputs for convergence studies.

    Validation: cherenkov-optical-escape
    """
    size = _slab_size(size_mm)
    if aperture is not None:
        _check_downstream_rectangle(*aperture, size[2])
    for count in (path_samples, azimuth_samples):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("Cherenkov path and azimuth sample counts must be positive integers")
    if np.any(np.asarray(segments["layer"]) != 0):
        raise ValueError("Cherenkov first-pass track scoring requires a single homogeneous slab")
    source = cherenkov_track_source(segments, medium, energy_eV, n_incident=n_incident)
    rows = cherenkov_track_rows(segments)
    indices = gated_refractive_index(
        source.energy_eV, medium.response, max_loss_tangent=medium.max_loss_tangent
    )
    totals = np.zeros((5, indices.size))
    phi = (np.arange(azimuth_samples) + 0.5) * (2 * np.pi / azimuth_samples)
    fraction_nodes = np.linspace(0, 1, path_samples + 1)

    for j, (energy, index) in enumerate(zip(source.energy_eV, indices, strict=True)):
        totals[:, j] = _score_node(
            rows, medium, size, size_mm, energy, index, fraction_nodes, phi, aperture
        )
    upstream, downstream, absorbed, retained, collected = totals / n_incident
    return _SlabTrackTally(
        source,
        upstream,
        downstream,
        absorbed,
        retained,
        collected if aperture is not None else None,
    )


def _score_node(
    rows: CherenkovTrackRows,
    medium: CherenkovMedium,
    size: np.ndarray,
    size_mm: tuple[float, float, float],
    energy: float,
    index: float,
    fraction_nodes: np.ndarray,
    phi: np.ndarray,
    aperture: tuple[PlanarPose, tuple[float, float]] | None,
) -> np.ndarray:
    """Integrate the optical factors times cell yield at one photon energy."""
    upstream = downstream = absorbed = retained = collected = 0.0
    for row in range(len(rows)):
        start_keV, end_keV = rows.kinetic_start_keV[row], rows.kinetic_end_keV[row]
        length_ang = rows.length_ang[row]
        stop = _emitting_end_fraction(start_keV, end_keV, index)
        if stop == 0 or length_ang == 0:
            continue

        start = rows.start_ang[row] * 1e-7
        direction = rows.direction[row]
        displacement = length_ang * 1e-7 * direction
        _check_emitting_path(
            start,
            start + stop * displacement,
            direction,
            float(_beta_from_keV(start_keV)),
            index,
            size,
        )
        edges = fraction_nodes * stop
        mids = (edges[:-1] + edges[1:]) / 2
        kinetic = start_keV + (end_keV - start_keV) * edges
        betas = _beta_from_keV((kinetic[:-1] + kinetic[1:]) / 2)
        yields = row_cherenkov_yield(
            kinetic[:-1] * 1e3,
            kinetic[1:] * 1e3,
            np.diff(edges) * (length_ang * 1e-10),
            [rows.charge[row]],
            [index],
        )[:, 0]

        for t, beta, emitted in zip(mids, betas, yields, strict=True):
            if emitted == 0:
                continue
            rays = _first_pass_cone(
                medium,
                size_mm=size_mm,
                point_mm=start + t * displacement,
                velocity_direction=direction,
                beta=beta,
                energy_eV=energy,
                azimuth_rad=phi,
            )
            escaped = rays.escaped
            escape = emitted * np.mean(escaped)
            if rays.downstream:
                downstream += escape
            else:
                upstream += escape
            absorbed += emitted * np.mean(rays.absorbed)
            retained += emitted * np.mean(rays.retained)
            if aperture is not None:
                hits = _downstream_rectangle_hits(rays, *aperture, exit_z_mm=size[2])
                collected += emitted * np.mean(escaped * hits)
    return np.array([upstream, downstream, absorbed, retained, collected])
