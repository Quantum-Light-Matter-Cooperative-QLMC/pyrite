"""Factorized planar-detector (per-pixel) results attached to :class:`~pyrite.Result`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from .._util.arrays import readonly_array as _readonly_array
from ..instrument import PlanarDetector
from .spectral_support import _checked_bin_edges

if TYPE_CHECKING:
    from pint import Quantity

    from ..instrument import Acquisition, AcquisitionBatch
    from ..instrument.geometry import PixelRays
    from .quantified_spatial import QuantifiedSpatialImage, QuantifiedSpatialSpectrum

#: Spatial result components. ``*_total`` adds characteristic, channeling and transition radiation.
COMPONENTS = (
    "cxr",
    "brem",
    "coherent",
    "characteristic",
    "channeling",
    "transition",
    "cxr_total",
    "coherent_total",
)


def _combined_sampling(parts: Sequence[SpectralFactors]) -> tuple[str | None, np.ndarray | None]:
    """Sampling of a sum, matching :meth:`~pyrite.results.Result.combined_cxr`."""
    if any(part.sampling is None for part in parts):
        return None, None
    edges = parts[0].bin_edges_eV
    if edges is not None and all(
        part.sampling == "bin-mean"
        and part.bin_edges_eV is not None
        and np.array_equal(part.bin_edges_eV, edges)
        for part in parts
    ):
        return "bin-mean", edges
    return ("nodes" if all(part.sampling == "nodes" for part in parts) else "mixed"), None


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return int(value)


@dataclass(frozen=True)
class PixelRayMap:
    """Store shared pixel geometry for factorized photon scoring.

    Parameters
    ----------
    tile_index
        Integer array ``(ny, nx)`` mapping every pixel to an angular tile.
    solid_angle_sr
        Positive per-pixel solid angle in sr with shape ``(ny, nx)``.
    path_length_mm
        Filter chords for the reference origin, shape ``(ny, nx, n_filter)``.
    source_weights_sr, source_paths_mm
        For finite-source slit scoring only, per-origin weighted solid angles
        and actual chords. Each has an extra leading source axis. Each origin
        occupies a consecutive block of angular tiles in the spectral factors.
        The sum over source weights is ``solid_angle_sr``.

    Notes
    -----
    Inputs are converted to read-only NumPy arrays.
    """

    tile_index: np.ndarray
    solid_angle_sr: np.ndarray
    path_length_mm: np.ndarray
    source_weights_sr: np.ndarray | None = None
    source_paths_mm: np.ndarray | None = None

    def __post_init__(self) -> None:
        tile_index = _readonly_array(self.tile_index, dtype=np.int64)
        solid_angle = _readonly_array(self.solid_angle_sr, dtype=float)
        paths = _readonly_array(self.path_length_mm, dtype=float)
        if tile_index.ndim != 2:
            raise ValueError("tile_index must be two-dimensional")
        if solid_angle.shape != tile_index.shape:
            raise ValueError("solid_angle_sr must match tile_index")
        if paths.shape[:2] != tile_index.shape or paths.ndim != 3:
            raise ValueError("path_length_mm must have shape (ny, nx, n_filter)")
        if np.any(tile_index < 0):
            raise ValueError("tile_index must be non-negative")
        if not np.all(np.isfinite(solid_angle)) or np.any(solid_angle <= 0.0):
            raise ValueError("solid_angle_sr must contain finite positive values")
        if not np.all(np.isfinite(paths)) or np.any(paths < 0.0):
            raise ValueError("path_length_mm must contain finite non-negative values")
        object.__setattr__(self, "tile_index", tile_index)
        object.__setattr__(self, "solid_angle_sr", solid_angle)
        object.__setattr__(self, "path_length_mm", paths)
        if self.source_weights_sr is not None or self.source_paths_mm is not None:
            self._validate_source()

    def _validate_source(self) -> None:
        if self.source_weights_sr is None or self.source_paths_mm is None:
            raise ValueError("finite source requires both weights and paths")
        weights = _readonly_array(self.source_weights_sr, dtype=float)
        chords = _readonly_array(self.source_paths_mm, dtype=float)
        if weights.ndim != 3 or weights.shape[1:] != self.tile_index.shape:
            raise ValueError("source_weights_sr must have shape (n_source, ny, nx)")
        if chords.shape != (len(weights), *self.path_length_mm.shape):
            raise ValueError("source_paths_mm must include the same source and filter axes")
        if not np.all(np.isfinite(chords)) or np.any(chords < 0):
            raise ValueError("source paths must be finite and nonnegative")
        if np.any(weights < 0) or not np.allclose(
            weights.sum(axis=0), self.solid_angle_sr, rtol=1e-12, atol=0
        ):
            raise ValueError("source weights must be nonnegative and sum to solid_angle_sr")
        object.__setattr__(self, "source_weights_sr", weights)
        object.__setattr__(self, "source_paths_mm", chords)

    @property
    def _tile_count(self) -> int:
        sources = 1 if self.source_weights_sr is None else len(self.source_weights_sr)
        return sources * (int(np.max(self.tile_index)) + 1)


@dataclass(frozen=True)
class SpectralFactors:
    """Store tile spectra and filters without an eager pixel-energy cube.

    Parameters
    ----------
    energy_eV
        One-dimensional photon-energy coordinate in eV.
    intrinsic_by_tile
        Pre-filter source density with shape ``(n_tile, n_energy)`` in photons
        per incident electron per eV per sr. Pixel solid angle, filter
        transmission, and detector response have not been applied.
    mu_by_filter_inv_mm
        Linear attenuation coefficients with shape ``(n_filter, n_energy)`` in
        inverse mm; ``+inf`` marks an energy at which the filter is opaque.
    sampling
        Producer-declared meaning of each energy value, as on
        :class:`~pyrite.results.SpectralDensity`: ``nodes``, ``bin-mean`` or
        ``mixed``. ``None`` means a legacy stored CXR factor has no declaration;
        numeric scoring remains available, but quantification requires a
        resolved source plan. Sampling does not affect scientific identities.
    bin_edges_eV
        Native bin edges in eV, required for and only for ``bin-mean``.
    """

    energy_eV: np.ndarray
    intrinsic_by_tile: np.ndarray
    mu_by_filter_inv_mm: np.ndarray
    sampling: str | None = "nodes"
    bin_edges_eV: np.ndarray | None = None

    def __post_init__(self) -> None:
        energy = _readonly_array(self.energy_eV, dtype=float)
        intrinsic = _readonly_array(self.intrinsic_by_tile, dtype=float)
        coefficient = _readonly_array(self.mu_by_filter_inv_mm, dtype=float)
        if energy.ndim != 1 or energy.size == 0:
            raise ValueError("energy_eV must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(energy)) or np.any(energy < 0.0):
            raise ValueError("energy_eV must contain finite non-negative values")
        if intrinsic.ndim != 2 or intrinsic.shape[1] != energy.size:
            raise ValueError("intrinsic_by_tile must have shape (n_tile, n_energy)")
        if coefficient.ndim != 2 or coefficient.shape[1] != energy.size:
            raise ValueError("mu_by_filter_inv_mm must have shape (n_filter, n_energy)")
        if not np.all(np.isfinite(intrinsic)):
            raise ValueError("intrinsic_by_tile must contain finite values")
        if np.any(np.isnan(coefficient)) or np.any(coefficient < 0.0):
            raise ValueError(
                "mu_by_filter_inv_mm must contain non-negative values (+inf marks an opaque energy)"
            )
        object.__setattr__(self, "energy_eV", energy)
        object.__setattr__(self, "intrinsic_by_tile", intrinsic)
        object.__setattr__(self, "mu_by_filter_inv_mm", coefficient)
        if self.sampling is None and self.bin_edges_eV is not None:
            raise ValueError("unknown sampling cannot carry bin edges")
        edges = (
            None
            if self.sampling is None
            else _checked_bin_edges(self.sampling, self.bin_edges_eV, energy.size)
        )
        object.__setattr__(self, "bin_edges_eV", edges)


@dataclass(frozen=True)
class PixelMetadata:
    """Per-pixel geometry and filter factors for a pixel selection.

    Every array's first axis follows ``coordinates``. Lab-frame vectors use
    the source at the origin with ``+z`` along the beam; polar angle is
    measured from ``+z`` and azimuth from ``+x`` toward ``+y``. Detector-local
    positions are the pixel-centre offsets along the pose ``x``/``y`` axes.

    Parameters
    ----------
    coordinates
        ``(n_pixel, 2)`` integer ``(row, column)`` pairs.
    local_position_mm
        ``(n_pixel, 2)`` detector-local ``(x, y)`` pixel-centre offsets in mm.
    center_mm
        ``(n_pixel, 3)`` lab-frame pixel centres in mm.
    direction_lab
        ``(n_pixel, 3)`` unit source-to-pixel-centre directions.
    polar_deg, azimuth_deg
        ``(n_pixel,)`` lab polar and azimuth angles of ``direction_lab``.
    distance_mm
        ``(n_pixel,)`` source-to-pixel-centre distance in mm.
    solid_angle_sr
        ``(n_pixel,)`` scored pixel solid angle in sr.
    tile_index
        ``(n_pixel,)`` angular tile containing the pixel. For a finite source
        this index is local to each origin's block. Otherwise it selects the
        nearest spectrum or one of up to four blended tiles.
    tile_direction_lab
        ``(n_pixel, 3)`` representative tile direction, or ``None`` when the
        result has multiple origins or does not retain tile directions.
    path_length_mm
        ``(n_pixel, n_filter)`` filter path lengths in mm, in filter order.

    Notes
    -----
    Semantic properties ``local_position``, ``center``, ``polar``, ``azimuth``,
    ``distance``, ``solid_angle`` and ``path_length`` return fresh Pint quantities
    in mm, degrees or sr. Convert their display units with ``.to(...)``.
    Each read-back copies its array; modifying it cannot alter this metadata.
    Directions, coordinates and tile indices remain numeric geometric labels.
    Quantity access does not rescore geometry, apply acceptance, or change
    numeric storage. Pint loads only when a quantity property is accessed.
    """

    coordinates: np.ndarray
    local_position_mm: np.ndarray
    center_mm: np.ndarray
    direction_lab: np.ndarray
    polar_deg: np.ndarray
    azimuth_deg: np.ndarray
    distance_mm: np.ndarray
    solid_angle_sr: np.ndarray
    tile_index: np.ndarray
    tile_direction_lab: np.ndarray | None
    path_length_mm: np.ndarray

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value is not None:
                object.__setattr__(self, name, _readonly_array(value))

    @property
    def local_position(self) -> Quantity:
        """Fresh detector-local pixel-centre offsets, shape (pixel, 2), in mm."""
        from ..units import Q_

        return Q_(self.local_position_mm.copy(), "mm")

    @property
    def center(self) -> Quantity:
        """Fresh lab-frame pixel centres, shape (pixel, 3), in mm."""
        from ..units import Q_

        return Q_(self.center_mm.copy(), "mm")

    @property
    def polar(self) -> Quantity:
        """Fresh lab polar angles from the beam (+z), shape (pixel,), in degrees."""
        from ..units import Q_

        return Q_(self.polar_deg.copy(), "degree")

    @property
    def azimuth(self) -> Quantity:
        """Fresh lab azimuths from +x toward +y, shape (pixel,), in degrees."""
        from ..units import Q_

        return Q_(self.azimuth_deg.copy(), "degree")

    @property
    def distance(self) -> Quantity:
        """Fresh source-to-pixel-centre distances, shape (pixel,), in mm."""
        from ..units import Q_

        return Q_(self.distance_mm.copy(), "mm")

    @property
    def solid_angle(self) -> Quantity:
        """Fresh scored pixel acceptances, shape (pixel,), in sr."""
        from ..units import Q_

        return Q_(self.solid_angle_sr.copy(), "sr")

    @property
    def path_length(self) -> Quantity:
        """Fresh filter paths, shape (pixel, filter), in mm and filter order."""
        from ..units import Q_

        return Q_(self.path_length_mm.copy(), "mm")


@dataclass(frozen=True)
class SpatialResult:
    """Provide lazy spatial scoring from factorized planar-detector data.

    Parameters
    ----------
    ray_map
        Shared pixel solid angles, angular-tile indices, and filter path lengths.
    cxr, brem
        Pre-filter line and continuum source factors.
    detector
        Physical detector used for geometry and optional measured response.
    coherent_cxr
        Optional coherent line factors, available for coherent calculations.
    characteristic
        Optional characteristic-radiation factors. ``line`` and
        ``coherent_cxr`` exclude it; the ``"cxr_total"`` and
        ``"coherent_total"`` components add it.
    channeling
        Optional planar channeling-radiation factors on the line grid,
        combined like ``characteristic``.
    transition
        Optional transition-radiation factors on the line grid (#103),
        combined like ``characteristic``.
    tile_directions_lab
        Optional representative unit direction per angular tile with shape
        ``(n_tile, 3)`` in the lab frame; required to persist the result.
    reconstruction
        :class:`~pyrite.instrument.PixelScorer` reconstruction mode.
        ``"nearest_tile"`` gives each pixel its tile's intrinsic spectrum;
        ``"bilinear_tile"`` blends neighbouring tiles and requires
        ``tile_directions_lab`` and a pixelated detector.
    optical
        The result's separate optical grid, spectra and calibrated pulse for
        one unpixelated window. Its collection already includes acceptance
        and is independent of all per-pixel X-ray operations.
    """

    ray_map: PixelRayMap
    cxr: SpectralFactors
    brem: SpectralFactors
    detector: PlanarDetector
    coherent_cxr: SpectralFactors | None = None
    characteristic: SpectralFactors | None = None
    channeling: SpectralFactors | None = None
    tile_directions_lab: np.ndarray | None = None
    reconstruction: str = "nearest_tile"
    transition: SpectralFactors | None = None
    optical: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        from ..instrument.model import RECONSTRUCTIONS

        if self.reconstruction not in RECONSTRUCTIONS:
            raise ValueError(
                "reconstruction must be one of " + ", ".join(map(repr, RECONSTRUCTIONS))
            )
        if self.reconstruction == "bilinear_tile" and self.tile_directions_lab is None:
            raise ValueError("bilinear_tile reconstruction requires tile_directions_lab")
        if self.ray_map.source_weights_sr is not None and self.reconstruction != "nearest_tile":
            raise ValueError("source quadrature requires nearest_tile reconstruction")
        if self.tile_directions_lab is not None:
            directions = _readonly_array(self.tile_directions_lab, dtype=float)
            n_tile = self.ray_map._tile_count
            if directions.shape != (n_tile, 3):
                raise ValueError("tile_directions_lab must have shape (n_tile, 3)")
            if not np.all(np.isfinite(directions)):
                raise ValueError("tile_directions_lab must contain finite values")
            object.__setattr__(self, "tile_directions_lab", directions)
        for name in ("cxr", "brem"):
            factor = getattr(self, name)
            if not isinstance(factor, SpectralFactors):
                raise TypeError(f"{name} must be SpectralFactors")
            self._validate_factor(factor)
        if self.coherent_cxr is not None:
            if not isinstance(self.coherent_cxr, SpectralFactors):
                raise TypeError("coherent_cxr must be SpectralFactors or None")
            self._validate_factor(self.coherent_cxr)
        for name in ("characteristic", "channeling", "transition"):
            factor = getattr(self, name)
            if factor is not None:
                if not isinstance(factor, SpectralFactors):
                    raise TypeError(f"{name} must be SpectralFactors or None")
                self._validate_factor(factor)
        if not isinstance(self.detector, PlanarDetector):
            raise TypeError("detector must be a PlanarDetector")
        if self.optical is not None:
            self._validate_optical()

    def _validate_optical(self):
        from ..montecarlo.spectrum._cherenkov_accounting import require_optical_ownership

        if (
            self.detector.pixels is not None
            or self.detector.response is not None
            or self.shape != (1, 1)
            or self.ray_map.path_length_mm.shape[2]
        ):
            raise ValueError("optical scoring requires one unfiltered, unpixelated window")
        axes = {}
        for name in ("cxr", "brem", "coherent_cxr", "characteristic", "channeling"):
            factor = getattr(self, name)
            if factor is not None:
                axes[name] = factor.energy_eV
                if factor.bin_edges_eV is not None:
                    axes[name + "_bin_edges_eV"] = factor.bin_edges_eV
        require_optical_ownership({}, {"spec_transition": self.transition}, spectral_axes=axes)

    def _validate_factor(self, factor: SpectralFactors) -> None:
        n_tile = self.ray_map._tile_count
        if factor.intrinsic_by_tile.shape[0] != n_tile:
            raise ValueError("spectral tile count must match ray_map.tile_index")
        if factor.mu_by_filter_inv_mm.shape[0] != self.ray_map.path_length_mm.shape[2]:
            raise ValueError("spectral filter count must match ray_map.path_length_mm")

    @cached_property
    def _rays(self) -> PixelRays:
        from ..instrument.geometry import planar_detector_rays

        rays = planar_detector_rays(self.detector)
        if rays.shape != self.ray_map.tile_index.shape:
            raise ValueError("detector pixel grid does not match ray_map")
        return rays

    @cached_property
    def _blend(self) -> tuple[np.ndarray, np.ndarray]:
        from ..instrument.geometry import angular_tile_weights

        tile_index = self.ray_map.tile_index
        n_tile = int(np.max(tile_index)) + 1
        n_column = int(tile_index[0, -1]) + 1
        angular_shape = (n_tile // n_column, n_column)
        assert self.tile_directions_lab is not None
        tile, weight = angular_tile_weights(self.detector, self.tile_directions_lab, angular_shape)
        if tile.shape[:2] != tile_index.shape:
            raise ValueError("detector pixel grid does not match ray_map")
        return tile, weight

    @property
    def shape(self) -> tuple[int, int]:
        """Detector pixel-grid shape ``(ny, nx)``."""
        return self.ray_map.tile_index.shape  # type: ignore[return-value]

    def pixel_metadata(self, *, pixels=None, region=None) -> PixelMetadata:
        """Return geometry and filter factors for selected pixels.

        For a finite source, positions, directions and paths refer to the
        target reference point. Solid angle is source-averaged and no single
        tile direction represents the contributing rays. Each source uses
        the same local tile index within its block.

        Reference geometry is recomputed from ``detector``. Solid angles
        come from the stored ``ray_map``, including any source weights.

        Parameters
        ----------
        pixels
            Iterable of ``(row, column)`` pixel coordinates. Mutually exclusive
            with ``region``.
        region
            ``(row_slice, column_slice)`` selection. Mutually exclusive with
            ``pixels``.
        """
        coordinates = self._coordinates(pixels=pixels, region=region)
        rows, columns = coordinates.T
        rays = self._rays
        pixel_grid = self.detector.pixels
        ny, nx = self.shape
        if pixel_grid is None:
            local = np.zeros((rows.size, 2))
        else:
            pitch_y, pitch_x = pixel_grid.pitch_mm
            local = np.column_stack(
                ((columns - (nx - 1) / 2.0) * pitch_x, (rows - (ny - 1) / 2.0) * pitch_y)
            )
        direction = rays.directions_lab[rows, columns]
        tile = self.ray_map.tile_index[rows, columns]
        return PixelMetadata(
            coordinates=coordinates,
            local_position_mm=local,
            center_mm=rays.centers_mm[rows, columns],
            direction_lab=direction,
            polar_deg=np.degrees(np.arccos(np.clip(direction[:, 2], -1.0, 1.0))),
            azimuth_deg=np.degrees(np.arctan2(direction[:, 1], direction[:, 0])),
            distance_mm=rays.distance_mm[rows, columns],
            solid_angle_sr=self.ray_map.solid_angle_sr[rows, columns],
            tile_index=tile,
            tile_direction_lab=(
                None
                if self.tile_directions_lab is None or self.ray_map.source_weights_sr is not None
                else self.tile_directions_lab[tile]
            ),
            path_length_mm=self.ray_map.path_length_mm[rows, columns],
        )

    def filter_coverage(self) -> np.ndarray:
        """Return whether any contributing centre ray crosses each filter."""
        if self.ray_map.source_paths_mm is not None:
            return np.any(self.ray_map.source_paths_mm > 0, axis=0)
        return self.ray_map.path_length_mm > 0.0

    def _energy_node(self, energy_eV: float, component: str) -> int:
        grid = self._factor(component).energy_eV
        energy = float(energy_eV)
        if not np.isfinite(energy):
            raise ValueError("energy_eV must be finite")
        if not grid[0] <= energy <= grid[-1]:
            raise ValueError(
                f"energy_eV {energy:g} is outside the {component} grid "
                f"[{grid[0]:g}, {grid[-1]:g}] eV"
            )
        return int(np.argmin(np.abs(grid - energy)))

    def energy_node(self, energy_eV: float, *, component: str = "cxr") -> float:
        """Return the stored energy node in eV nearest ``energy_eV`` on a component grid.

        Raises
        ------
        ValueError
            If ``energy_eV`` is not finite or lies outside that grid.
        """
        return float(self._factor(component).energy_eV[self._energy_node(energy_eV, component)])

    def transmission_image(self, energy_eV: float, *, component: str = "cxr") -> np.ndarray:
        """Return ``(ny, nx)`` primary filter transmission at one energy node.

        ``energy_eV`` selects the nearest sample of the component's energy
        grid (:meth:`energy_node`); attenuation coefficients are stored only
        at those nodes, so no value is interpolated, and an energy outside the
        grid is rejected rather than snapped to its end. Uncovered pixels and
        the no-filter case are 1. For a finite source, return geometric
        transmission weighted by source probability and pixel solid angle,
        independent of the intrinsic angular spectrum.
        """
        from ..instrument import primary_transmission

        factor = self._factor(component)
        node = self._energy_node(energy_eV, component)
        if self.ray_map.source_weights_sr is not None:
            assert self.ray_map.source_paths_mm is not None
            transmissions = primary_transmission(
                self.ray_map.source_paths_mm, factor.mu_by_filter_inv_mm[:, node : node + 1]
            )[..., 0]
            weighted = self.ray_map.source_weights_sr * transmissions
            return weighted.sum(axis=0) / self.ray_map.solid_angle_sr
        return primary_transmission(
            self.ray_map.path_length_mm, factor.mu_by_filter_inv_mm[:, node : node + 1]
        )[..., 0]

    def _factor(self, component: str) -> SpectralFactors:
        if component == "cxr":
            return self.cxr
        if component == "brem":
            return self.brem
        if component == "coherent":
            if self.coherent_cxr is None:
                raise ValueError("coherent CXR spectrum is not available")
            return self.coherent_cxr
        if component == "characteristic":
            if self.characteristic is None:
                raise ValueError("characteristic CXR spectrum is not available")
            return self.characteristic
        if component == "channeling":
            if self.channeling is None:
                raise ValueError("channeling radiation spectrum is not available")
            return self.channeling
        if component == "transition":
            if self.transition is None:
                raise ValueError("transition radiation spectrum is not available")
            return self.transition
        if component in {"cxr_total", "coherent_total"}:
            parts = self._total_parts(component)
            base = parts[0]
            if len(parts) == 1:
                return base
            # Every factor shares the line grid and attenuation, so the
            # pre-filter densities add tile by tile.
            intrinsic = base.intrinsic_by_tile
            for extra in parts[1:]:
                intrinsic = intrinsic + extra.intrinsic_by_tile
            return SpectralFactors(
                base.energy_eV, intrinsic, base.mu_by_filter_inv_mm, *_combined_sampling(parts)
            )
        raise ValueError(f"component must be one of {', '.join(map(repr, COMPONENTS))}")

    def _total_parts(self, component: str) -> tuple[SpectralFactors, ...]:
        extras = (self.characteristic, self.channeling, self.transition)
        base = self._factor(component.removesuffix("_total"))
        return (base, *(extra for extra in extras if extra is not None))

    def _sampling(self, component: str) -> tuple[str, np.ndarray | None]:
        """Declared unmeasured sampling, without materializing a combined factor."""
        parts = (
            self._total_parts(component)
            if component in {"cxr_total", "coherent_total"}
            else (self._factor(component),)
        )
        sampling, edges = _combined_sampling(parts)
        if sampling is None:
            raise ValueError(
                "legacy CXR sampling is unavailable; reuse through a resolved ObservationPlan "
                "or regenerate the observation from its source"
            )
        return sampling, edges

    def _coordinates(self, *, pixels, region) -> np.ndarray:
        if (pixels is None) == (region is None):
            raise ValueError("provide exactly one of pixels or region")
        ny, nx = self.ray_map.tile_index.shape
        if region is not None:
            if (
                not isinstance(region, tuple)
                or len(region) != 2
                or not all(isinstance(part, slice) for part in region)
            ):
                raise TypeError("region must be a (row_slice, column_slice) tuple")
            rows = np.arange(ny)[region[0]]
            columns = np.arange(nx)[region[1]]
            yy, xx = np.meshgrid(rows, columns, indexing="ij")
            coordinates = np.column_stack((yy.ravel(), xx.ravel()))
        elif isinstance(pixels, np.ndarray) and pixels.dtype.kind in "iu":
            # Integer arrays (the chunked image paths) need no per-element check.
            if pixels.ndim != 2 or pixels.shape[1] != 2:
                raise ValueError("pixels must have shape (n_pixel, 2)")
            coordinates = pixels.astype(np.int64, copy=False)
        else:
            try:
                raw_coordinates = np.asarray(tuple(pixels), dtype=object)
            except TypeError as exc:
                raise TypeError("pixels must be an iterable of (row, column) pairs") from exc
            if raw_coordinates.ndim != 2 or raw_coordinates.shape[1] != 2:
                raise ValueError("pixels must have shape (n_pixel, 2)")
            if any(
                isinstance(value, bool) or not isinstance(value, Integral)
                for value in raw_coordinates.ravel()
            ):
                raise TypeError("pixel coordinates must be integers")
            coordinates = raw_coordinates.astype(np.int64)
        if coordinates.size and (
            np.any(coordinates[:, 0] < 0)
            or np.any(coordinates[:, 0] >= ny)
            or np.any(coordinates[:, 1] < 0)
            or np.any(coordinates[:, 1] >= nx)
        ):
            raise IndexError("pixel coordinate is outside the detector grid")
        if not coordinates.size:
            raise ValueError("pixel selection must not be empty")
        return coordinates

    def _source_spectra(self, factor, rows, columns):
        """Sum w_i Ω_ip I_ik(E) exp(-μ(E)·ℓ_ip) at fixed pixels p.

        Reuse one pixel chunk per source node. Neither the chord nor the
        direction may be averaged ahead of attenuation and spectral scoring.
        At a single unit-weight origin this reduces to the centre-ray rule.

        Validation: slit-finite-source-kernel
        """
        from ..instrument import primary_transmission

        rays = self.ray_map
        assert rays.source_weights_sr is not None and rays.source_paths_mm is not None
        count = factor.intrinsic_by_tile.shape[0] // len(rays.source_weights_sr)
        tile = rays.tile_index[rows, columns]
        spectra = np.zeros((len(rows), len(factor.energy_eV)))
        for i, (weight, chords) in enumerate(
            zip(rays.source_weights_sr, rays.source_paths_mm, strict=True)
        ):
            transmission = primary_transmission(chords[rows, columns], factor.mu_by_filter_inv_mm)
            spectra += (
                factor.intrinsic_by_tile[tile + i * count]
                * weight[rows, columns, None]
                * transmission
            )
        return spectra

    def _materialize(self, factor: SpectralFactors, coordinates: np.ndarray) -> np.ndarray:
        """Validation: pixel-angular-interpolation"""
        from ..instrument import primary_transmission

        rows, columns = coordinates.T
        if self.ray_map.source_weights_sr is not None:
            return self._source_spectra(factor, rows, columns)
        paths = self.ray_map.path_length_mm[rows, columns]
        transmission = primary_transmission(paths, factor.mu_by_filter_inv_mm)
        if self.reconstruction == "bilinear_tile":
            # Validation: pixel-angular-interpolation
            tiles, weights = self._blend
            tile, weight = tiles[rows, columns], weights[rows, columns]
            intrinsic = np.einsum("pk,pke->pe", weight, factor.intrinsic_by_tile[tile])
        else:
            intrinsic = factor.intrinsic_by_tile[self.ray_map.tile_index[rows, columns]]
        return intrinsic * self.ray_map.solid_angle_sr[rows, columns, None] * transmission

    def spectra(
        self,
        *,
        pixels=None,
        region=None,
        component: str = "cxr",
        measured: bool = False,
        fwhm_eV: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Materialize selected accepted-flux spectra.

        Parameters
        ----------
        pixels
            Iterable of ``(row, column)`` pixel coordinates. Mutually exclusive
            with ``region``.
        region
            ``(row_slice, column_slice)`` selection. Mutually exclusive with
            ``pixels``.
        component
            One of :data:`COMPONENTS`. ``"cxr"`` and ``"coherent"`` exclude
            characteristic, channeling and transition radiation; ``"cxr_total"`` and
            ``"coherent_total"`` include both when present.
        measured
            Apply the detector response after geometric scoring.
        fwhm_eV
            Optional response-resolution override in eV.

        Returns
        -------
        energy_eV, spectra
            Photon-energy coordinate and an ``(n_pixel, n_energy)`` array in
            photons per incident electron per eV.
        """
        factor = self._factor(component)
        coordinates = self._coordinates(pixels=pixels, region=region)
        spectra = self._materialize(factor, coordinates)
        if measured:
            spectra = np.stack(
                [
                    np.asarray(
                        self.detector.score(factor.energy_eV, spectrum, fwhm_eV=fwhm_eV, scale=1.0)
                    )
                    for spectrum in spectra
                ]
            )
            if spectra.shape[1:] != (factor.energy_eV.size,):
                raise ValueError("detector response must preserve the requested energy grid")
        return factor.energy_eV, spectra

    def row_spectra(
        self, *, component: str = "cxr", pixel_chunk: int = 1024
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sum accepted photon spectra over columns, keeping each detector row.

        For a slit-plane detector, align local x across the opening and y
        along it. Each pixel contributes its own solid angle and transmission
        before summation. No sensor response or exposure is applied.

        Parameters
        ----------
        component
            One of :data:`COMPONENTS`, as in :meth:`spectra`.
        pixel_chunk
            Positive maximum number of pixel spectra materialized at once.

        Returns
        -------
        energy_eV, spectra
            Native photon energies in eV and an ``(ny, n_energy)`` array in
            photons per incident electron per eV. Summation preserves the
            component's energy sampling and the detector's row order.
        """
        chunk = _positive_integer("pixel_chunk", pixel_chunk)
        factor = self._factor(component)
        ny, nx = self.shape
        spectra = np.zeros((ny, factor.energy_eV.size))
        for start in range(0, ny * nx, chunk):
            flat = np.arange(start, min(start + chunk, ny * nx))
            rows, columns = np.unravel_index(flat, (ny, nx))
            pixels = self._materialize(factor, np.column_stack((rows, columns)))
            np.add.at(spectra, rows, pixels)
        return factor.energy_eV, spectra

    def quantify_spectra(
        self,
        *,
        pixels=None,
        region=None,
        component: str = "cxr",
        measured: bool = False,
        fwhm_eV: float | None = None,
    ) -> QuantifiedSpatialSpectrum:
        """Return detached physical quantities for explicitly selected pixels.

        The ``(pixel, photon_energy)`` result contains the same
        solid-angle-accepted per-primary spectra as :meth:`spectra`. The Pint
        density is per energy, **not** per steradian. Use ``to_energy()`` to
        convert nodes, native bin edges and density together, without rerunning
        detector response. Pixel selections are required; no full-detector cube
        is materialized.

        ``sampling`` is the component's declared convention; a sum of
        conventions is ``mixed``. ``measured=True`` always reports ``nodes``:
        the response contract reads and returns density at the energy
        coordinates, so native bin edges do not describe its output.
        """
        from .quantified_spatial import QuantifiedSpatialSpectrum

        coordinates = self._coordinates(pixels=pixels, region=region)
        energy, density = self.spectra(
            pixels=coordinates, component=component, measured=measured, fwhm_eV=fwhm_eV
        )
        sampling, edges = ("nodes", None) if measured else self._sampling(component)
        return QuantifiedSpatialSpectrum(
            energy,
            density,
            coordinates,
            component,
            measured,
            fwhm_eV,
            sampling=cast(Literal["nodes", "bin-mean", "mixed"], sampling),
            _bin_edges_eV=edges,
        )

    def image(
        self,
        energy_range_eV: tuple[float, float],
        *,
        component: str = "cxr",
        measured: bool = False,
        fwhm_eV: float | None = None,
        pixel_chunk: int = 1024,
    ) -> np.ndarray:
        """Integrate an energy window into a detector image.

        Parameters
        ----------
        energy_range_eV
            Finite increasing ``(low, high)`` bounds in eV, inclusive.
        component
            One of :data:`COMPONENTS`. ``"cxr"`` and ``"coherent"`` exclude
            characteristic, channeling and transition radiation; ``"cxr_total"`` and
            ``"coherent_total"`` include both when present.
        measured
            Apply detector response before integration.
        fwhm_eV
            Optional response-resolution override in eV.
        pixel_chunk
            Positive maximum pixels materialized per working chunk.

        Returns
        -------
        numpy.ndarray
            ``(ny, nx)`` accepted photons per incident electron.
        """
        chunk = _positive_integer("pixel_chunk", pixel_chunk)
        factor = self._factor(component)
        low, high = map(float, energy_range_eV)
        if not np.isfinite(low) or not np.isfinite(high) or low >= high:
            raise ValueError("energy_range_eV must be a finite increasing pair")
        selected = (factor.energy_eV >= low) & (factor.energy_eV <= high)
        if np.count_nonzero(selected) < 2:
            raise ValueError("energy window must contain at least two energy samples")
        ny, nx = self.ray_map.tile_index.shape
        image = np.empty(ny * nx, dtype=float)
        flat = np.arange(ny * nx)
        for start in range(0, flat.size, chunk):
            chosen = flat[start : start + chunk]
            coordinates = np.column_stack(np.unravel_index(chosen, (ny, nx)))
            spectra = self._materialize(factor, coordinates)
            if measured:
                spectra = np.stack(
                    [
                        np.asarray(
                            self.detector.score(
                                factor.energy_eV,
                                spectrum,
                                fwhm_eV=fwhm_eV,
                                scale=1.0,
                            )
                        )
                        for spectrum in spectra
                    ]
                )
                if spectra.shape[1:] != (factor.energy_eV.size,):
                    raise ValueError("detector response must preserve the requested energy grid")
            image[chosen] = np.trapezoid(spectra[:, selected], factor.energy_eV[selected], axis=1)
        return image.reshape(ny, nx)

    def quantify_image(
        self,
        energy_range_eV: tuple[float, float],
        *,
        component: str = "cxr",
        measured: bool = False,
        fwhm_eV: float | None = None,
        pixel_chunk: int = 1024,
    ) -> QuantifiedSpatialImage:
        """Return detached per-primary photon yields integrated over a window.

        Uses the same numeric integration and pixel chunks as :meth:`image`.
        ``photon_yield`` has axes ``(pixel_row, pixel_column)`` and no energy
        density or per-steradian factor. The reported window can be converted
        with ``to_energy()``, without recomputing the image or response.
        This is not a detector-acquisition count image.
        """
        from .quantified_spatial import QuantifiedSpatialImage

        values = self.image(
            energy_range_eV,
            component=component,
            measured=measured,
            fwhm_eV=fwhm_eV,
            pixel_chunk=pixel_chunk,
        )
        window = np.asarray(energy_range_eV, dtype=float)
        return QuantifiedSpatialImage(values, window, component, measured, fwhm_eV)

    def average_density(self, component: str, *, pixel_chunk: int = 1024) -> np.ndarray:
        """Return the solid-angle-weighted detector-average density.

        Parameters
        ----------
        component
            One of :data:`COMPONENTS`. ``"cxr"`` and ``"coherent"`` exclude
            characteristic, channeling and transition radiation; ``"cxr_total"`` and
            ``"coherent_total"`` include both when present.
        pixel_chunk
            Positive maximum pixels materialized per working chunk.

        Returns
        -------
        numpy.ndarray
            Spectrum in photons per incident electron per eV per sr.
        """
        chunk = _positive_integer("pixel_chunk", pixel_chunk)
        factor = self._factor(component)
        ny, nx = self.ray_map.tile_index.shape
        total = np.zeros(factor.energy_eV.shape, dtype=float)
        flat = np.arange(ny * nx)
        for start in range(0, flat.size, chunk):
            chosen = flat[start : start + chunk]
            coordinates = np.column_stack(np.unravel_index(chosen, (ny, nx)))
            total += np.sum(self._materialize(factor, coordinates), axis=0)
        return total / np.sum(self.ray_map.solid_angle_sr)

    def acquire(
        self,
        acquisition: Acquisition,
        *,
        rep_rate_hz: float,
        bunch_charge_pc: float,
        observation_digest: str,
        pixels=None,
        region=None,
        components: tuple[str, ...] = ("cxr", "brem"),
    ) -> AcquisitionBatch:
        """Score selected pixels into common reporting bins and count channels."""
        from ..instrument import combine_acquisitions, score_acquisition

        resolved_components = tuple(components)
        if not resolved_components:
            raise ValueError("components must not be empty")
        if len(set(resolved_components)) != len(resolved_components):
            raise ValueError("components must be unique")
        coordinates = self._coordinates(pixels=pixels, region=region)
        detector = self.detector.scalar_detector()
        batches = []
        for component in resolved_components:
            factor = self._factor(component)
            batch = score_acquisition(
                detector,
                factor.energy_eV,
                self._materialize(factor, coordinates),
                acquisition,
                rep_rate_hz=rep_rate_hz,
                bunch_charge_pc=bunch_charge_pc,
                observation_digest=observation_digest,
                coordinates=coordinates,
                # Component names seed stored Poisson observations. Keep
                # historical stream keys while returning canonical labels.
                component={"cxr": "line", "brem": "background", "cxr_total": "line_total"}.get(
                    component, component
                ),
            )
            batches.append(replace(batch, components=(component,)))
        return combine_acquisitions(batches)

    def acquisition_image(
        self,
        *,
        acquisition: Acquisition,
        rep_rate_hz: float,
        bunch_charge_pc: float,
        observation_digest: str,
        energy_range_eV: tuple[float, float] | None = None,
        components: tuple[str, ...] = ("cxr", "brem"),
        pixel_chunk: int = 1024,
    ) -> np.ndarray:
        """Return a total or reporting-window count image in bounded pixel chunks."""
        chunk = _positive_integer("pixel_chunk", pixel_chunk)
        ny, nx = self.ray_map.tile_index.shape
        dtype = np.int64 if acquisition.mode == "poisson" else float
        image = np.empty(ny * nx, dtype=dtype)
        flat = np.arange(ny * nx)
        for start in range(0, flat.size, chunk):
            chosen = flat[start : start + chunk]
            coordinates = np.column_stack(np.unravel_index(chosen, (ny, nx)))
            batch = self.acquire(
                acquisition,
                rep_rate_hz=rep_rate_hz,
                bunch_charge_pc=bunch_charge_pc,
                observation_digest=observation_digest,
                pixels=coordinates,
                components=components,
            )
            image[chosen] = (
                batch.total_counts
                if energy_range_eV is None
                else batch.window_counts(energy_range_eV)
            )
        return image.reshape(ny, nx)


__all__ = ["COMPONENTS", "PixelMetadata", "PixelRayMap", "SpatialResult", "SpectralFactors"]
