"""Separable emission positions for a physical slit. No change to electron transport."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import TYPE_CHECKING, Self

import numpy as np

from .._planar_geometry import _finite_vector, _positive_pair
from .model import PixelScorer, Slit

if TYPE_CHECKING:
    from ..campaign.beam import Beam
    from ..campaign.geometry import Slab


def _order(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"SlitSampling.{name} requires positive integer node counts")
    return int(value)


def _uniform_nodes(count: int, width: float):
    if width == 0:
        return np.zeros(1), np.ones(1)
    from scipy.special import roots_legendre

    nodes, weights = roots_legendre(count)
    return nodes * (width / 2), weights / weights.sum()


def _split_nodes(count, scale, gaussian, cuts):
    """Integrate over disjoint intervals of source probability.

    With probability coordinate u=F(x), a cell [a,b] has mass F(b)-F(a).
    Integrate on each cell with Gauss-Legendre nodes and push them through
    the inverse CDF. Reflect the positive tail to avoid subtracting from 1.
    The masses sum to one even if only one cell illuminates the opening.

    Validation: slit-finite-source-kernel
    """
    from scipy.special import ndtr, ndtri

    nodes, weights = _uniform_nodes(count, 1.0)
    edge = np.inf if gaussian else 1.0
    bounds = np.r_[-edge, np.asarray(cuts) / scale, edge]
    left, right = bounds[:-1], bounds[1:]
    if gaussian:
        sign = np.where(left >= 0, -1, 1)
        start = ndtr(sign * left)
        delta = ndtr(sign * right) - start
        prob = start[:, None] + (nodes + 0.5) * delta[:, None]
        points = sign[:, None] * ndtri(prob)
        mass = np.abs(delta)
    else:
        points = left[:, None] + (nodes + 0.5) * (right - left)[:, None]
        mass = (right - left) / 2
    if not np.all(np.isfinite(points)) or not np.all(mass > 0):
        raise ValueError("source breakpoints are indistinguishable in probability")
    return scale * points.ravel(), (mass[:, None] * weights).ravel()


@dataclass(frozen=True, kw_only=True)
class SlitSampling(PixelScorer):
    """Integrate a separable source at fixed physical pixels behind a slit.

    Pass as ``Observation(sampling=...)``. Prefer :meth:`from_beam` to borrow
    a collimated beam's Gaussian spot and the flat target's orientation.
    This changes downstream scoring only. It assumes the *escaped* spectrum
    per steradian is independent of emission position. Do not average over
    a full absorbing slab when energy and depth are correlated.

    Parameters
    ----------
    angular_shape
        Angular tiles (rows, columns) **per source node**, as in
        :class:`~pyrite.config.AngularSampling`. Only nearest-tile reconstruction.
    fwhm_mm, uniform_size_mm
        Gaussian FWHM or full uniform widths (lab x, y) in mm in the plane
        normal to the incident beam. Omit both for a point on the beam axis.
        Uniform illumination is a separately prescribed source approximation.
    tilt_deg, tilt_azim_deg
        Polar angle and azimuth of the inward slab normal in degrees.
    depth_mm
        Uniform normal depth from the entry face to this depth in mm.
        Zero gives surface emission.
    source_shape, depth_nodes
        Quadrature counts per interval (lab y, x) and in depth. Check convergence by
        refining these and the detector pixels separately. The directional
        workload scales as their product times the angular tile count.
        A collapsed axis contributes just one node.
    x_breaks_mm, y_breaks_mm
        Optional lab beam offsets at which to split the transverse quadrature.
        Use :meth:`with_slit_edges` for narrow or sharply clipped openings.
    """

    fwhm_mm: tuple[float, float] | None = None
    uniform_size_mm: tuple[float, float] | None = None
    tilt_deg: float = 0.0
    tilt_azim_deg: float = 0.0
    depth_mm: float = 0.0
    source_shape: tuple[int, int] = (5, 5)
    depth_nodes: int = 3
    x_breaks_mm: tuple[float, ...] = ()
    y_breaks_mm: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.reconstruction != "nearest_tile":
            raise ValueError("SlitSampling requires nearest_tile reconstruction")
        if self.fwhm_mm is not None and self.uniform_size_mm is not None:
            raise ValueError("choose a Gaussian or a uniform slit source")
        for name in ("fwhm_mm", "uniform_size_mm"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _positive_pair(name, value))
        for name in ("tilt_deg", "tilt_azim_deg", "depth_mm"):
            number = float(getattr(self, name))
            if not np.isfinite(number):
                raise ValueError(f"SlitSampling.{name} must be finite")
            object.__setattr__(self, name, number)
        if self.depth_mm < 0 or abs(self.tilt_deg) >= 90:
            raise ValueError("depth_mm must be nonnegative and |tilt_deg| below 90 degrees")
        shape = tuple(_order("source_shape", n) for n in self.source_shape)
        if len(shape) != 2:
            raise ValueError("source_shape must be a pair (rows, columns)")
        object.__setattr__(self, "source_shape", shape)
        object.__setattr__(self, "depth_nodes", _order("depth_nodes", self.depth_nodes))
        for name, extent in zip(("x_breaks_mm", "y_breaks_mm"), self._extent(), strict=True):
            cuts = sorted(float(c) for c in getattr(self, name))
            if any(not abs(c) < extent for c in cuts):
                raise ValueError(
                    "breakpoints must be inside the uniform spot or eight Gaussian sigma"
                )
            # A ray along a lip meets both faces at the same source
            # coordinate. Coalesce roundoff copies before taking CDFs.
            tolerance = 8 * np.finfo(float).eps * extent
            unique = tuple(c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] > tolerance)
            object.__setattr__(self, name, unique)

    @classmethod
    def from_beam(
        cls,
        beam: Beam,
        target: Slab,
        *,
        angular_shape: tuple[int, int] = (1, 1),
        source_shape: tuple[int, int] = (5, 5),
        depth_mm: float | None = 0.0,
        depth_nodes: int = 3,
    ) -> Self:
        """Read a single beam and slab. Explicit ``depth_mm=None`` uses the whole slab."""
        if not hasattr(target, "entrance_face") or target.entrance_face is not None:
            raise ValueError("SlitSampling requires a single flat slab")
        if any(x is not None for x in (beam.gdf, beam.openpmd, beam.state)):
            raise ValueError("SlitSampling needs a collimated PointSpot or TransverseSpot")
        if beam.bunch_front_tilt is not None:
            raise ValueError("SlitSampling does not model a tilted bunch front")
        spec = beam.to_spec()
        if spec.transverse is not None:
            raise ValueError("SlitSampling needs a collimated PointSpot or TransverseSpot")
        x, y = spec.transverse_fwhm_x_mm, spec.transverse_fwhm_y_mm

        def scalar(value: object) -> float:
            if not isinstance(value, Real):
                raise ValueError("SlitSampling needs one slab thickness and orientation")
            return float(value)

        thickness = scalar(target.thickness_ang) * 1e-7
        if depth_mm is not None and depth_mm > thickness:
            raise ValueError("source depth exceeds the target thickness")
        return cls(
            angular_shape=angular_shape,
            fwhm_mm=None if x is None or y is None else (float(x), float(y)),
            tilt_deg=scalar(target.tilt_deg),
            tilt_azim_deg=scalar(target.tilt_azim_deg),
            depth_mm=thickness if depth_mm is None else depth_mm,
            source_shape=source_shape,
            depth_nodes=depth_nodes,
        )

    def _check_case(self, case) -> None:
        """Reject stale geometry and position-correlated sources before scoring."""
        if any(
            case.get(k) is not None
            for k in (
                "gdf_source",
                "channeling_source",
                "transverse_distribution",
                "bunch_front_tilt",
                "abs_layers",
                "groove_spacing_ang",
                "photon_transport",
            )
        ):
            raise ValueError("SlitSampling requires a collimated beam and single flat slab")
        if self.depth_mm > float(case["thickness_ang"]) * 1e-7:
            raise ValueError("source depth exceeds the target thickness")
        if self.uniform_size_mm is None:
            x = case.get("beam_fwhm_mm")
            expected = None if x is None else (x, case.get("beam_fwhm_y_mm") or x)
            if self.fwhm_mm != expected:
                raise ValueError("SlitSampling must match the beam spot")
        self._check_tilt(case["tilt_deg"], case["tilt_azim_deg"])

    def _check_plates(self, plates) -> None:
        if not any(isinstance(p, Slit) for p in plates):
            raise ValueError("SlitSampling requires a physical Slit")
        # A linear projection attains its maximum at an extreme quadrature
        # node along each independent axis. Check before running transport.
        n = self._normal()
        xy = np.array([self._axis(i)[0][[0, -1]] for i in range(2)])
        depths, _ = self._depth()
        for plate in plates:
            axis = np.asarray(plate.pose.normal)
            axial = axis[2] / n[2]
            extent = np.max((axis[:2] - axial * n[:2])[:, None] * xy, axis=1).sum() + max(
                axial * depths
            )
            if extent >= axis @ plate.pose.center_mm - plate.thickness_mm / 2:
                raise ValueError("every source node must be upstream of all plates")

    def _check_tilt(self, polar: float, azimuth: float) -> None:
        if self.tilt_deg != polar or (polar and (self.tilt_azim_deg - azimuth) % 360):
            raise ValueError("SlitSampling must match the target tilt")

    def _normal(self):
        t, a = np.deg2rad([self.tilt_deg, self.tilt_azim_deg])
        return np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])

    def _depth(self):
        h, weights = _uniform_nodes(self.depth_nodes, self.depth_mm)
        return h + self.depth_mm / 2, weights

    def _extent(self):
        if self.fwhm_mm is not None:
            return 8 * np.asarray(self.fwhm_mm) / np.sqrt(8 * np.log(2))
        return np.asarray(self.uniform_size_mm or (0, 0)) / 2

    def with_slit_edges(self, slit: Slit, pixel_mm) -> Self:
        """Split the source grid where rays to a lab point cross the slit lips.

        Supply a detector pixel centre in lab mm. Repeat for other critical
        pixels if needed. For an edge coordinate e, the plane spanned by
        the edge and the pixel cuts the source plane along a line. Intersect
        that line with the dominant lab beam axis at mid-depth. Both faces
        matter for a thick jaw. The other transverse coordinate is set to zero.

        For aligned surface emission the cuts locate the opening exactly.
        With roll, source depth or more pixels they guide refinement only.
        Increasing the number of intervals increases the direction count.
        Breaks farther than eight standard deviations are ignored without
        truncating Gaussian tail mass.

        Validation: slit-finite-source-kernel
        """
        pixel = _finite_vector("pixel_mm", pixel_mm, 3)
        normal = np.asarray(slit.pose.normal)
        n = self._normal()
        extent = self._extent()
        cuts = [set(self.x_breaks_mm), set(self.y_breaks_mm)]
        axes = ((slit.pose.x_axis, slit.width_mm), (slit.pose.y_axis, slit.length_mm))
        for face in (-0.5, 0.5):
            center = np.asarray(slit.pose.center_mm) + face * slit.thickness_mm * normal
            point = pixel - center
            distance = normal @ point
            if distance <= 0:
                raise ValueError("pixel_mm must lie beyond the slit")
            for tangent, width in axes:
                for edge in (-width / 2, width / 2):
                    # Plane through the edge and pixel. Substitute the slab
                    # equation to obtain a·(x,y) = b at the chosen depth.
                    plane = distance * np.asarray(tangent) - (point @ tangent - edge) * normal
                    a = plane[:2] - plane[2] * n[:2] / n[2]
                    b = plane @ center + distance * edge - plane[2] * self.depth_mm / (2 * n[2])
                    axis = int(np.argmax(np.abs(a) * extent))
                    if abs(b) < abs(a[axis]) * extent[axis]:
                        cuts[axis].add(float(b / a[axis]))
        return replace(self, x_breaks_mm=tuple(cuts[0]), y_breaks_mm=tuple(cuts[1]))

    def _axis(self, axis):
        count = self.source_shape[1 - axis]
        cuts = (self.x_breaks_mm, self.y_breaks_mm)[axis]
        if cuts:
            gaussian = self.fwhm_mm is not None
            scale = self._extent()[axis] / (8 if gaussian else 1)
            return _split_nodes(count, scale, gaussian, cuts)
        if self.fwhm_mm is None:
            width = 0.0 if self.uniform_size_mm is None else self.uniform_size_mm[axis]
            return _uniform_nodes(count, width)
        from scipy.special import roots_hermitenorm

        nodes, weights = roots_hermitenorm(count)
        return nodes * (self.fwhm_mm[axis] / np.sqrt(8 * np.log(2))), weights / weights.sum()

    def _origins(self):
        """Push the normalized beam and depth measures onto the tilted slab.

        For normal n, the incident +z ray at (u,v) reaches normal depth h
        when n·(u,v,z) = h. The surface point tends to the origin as all
        widths vanish. No extra projected-area factor applies to the
        probability of an incident electron.

        Validation: slit-finite-source-kernel
        """
        n = self._normal()
        x, wx = self._axis(0)
        y, wy = self._axis(1)
        depths, wh = self._depth()
        for h, w in zip(depths, wh, strict=True):
            for v, b in zip(y, wy, strict=True):
                for u, a in zip(x, wx, strict=True):
                    z = (h - n[0] * u - n[1] * v) / n[2]
                    yield np.array([u, v, z]), float(a * b * w)

    def opening_fraction(self, slit: Slit, direction_lab) -> float:
        """Fraction crossing the clear opening at one fixed forward direction.

        This geometric diagnostic treats the jaws as opaque and excludes
        rays outside the outer body. It is the convolution of the source
        with the opening, independent of solid angle and photon energy.
        Never multiply a resolved spectrum by this fraction. Pixel scoring
        separately follows finite chords, including leakage and bypass.

        Source: line-plane intersection. For direction k, aperture normal N
        and tangent e, put p = e·k/(N·k). An origin r crosses the midplane
        at coordinate (e-pN)·(r-centre). Both faces must be clear, reducing
        each half-width by ``|p|`` times half the thickness. For a zero-width
        source this gives the rectangular mask.

        Validation: slit-finite-source-kernel
        """
        from ._slit_overlap import rectangle_probability

        direction = np.asarray(direction_lab, dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError("direction_lab must be a finite three-vector")
        normal = np.asarray(slit.pose.normal)
        forward = normal @ direction
        if forward <= 0:
            raise ValueError("direction_lab must point through the slit")
        axes = np.array([slit.pose.x_axis, slit.pose.y_axis])
        slopes = (axes @ direction) / forward
        half = (np.array([slit.width_mm, slit.length_mm]) - np.abs(slopes) * slit.thickness_mm) / 2
        if self.fwhm_mm is None and self.uniform_size_mm is None:
            # A point can carry finite mass on a lip. Match the material
            # chord convention without widening any continuous spot integral.
            half += slit._edge_tolerance_mm()
        if np.any(half < 0):
            return 0.0
        tangent = axes - slopes[:, None] * normal
        # Each side of the clear rectangle is a half-space. The last
        # inequality keeps the upstream face ahead of the emitting point.
        project = np.vstack((tangent, -tangent, normal))
        bounds = np.r_[half, half, -slit.thickness_mm / 2]
        n = self._normal()
        matrix = project[:, :2] - np.outer(project[:, 2], n[:2] / n[2])
        depths, weights = self._depth()
        limits = bounds + project @ slit.pose.center_mm - depths[:, None] * project[:, 2] / n[2]
        return float(
            sum(
                w * rectangle_probability(matrix, h, self.fwhm_mm, self.uniform_size_mm)
                for h, w in zip(limits, weights, strict=True)
            )
        )
