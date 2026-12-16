"""Experimental reusable geometry descriptions and explicit scene adapters."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._planar_geometry import PlanarPose
from .._units import normalize_unit
from .._util.hashing import canonical_json_digest
from ..bodies import RectangularBody, SubstanceRef
from ..instrument import Filter

if TYPE_CHECKING:
    from .geometry import Slab
    from .model import Scene


def _mm(value: object, field: str) -> float:
    value = normalize_unit(value, "mm", field=field, expected="length")
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field} must be a real scalar length")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{field} must be finite and positive")
    return result


@dataclass(frozen=True, slots=True)
class Box:
    """Centered box with three positive full local side lengths [mm or Pint length]."""

    size_mm: tuple[float, float, float]

    def __post_init__(self) -> None:
        size = normalize_unit(self.size_mm, "mm", field="size_mm", expected="length")
        if not isinstance(size, (list, tuple, np.ndarray)) or len(size) != 3:
            raise ValueError("size_mm must contain three lengths")
        object.__setattr__(self, "size_mm", tuple(_mm(x, "size_mm") for x in size))


@dataclass(frozen=True, slots=True)
class Cylinder:
    """Centered solid cylinder along local z. Radius and full length [mm or Pint length]."""

    radius_mm: float
    length_mm: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "radius_mm", _mm(self.radius_mm, "radius_mm"))
        object.__setattr__(self, "length_mm", _mm(self.length_mm, "length_mm"))


@dataclass(frozen=True, slots=True)
class Sphere:
    """Centered solid sphere of positive radius [mm or Pint length]."""

    radius_mm: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "radius_mm", _mm(self.radius_mm, "radius_mm"))


@dataclass(frozen=True, slots=True)
class Quadric:
    """Polynomial half-space clipped to a centered box (experimental CPU preview).

    Full side lengths are in mm. Coefficients multiply x², y², z², xy, xz,
    yz, x, y, z and 1 in local mm. Keep negative values. Set include_surface
    for the owner of an exactly coincident surface. Box faces retain their
    lower-inclusive and upper-exclusive parallel-ray convention.
    Validation: bounded-quadric-navigation
    """

    size_mm: tuple[float, float, float]
    coefficients: tuple[float, ...]
    include_surface: bool = False

    def __post_init__(self) -> None:
        size = Box(self.size_mm).size_mm
        if any(side / 2 == 0 for side in size):
            raise ValueError("unrepresentable quadric half extent")
        values = tuple(self.coefficients)
        if len(values) != 10 or any(
            isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) for x in values
        ):
            raise ValueError("expected ten finite real quadric coefficients")
        if not any(values[:-1]):
            raise ValueError("a plane or quadric must have a nonconstant term")
        if not isinstance(self.include_surface, bool):
            raise TypeError("include_surface must be boolean")
        object.__setattr__(self, "size_mm", size)
        object.__setattr__(self, "coefficients", tuple(map(float, values)))


def _validate_pose(pose: PlanarPose) -> None:
    if not isinstance(pose, PlanarPose):
        raise TypeError("pose must be a PlanarPose")
    if any(abs(math.hypot(*axis) - 1.0) > 1e-14 for axis in (pose.normal, pose.x_axis)):
        raise ValueError("placement axes must be unit vectors")


@dataclass(frozen=True, slots=True)
class CSG:
    """Bounded Boolean solid for CPU inspection and photon histories (experimental).

    Combine two boxes, cylinders, spheres, bounded quadrics or nested CSG solids. Both optional
    poses map operand-local coordinates to this solid's frame (identity by
    default, translations in mm). Difference removes the right operand
    from the left. A single placement binds the entire result to a substance.
    Up to 64 primitive uses are supported, counting repeats. This shape
    can enter prepare_photon_geometry with a transport role or CPU photon-only
    continuum transport with a filter role.

    Validation: general-csg-navigation
    """

    operation: Literal["union", "intersection", "difference"]
    left: Box | Cylinder | Sphere | Quadric | CSG
    right: Box | Cylinder | Sphere | Quadric | CSG
    left_pose: PlanarPose = field(default_factory=lambda: PlanarPose((0.0, 0.0, 0.0)), kw_only=True)
    right_pose: PlanarPose = field(
        default_factory=lambda: PlanarPose((0.0, 0.0, 0.0)), kw_only=True
    )

    def __post_init__(self) -> None:
        if self.operation not in ("union", "intersection", "difference"):
            raise ValueError("CSG operation must be union, intersection or difference")
        for pose in (self.left_pose, self.right_pose):
            _validate_pose(pose)
        if not all(
            isinstance(child, (Box, Cylinder, Sphere, Quadric, CSG))
            for child in (self.left, self.right)
        ):
            raise TypeError("CSG operands must be solids")
        if self._leaves() > 64:
            raise ValueError("CSG supports at most 64 expanded primitive operands")

    def _leaves(self) -> int:
        return sum(
            child._leaves() if isinstance(child, CSG) else 1 for child in (self.left, self.right)
        )


@dataclass(frozen=True, slots=True)
class ProfileSlab:
    """Extrude a piecewise-linear entrance profile along y (experimental).

    In local mm, knots are increasing (x, front z) pairs. The back plane
    is z=back_mm, y is centered at zero with full extent height_mm. The
    x limits are the first and last knots. CPU inspection only.
    Validation: general-profile-navigation
    """

    knots_mm: tuple[tuple[float, float], ...]
    height_mm: float
    back_mm: float

    def __post_init__(self) -> None:
        knots = np.asarray(
            normalize_unit(self.knots_mm, "mm", field="knots_mm", expected="length"), dtype=float
        )
        if knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2:
            raise ValueError("knots_mm requires at least two (x, z) pairs")
        if not np.isfinite(knots).all() or not np.all(np.diff(knots[:, 0]) > 0):
            raise ValueError("knots_mm requires finite coordinates and strictly increasing x")
        raw = normalize_unit(self.back_mm, "mm", field="back_mm", expected="length")
        if isinstance(raw, bool) or not isinstance(raw, Real) or not math.isfinite(raw):
            raise ValueError("back_mm must be a finite coordinate")
        back = float(raw)
        if np.max(knots[:, 1]) >= back:
            raise ValueError("back_mm must be beyond every entrance knot")
        object.__setattr__(self, "knots_mm", tuple((float(x), float(z)) for x, z in knots))
        object.__setattr__(self, "height_mm", _mm(self.height_mm, "height_mm"))
        object.__setattr__(self, "back_mm", back)

    @classmethod
    def from_case(cls, case: Mapping[str, Any], *, periods: int, height_mm: float) -> ProfileSlab:
        """Extract a finite sample-frame window from a lowered legacy groove case.

        The first apex has index -(periods // 2). Preserve the apex at
        x=0 and the legacy phase. Width and height here are inspection
        limits independent of the macroscopic footprint. Tilt sets facet
        slopes in the shared sample-frame cell. Validation: general-profile-navigation
        """
        from ..montecarlo.groove import SlabGeometry, _blaze_cell_ang

        if not isinstance(periods, int) or isinstance(periods, bool) or periods < 1:
            raise ValueError("periods must be a positive integer")
        _, (valley_ang, depth_ang), (pitch_ang, _) = _blaze_cell_ang(
            SlabGeometry.blaze_from_case(case)
        )
        pitch, valley, depth = pitch_ang / 1e7, valley_ang / 1e7, depth_ang / 1e7
        start = -(periods // 2)
        knots = []
        for i in range(start, start + periods):
            knots.extend(((i * pitch, 0.0), (i * pitch + valley, depth)))
        knots.append(((start + periods) * pitch, 0.0))
        return cls(tuple(knots), height_mm, case["thickness_ang"] / 1e7)


@dataclass(frozen=True, slots=True)
class TriangleShell:
    """Reviewed direct-flight STL filter in the original local frame, in mm."""

    triangles_mm: tuple

    def __post_init__(self):
        from ._polyhedral_stl import checked_faces
        from .stl import _check_shell

        triangles = np.asarray(self.triangles_mm, dtype=float)
        if (
            triangles.ndim != 3
            or triangles.shape[1:] != (3, 3)
            or not triangles.size
            or not np.isfinite(triangles).all()
        ):
            raise ValueError("expected finite STL triangles")
        vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        _check_shell(vertices, faces.reshape(-1, 3))
        checked_faces(triangles, bounded=False)
        object.__setattr__(
            self, "triangles_mm", tuple(tuple(map(tuple, tri)) for tri in triangles.tolist())
        )


@dataclass(frozen=True, slots=True)
class Placement:
    """Place a solid or subassembly in its parent's right-handed frame.

    The sibling key forms a path component. The optional label is display-only.
    A solid requires a catalog substance and explicit filter or transport role.
    A subassembly carries neither. Pose centers are in mm and local axes are
    expressed in the parent frame. Root placements use the target-centred lab
    frame for the filter adapter. No lattice orientation is inferred.
    """

    key: str
    item: TriangleShell | Box | Cylinder | Sphere | Quadric | CSG | ProfileSlab | Assembly
    pose: PlanarPose = field(default_factory=lambda: PlanarPose((0.0, 0.0, 0.0)))
    substance: SubstanceRef | None = None
    role: Literal["filter", "transport"] | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*", self.key
        ):
            raise ValueError("placement key must be a single nonempty path component")
        _validate_pose(self.pose)
        if self.label is not None and (not isinstance(self.label, str) or not self.label.strip()):
            raise ValueError("label must be a nonempty string or None")
        if isinstance(self.item, Assembly):
            if self.role is not None or self.substance is not None:
                raise ValueError("an assembly cannot carry a substance or role")
            return
        if isinstance(self.item, TriangleShell) and self.role != "filter":
            raise ValueError("triangle shell requires filter role")
        if not isinstance(
            self.item, (TriangleShell, Box, Cylinder, Sphere, Quadric, CSG, ProfileSlab)
        ):
            raise TypeError(
                "item must be a Box, Cylinder, Sphere, Quadric, CSG, ProfileSlab or Assembly"
            )
        if not isinstance(self.substance, SubstanceRef):
            raise ValueError(f"{self.key} requires a substance reference")
        if self.role not in ("filter", "transport"):
            raise ValueError(f"{self.key} requires a filter or transport role")


def _compose(parent: PlanarPose, child: PlanarPose) -> PlanarPose:
    """Transform a local point by R p + t, directions by R alone.

    Rigid frame composition preserves lengths and reduces to the child
    transform for an identity parent. Validation: general-csg-navigation
    """
    rotation = np.column_stack((parent.x_axis, parent.y_axis, parent.normal))
    return PlanarPose(
        tuple(rotation @ child.center_mm + parent.center_mm),
        tuple(rotation @ child.normal),
        tuple(rotation @ child.x_axis),
    )


@dataclass(frozen=True, slots=True)
class RayCrossing:
    """A positive-distance change of owner on a CPU inspection ray.

    Distances and lab points are in mm. Before and after are occurrence
    paths, with None denoting vacuum. Each face is (path, zero-based leaf
    index, local surface name). Faces sort by path. The lab unit normal
    of the first face points toward the forward side of the crossing.
    """

    distance_mm: float
    point_mm: tuple[float, float, float]
    before: str | None
    after: str | None
    faces: tuple[tuple[str, int, str], ...]
    normal: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class RaySpan:
    """One constant-ownership interval of a geometry preview ray.

    Entry and exit are forward distances from the ray origin in mm. Start
    and end are lab coordinates in mm. An empty paths tuple means vacuum,
    multiple paths identify a sampled overlap in declaration order.
    """

    entry_mm: float
    exit_mm: float
    start_mm: tuple[float, float, float]
    end_mm: tuple[float, float, float]
    paths: tuple[str, ...]

    @property
    def length_mm(self) -> float:
        """Return geometric length in mm, including any vacuum."""
        return self.exit_mm - self.entry_mm


def _filter_box(part: Placement) -> tuple[Box, PlanarPose]:
    """Return one equivalent rectangular filter, preserving the occurrence frame.

    Reduce translated boxes in local mm only when each Boolean operation
    yields one nonempty box. Reject holes and rotated operands.
    Validation: general-csg-navigation
    """
    if part.role != "filter":
        raise ValueError(f"expected filter role, got {part.role}")
    if not isinstance(part.item, (Box, CSG)):
        raise ValueError(f"expected Box filter, got {type(part.item).__name__}")
    from ._assembly_csg import rectangular_placement

    return rectangular_placement(part)


def _boolean_filter_bounds(part: Placement) -> tuple[Box, PlanarPose]:
    """Conservative lab AABB used for separation and aperture checks."""
    from ._assembly_csg import _bounds

    if isinstance(part.item, TriangleShell):
        points = np.asarray(part.item.triangles_mm).reshape(-1, 3)
        axes = np.asarray((part.pose.x_axis, part.pose.y_axis, part.pose.normal))
        world = points @ axes + part.pose.center_mm
        error = 8 * np.finfo(float).eps * (abs(points) @ abs(axes) + np.abs(part.pose.center_mm))
        low, high = (world - error).min(axis=0), (world + error).max(axis=0)
    else:
        low, high = _bounds(part.item, part.pose)
    if np.any(low >= high):
        raise ValueError(f"{part.key}: empty or unresolved Boolean filter bounds")
    center = low / 2 + high / 2
    half = np.maximum(center - low, high - center)
    return Box(tuple(2 * half)), PlanarPose(tuple(center))


@dataclass(frozen=True, slots=True)
class Assembly:
    """Ordered, reusable group of immutable placements (experimental).

    Each sibling key must be unique. Reusing the same subassembly under
    different keys gives its leaves independent absolute occurrence paths.
    Geometry can be authored without a catalog or a simulation backend.
    """

    placements: tuple[Placement, ...]

    def __post_init__(self) -> None:
        children = tuple(self.placements)
        if not children or not all(isinstance(child, Placement) for child in children):
            raise ValueError("assembly requires one or more placements")
        if len({child.key for child in children}) != len(children):
            raise ValueError("duplicate sibling placement key")
        object.__setattr__(self, "placements", children)

    @classmethod
    def from_slab(
        cls, slab: Slab, *, periods: int | None = None, height_mm: float | None = None
    ) -> Assembly:
        """Bind a single legacy slab as /target in its sample frame.

        A finite flat slab spans z=0 to thickness_ang / 1e7 in mm. Its
        physical footprint sets the box width and height. For BlazedGrooves
        supply periods and height_mm to inspect a finite profile window at
        the legacy orthogonal observation direction. Tilt is already part
        of that profile. Neither adapter transfers the lattice orientation,
        beam or run settings. Validation: general-profile-navigation
        """
        from .geometry import Slab

        if not isinstance(slab, Slab):
            raise ValueError("expected a Slab")
        values = (slab.thickness_ang, slab.tilt_deg, slab.tilt_azim_deg)
        if any(np.ndim(v) != 0 for v in values):
            raise ValueError("select a single slab geometry")
        substance = SubstanceRef("crystal", slab.material)
        if slab.entrance_face is None:
            if periods is not None or height_mm is not None:
                raise ValueError("periods and height_mm require BlazedGrooves")
            if slab.footprint is None:
                raise ValueError("a flat assembly requires a finite footprint")
            width, height = slab.footprint.width_mm, slab.footprint.height_mm
            if np.ndim(width) or np.ndim(height):
                raise ValueError("select a single slab footprint")
            depth = np.asarray(slab.thickness_ang).item() / 1e7
            box = Box((np.asarray(width).item(), np.asarray(height).item(), depth))
            pose = PlanarPose((0, 0, depth / 2))
            return cls((Placement("target", box, pose, substance, "transport"),))

        if periods is None or height_mm is None:
            raise ValueError("BlazedGrooves inspection requires periods and height_mm")
        case = dict(
            thickness_ang=slab.thickness_ang,
            tilt_deg=slab.tilt_deg,
            tilt_azim_deg=slab.tilt_azim_deg,
            theta_obs_rad=math.pi / 2,
            groove_spacing_ang=slab.entrance_face.spacing_ang,
        )
        solid = ProfileSlab.from_case(case, periods=periods, height_mm=height_mm)
        return cls((Placement("target", solid, substance=substance, role="transport"),))

    def occurrences(self) -> dict[str, Placement]:
        """Return leaves in declaration order with absolute paths and composed poses."""
        result: dict[str, Placement] = {}

        def visit(group: Assembly, prefix: str, parent: PlanarPose | None) -> None:
            for part in group.placements:
                path = f"{prefix}/{part.key}"
                pose = part.pose if parent is None else _compose(parent, part.pose)
                if isinstance(part.item, Assembly):
                    visit(part.item, path, pose)
                else:
                    result[path] = replace(part, pose=pose)

        visit(self, "", None)
        return result

    def trace(self, origin_mm: Sequence[float], direction: Sequence[float]) -> tuple[RaySpan, ...]:
        """Probe a straight lab ray from a point in mm along a unit direction.

        Return CPU preview spans through the last exit, including internal
        gaps and overlaps. A miss returns an empty tuple. No material data
        or physics tables are required. A probe cannot certify disjointness.
        """
        from ._assembly_preview import trace

        return trace(self, origin_mm, direction)

    def crossings(
        self, origin_mm: Sequence[float], direction: Sequence[float]
    ) -> tuple[RayCrossing, ...]:
        """Inspect successive region changes on a lab ray with unit direction.

        Supports bounded boxes, spheres, cylinders, quadrics and Boolean combinations.
        Reject sampled overlaps, unresolved normals and profile slabs. Starting
        on a boundary selects its forward owner without a zero-distance hit.
        This experimental query cannot certify global disjointness.
        """
        from ._assembly_boundaries import crossings

        return crossings(self, origin_mm, direction)

    def section(
        self, plane: PlanarPose, *, x_mm: Sequence[float], y_mm: Sequence[float]
    ) -> np.ndarray:
        """Return a CPU section at plane-local x and y sample positions in mm.

        Rows follow y, columns x. Values index occurrences in declaration
        order, with -1 for vacuum and -2 for overlapping solids. Sampling may
        miss features narrower than the grid spacing.
        """
        from ._assembly_preview import section

        return section(self, plane, x_mm, y_mm)

    def filter_issues(self) -> dict[str, str]:
        """Map each unsupported path to its filter adapter refusal reason.

        This checks role and shape only. Backend selection, catalog lookup
        and full scene validation remain separate.
        """
        issues = {}
        for path, part in self.occurrences().items():
            try:
                _filter_box(part)
            except ValueError as error:
                issues[path] = str(error)
        return issues

    def to_filters(self) -> tuple[Filter, ...]:
        """Lower boxes and exactly rectangular Boolean solids to Scene filters.

        The whole placement may rotate. Existing Scene validation checks
        placement against the detector, other filters and catalog data.
        """
        return self._filter_envelopes(allow_analytic=False)[0]

    def _filter_envelopes(self, *, allow_analytic: bool):
        """Return filter plates and exact clipping overrides by occurrence index."""
        from ._assembly_csg import _single_cylinder, compile_solid

        filters = []
        analytic = {}
        for path, part in self.occurrences().items():
            if allow_analytic and isinstance(part.item, CSG):
                part = _single_cylinder(compile_solid(part)) or part
            if allow_analytic and isinstance(part.item, Cylinder):
                analytic[len(filters)] = replace(part, label=None)
                diameter = 2 * part.item.radius_mm
                part = replace(part, item=Box((diameter, diameter, part.item.length_mm)))
            try:
                box, pose = _filter_box(part)
            except ValueError as error:
                if not (
                    allow_analytic
                    and isinstance(part.item, (CSG, TriangleShell))
                    and part.role == "filter"
                ):
                    raise ValueError(f"{path}: {error}") from error
                box, pose = _boolean_filter_bounds(part)
                analytic[len(filters)] = replace(part, label=None)
            assert part.substance is not None
            x, y, z = box.size_mm
            body = RectangularBody(part.substance, (x, y), z)
            filters.append(Filter(body, pose, name=path))
        return tuple(filters), analytic

    def inspect_photon_scene(self, scene: Scene) -> PhotonSceneInspection:
        """Check this assembly's ordered filters through production photon lowering.

        Requires a matching Scene assembly or its explicit rectangular
        filters and an enabled photon selection. Resolves catalog and
        transport resources without sampling.
        Propagates production refusals, including primary re-entry constraints.
        """
        from .photon_cases import inspect_filters

        return inspect_filters(self, scene)

    def filter_path(self, path: str) -> str:
        """Return the Sweep prefix for a Scene using exactly this assembly's filters."""
        for index, plate in enumerate(self.to_filters()):
            if plate.name == path:
                return f"filters[{index}]"
        raise KeyError(path)

    def to_manifest(self) -> dict[str, Any]:
        """Return a detached, JSON-compatible pyrite.assembly.v1 document."""
        from ._assembly_manifest import encode

        return encode(self)

    @classmethod
    def from_manifest(cls, data: Mapping[str, Any]) -> Assembly:
        """Read a versioned document and resolve shared definitions without catalog I/O."""
        from ._assembly_manifest import decode

        return decode(data)

    def digest(self) -> str:
        """SHA-256 of ordered, resolved authoring inputs, excluding display labels.

        This fingerprint identifies the geometry description. Catalog content
        and numerical settings belong to the downstream scientific identity.
        """
        records = []
        for path, part in self.occurrences().items():
            record = asdict(part)
            del record["label"]
            records.append((path, type(part.item).__name__, record))
        return canonical_json_digest(records)


@dataclass(frozen=True, slots=True)
class PhotonSceneInspection:
    """Production photon preflight for an ordered filter assembly (experimental).

    Paths are supplied by the inspected assembly. The observation digest
    binds the physical boxes, source and scoring configuration. Display names
    do not participate in that identity. The backend is the production
    execution family, with CuPy devices reported as cuda.
    """

    paths: tuple[str, ...]
    backend: str
    charged_feedback: bool
    observation_identity_digest: str

    def saved_box(self, path: str, record: Mapping[str, Any]) -> dict[str, Any]:
        """Select sample-frame filter provenance from a checked aperture checkpoint.

        The copy contains center_ang and composition (atoms/Å³). Boxes
        have axes and half_extent_ang. Cylinders have frame, radius_ang
        and half_length_ang. Boolean filters include a lab-frame clipping
        program alongside their sample-frame envelope. The tally integrates
        the full aperture.
        """
        from copy import deepcopy

        from ..results.aperture import aperture_from_record

        if path not in self.paths:
            raise KeyError(path)
        tally = aperture_from_record(record)
        if tally is None or tally.observation_identity_digest != self.observation_identity_digest:
            raise ValueError("checkpoint does not match the inspected photon scene")
        return deepcopy(tally.provenance["boxes"][self.paths.index(path)])
