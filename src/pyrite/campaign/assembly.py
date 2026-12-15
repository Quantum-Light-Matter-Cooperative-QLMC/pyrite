"""Experimental reusable geometry descriptions and explicit scene adapters."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from numbers import Real
from typing import Any, Literal

import numpy as np

from .._planar_geometry import PlanarPose
from .._units import normalize_unit
from .._util.hashing import canonical_json_digest
from ..bodies import RectangularBody, SubstanceRef
from ..instrument import Filter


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


def _validate_pose(pose: PlanarPose) -> None:
    if not isinstance(pose, PlanarPose):
        raise TypeError("pose must be a PlanarPose")
    if any(abs(math.hypot(*axis) - 1.0) > 1e-14 for axis in (pose.normal, pose.x_axis)):
        raise ValueError("placement axes must be unit vectors")


@dataclass(frozen=True, slots=True)
class CSG:
    """Bounded Boolean solid for CPU assembly inspection (experimental).

    Combine two boxes, cylinders, spheres or nested CSG solids. Both optional
    poses map operand-local coordinates to this solid's frame (identity by
    default, translations in mm). Difference removes the right operand
    from the left. A single placement binds the entire result to a substance.
    Up to 64 primitive uses are supported, counting repeats. This shape
    cannot lower to a Scene filter or a production transport region.

    Validation: general-csg-navigation
    """

    operation: Literal["union", "intersection", "difference"]
    left: Box | Cylinder | Sphere | CSG
    right: Box | Cylinder | Sphere | CSG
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
            isinstance(child, (Box, Cylinder, Sphere, CSG)) for child in (self.left, self.right)
        ):
            raise TypeError("CSG operands must be solids")
        if self._leaves() > 64:
            raise ValueError("CSG supports at most 64 expanded primitive operands")

    def _leaves(self) -> int:
        return sum(
            child._leaves() if isinstance(child, CSG) else 1 for child in (self.left, self.right)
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
    item: Box | Cylinder | Sphere | CSG | Assembly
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
        if not isinstance(self.item, (Box, Cylinder, Sphere, CSG)):
            raise TypeError("item must be a Box, Cylinder, Sphere, CSG or Assembly")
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


def _filter_issue(part: Placement) -> str | None:
    if part.role != "filter" or not isinstance(part.item, Box):
        return f"only Box placements with filter role can lower to filters, got {type(part.item).__name__} with {part.role} role"
    return None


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
        return {
            path: issue
            for path, part in self.occurrences().items()
            if (issue := _filter_issue(part))
        }

    def to_filters(self) -> tuple[Filter, ...]:
        """Lower a lab-frame assembly of filter boxes to ordered Scene filters.

        Refuse any other role or shape. Existing Scene validation checks
        placement against the detector, other filters and catalog data.
        """
        filters = []
        for path, part in self.occurrences().items():
            if issue := _filter_issue(part):
                raise ValueError(f"{path}: {issue}")
            assert isinstance(part.item, Box)
            assert part.substance is not None
            x, y, z = part.item.size_mm
            body = RectangularBody(part.substance, (x, y), z)
            filters.append(Filter(body, part.pose, name=path))
        return tuple(filters)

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
