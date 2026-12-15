"""Experimental reusable geometry descriptions and explicit scene adapters."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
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
    item: Box | Cylinder | Sphere | Assembly
    pose: PlanarPose = field(default_factory=lambda: PlanarPose((0.0, 0.0, 0.0)))
    substance: SubstanceRef | None = None
    role: Literal["filter", "transport"] | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*", self.key
        ):
            raise ValueError("placement key must be a single nonempty path component")
        if not isinstance(self.pose, PlanarPose):
            raise TypeError("pose must be a PlanarPose")
        if any(
            abs(math.hypot(*axis) - 1.0) > 1e-14 for axis in (self.pose.normal, self.pose.x_axis)
        ):
            raise ValueError("placement axes must be unit vectors")
        if self.label is not None and (not isinstance(self.label, str) or not self.label.strip()):
            raise ValueError("label must be a nonempty string or None")
        if isinstance(self.item, Assembly):
            if self.role is not None or self.substance is not None:
                raise ValueError("an assembly cannot carry a substance or role")
            return
        if not isinstance(self.item, (Box, Cylinder, Sphere)):
            raise TypeError("item must be a Box, Cylinder, Sphere or Assembly")
        if not isinstance(self.substance, SubstanceRef):
            raise ValueError(f"{self.key} requires a substance reference")
        if self.role not in ("filter", "transport"):
            raise ValueError(f"{self.key} requires a filter or transport role")


def _compose(parent: PlanarPose, child: PlanarPose) -> PlanarPose:
    """Transform a local point by R p + t, directions by R alone."""
    rotation = np.column_stack((parent.x_axis, parent.y_axis, parent.normal))
    return PlanarPose(
        tuple(rotation @ child.center_mm + parent.center_mm),
        tuple(rotation @ child.normal),
        tuple(rotation @ child.x_axis),
    )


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

    def to_filters(self) -> tuple[Filter, ...]:
        """Lower a lab-frame assembly of filter boxes to ordered Scene filters.

        Refuse any other role or shape. Existing Scene validation checks
        placement against the detector, other filters and catalog data.
        """
        filters = []
        for path, part in self.occurrences().items():
            if part.role != "filter" or not isinstance(part.item, Box):
                raise ValueError(
                    f"{path}: only Box placements with filter role can lower to filters"
                )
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
