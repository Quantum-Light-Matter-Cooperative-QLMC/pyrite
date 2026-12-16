"""Versioned geometry description with shared, acyclic definitions."""

import math
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from .._planar_geometry import PlanarPose
from ..bodies import SubstanceRef
from .assembly import (
    CSG,
    Assembly,
    Box,
    Cylinder,
    Placement,
    ProfileSlab,
    Quadric,
    Sphere,
    TriangleShell,
)

_SCHEMA = "pyrite.assembly.v1"
_SOLIDS = {
    "triangleshell": TriangleShell,
    "quadric": Quadric,
    "box": Box,
    "cylinder": Cylinder,
    "sphere": Sphere,
    "profileslab": ProfileSlab,
}
type _Item = TriangleShell | Box | Cylinder | Sphere | Quadric | CSG | ProfileSlab | Assembly


def encode(root: Assembly) -> dict[str, Any]:
    """Use first appearance for local references, independent of memory addresses."""
    definitions: dict[str, Any] = {}
    refs: dict[int, str] = {}

    def reference(item: _Item) -> str:
        if id(item) in refs:
            return refs[id(item)]
        key = "root" if item is root else f"d{len(refs)}"
        refs[id(item)] = key
        if isinstance(item, CSG):
            definitions[key] = dict(
                kind="csg",
                operation=item.operation,
                left=reference(item.left),
                right=reference(item.right),
                left_pose=asdict(item.left_pose),
                right_pose=asdict(item.right_pose),
            )
        elif isinstance(item, Assembly):
            rows = []
            for part in item.placements:
                row: dict[str, Any] = dict(
                    key=part.key, ref=reference(part.item), pose=asdict(part.pose)
                )
                if part.substance is not None:
                    row.update(role=part.role, substance=asdict(part.substance))
                if part.label is not None:
                    row["label"] = part.label
                rows.append(row)
            definitions[key] = dict(kind="assembly", placements=rows)
        else:
            definitions[key] = dict(kind=type(item).__name__.lower(), **asdict(item))
        return key

    reference(root)
    return dict(schema=_SCHEMA, definitions=definitions)


def _fields(record: Any, required: set[str], optional: tuple[str, ...] = ()) -> None:
    if not isinstance(record, Mapping):
        raise ValueError("expected a manifest object")
    if missing := required - record.keys():
        raise ValueError(f"missing manifest fields {missing}")
    if unknown := record.keys() - required - set(optional):
        raise ValueError(f"unknown manifest fields {unknown}")


def _pose(record: Mapping[str, Any]) -> PlanarPose:
    """Validate a stored frame without rounding unit vectors a second time."""
    _fields(record, {"center_mm"}, ("normal", "x_axis"))
    pose = PlanarPose(**record)
    for key in ("normal", "x_axis"):
        if key in record:
            axis = tuple(float(x) for x in record[key])
            if abs(math.hypot(*axis) - 1.0) > 1e-14:
                raise ValueError(f"manifest {key} must be a unit vector")
            # PlanarPose already validated shape, finiteness and orthogonality.
            object.__setattr__(pose, key, axis)
    return pose


def decode(data: Mapping[str, Any]) -> Assembly:
    """Reject unknown semantics, unused records, dangling references and cycles."""
    _fields(data, {"schema", "definitions"})
    if data["schema"] != _SCHEMA:
        raise ValueError("unsupported assembly schema")
    definitions = data["definitions"]
    if not isinstance(definitions, Mapping):
        raise ValueError("definitions must be a mapping")
    resolved: dict[str, _Item] = {}
    active: set[str] = set()

    def placement(row: dict[str, Any]) -> Placement:
        _fields(row, {"key", "ref"}, ("pose", "substance", "role", "label"))
        item = resolve(row["ref"])
        pose = row.get("pose", {"center_mm": (0, 0, 0)})
        substance = None
        if "substance" in row:
            _fields(row["substance"], {"kind", "key"})
            substance = SubstanceRef(**row["substance"])
        return Placement(
            row["key"], item, _pose(pose), substance, row.get("role"), row.get("label")
        )

    def resolve(key: str) -> _Item:
        if not isinstance(key, str) or not key or key not in definitions:
            raise ValueError(f"unknown definition {key!r}")
        if key in active:
            raise ValueError(f"assembly cycle at {key!r}")
        if key in resolved:
            return resolved[key]
        active.add(key)
        record = definitions[key]
        if not isinstance(record, Mapping):
            raise ValueError(f"invalid definition {key!r}")
        kind = record.get("kind")
        if kind == "assembly":
            _fields(record, {"kind", "placements"})
            rows = record["placements"]
            if not isinstance(rows, (list, tuple)):
                raise ValueError(f"placements of {key!r} must be a list")
            item: _Item = Assembly(tuple(placement(row) for row in rows))
        elif kind == "csg":
            _fields(record, {"kind", "operation", "left", "right", "left_pose", "right_pose"})
            left, right = resolve(record["left"]), resolve(record["right"])
            if isinstance(left, (Assembly, ProfileSlab, TriangleShell)) or isinstance(
                right, (Assembly, ProfileSlab, TriangleShell)
            ):
                raise ValueError("CSG operands must be solids")
            item = CSG(
                record["operation"],
                left,
                right,
                left_pose=_pose(record["left_pose"]),
                right_pose=_pose(record["right_pose"]),
            )
        elif isinstance(kind, str) and kind in _SOLIDS:
            solid = _SOLIDS[kind]
            _fields(record, {"kind", *solid.__dataclass_fields__})
            item = solid(**{k: v for k, v in record.items() if k != "kind"})
        else:
            raise ValueError(f"unknown definition kind {kind!r}")
        active.remove(key)
        resolved[key] = item
        return item

    result = resolve("root")
    if not isinstance(result, Assembly) or len(resolved) != len(definitions):
        raise ValueError("expected a root assembly with no unused definitions")
    return result
