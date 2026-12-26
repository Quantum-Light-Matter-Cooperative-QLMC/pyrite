"""Read one openPMD-beamphysics species as independent, unit-converted arrays."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import h5py

_FIELDS = ("x", "y", "z", "px", "py", "pz", "t", "status", "weight")


def _select_group(root: h5py.Group) -> h5py.Group:
    """Accept a direct species, or a container with exactly one species below it."""
    import h5py

    if not isinstance(root, h5py.Group):
        raise ValueError(f"{root.name} is not a group")
    if "speciesType" in root.attrs:
        return root
    matches = []

    def collect(name, node):
        if isinstance(node, h5py.Group) and "speciesType" in node.attrs:
            matches.append(name)

    root.visititems(collect)
    if len(matches) != 1:
        raise ValueError(
            f"expected one BeamPhysics species group under {root.name}, found {len(matches)}; "
            "select a unique group with group="
        )
    return root[matches[0]]


def _validate_component(group: h5py.Group, name: str, count: int) -> None:
    """Reject ambiguous conversions before upstream expands constants or adds offsets."""
    from beamphysics.readers import expected_record_unit_dimension, is_constant_component

    component = group[name]
    attrs = component.attrs
    scale = attrs.get("unitSI")
    if scale is None or np.ndim(scale) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{name} requires finite positive unitSI")
    record = name.partition("/")[0]
    dimension = attrs.get("unitDimension", group[record].attrs.get("unitDimension"))
    if not np.array_equal(dimension, expected_record_unit_dimension[record]):
        raise ValueError(f"{name} requires compatible unitDimension")
    shape = np.atleast_1d(attrs["shape"]) if is_constant_component(component) else component.shape
    if tuple(shape) != (count,):
        raise ValueError(f"{name} shape does not match numParticles={count}")


def _read_species(group: h5py.Group) -> dict[str, Any]:
    from beamphysics.readers import (
        component_from_alias,
        load_species_data,
        load_time_offset,
        offset_component_name,
    )

    count = np.asarray(group.attrs["numParticles"]).item()
    if not isinstance(count, int) or count <= 0:
        raise ValueError("numParticles must be a positive integer")
    # Require explicit status and charge weights. Upstream otherwise defaults
    # to all live and assigns uniform weights from totalCharge.
    for key in _FIELDS:
        name = component_from_alias[key]
        _validate_component(group, name, count)
        offset = offset_component_name(name)
        if offset in group:
            _validate_component(group, offset, count)

    data = load_species_data(group, include_time_offset=False)
    # A common epoch cancels from all arrival-time differences. Remove it
    # before addition to retain short bunches at large absolute timestamps.
    offsets = np.asarray(load_time_offset(group), dtype=np.float64)
    if offsets.ndim:
        first = np.argmax(data["status"] == 1)
        times = data["t"]
        data["t"] = (times - times[first]) + (offsets - offsets[first])
    elif not np.isfinite(offsets):
        raise ValueError("timeOffset must be finite")
    return {key: data[key] for key in ("species", *_FIELDS)}


def read_openpmd(path: str | Path, group: str | None) -> tuple[dict[str, Any], str]:
    """Read a selected species in m, eV/c, relative s and C, returning its absolute path."""
    import h5py

    if group is not None and (not isinstance(group, str) or not group):
        raise ValueError("group must be a nonempty HDF5 group path")
    try:
        with h5py.File(path, "r") as file:
            species = _select_group(file if group is None else file[group])
            return _read_species(species), species.name
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read openPMD beam {path} (group={group!r}): {exc}") from exc
