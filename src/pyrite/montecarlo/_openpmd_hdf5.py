"""Read one openPMD-beamphysics species as independent, unit-converted arrays."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import h5py

_FIELDS = ("status", "x", "y", "z", "px", "py", "pz", "t", "weight")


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


def _component(group: h5py.Group, name: str, key: str, count: int) -> np.ndarray:
    """Read in ParticleGroup units, expanding constants after shape validation.

    BeamPhysics 0.18 adds offsets in the dataset dtype. Promote first so that
    adding a lab origin to float32 positions cannot collapse a bunch to a screen.
    """
    from beamphysics.readers import is_constant_component
    from beamphysics.units import pg_units

    component = group[name]
    attrs = component.attrs
    scale = attrs.get("unitSI")
    if scale is None or np.ndim(scale) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{name} requires finite positive unitSI")
    record = name.partition("/")[0]
    unit = pg_units(key)
    dimension = attrs.get("unitDimension", group[record].attrs.get("unitDimension"))
    if not np.array_equal(dimension, unit.unitDimension):
        raise ValueError(f"{name} requires compatible unitDimension")
    constant = is_constant_component(component)
    shape = np.atleast_1d(attrs["shape"]) if constant else component.shape
    if tuple(shape) != (count,):
        raise ValueError(f"{name} shape does not match numParticles={count}")
    values = np.asarray(attrs["value"] if constant else component[...])
    if values.dtype.kind not in "fiu" or (constant and values.size != 1):
        raise ValueError(f"{name} requires real numeric values")
    values = values.astype(np.float64, copy=False) * (float(scale) / unit.unitSI)
    return np.broadcast_to(values.reshape(()), (count,)) if constant else values


def _read_species(group: h5py.Group) -> dict[str, Any]:
    from beamphysics.readers import component_from_alias, offset_component_name

    count = np.asarray(group.attrs["numParticles"]).item()
    if type(count) is not int or count <= 0:
        raise ValueError("numParticles must be a positive integer")
    species = group.attrs["speciesType"]
    data = {"species": species.decode() if isinstance(species, bytes) else species}
    # Require explicit status and charge weights instead of implicit all-live
    # status and a uniform distribution inferred from totalCharge.
    for key in _FIELDS:
        name = component_from_alias[key]
        data[key] = _component(group, name, key, count)
        offset = offset_component_name(name)
        if offset not in group:
            continue
        delta = _component(group, offset, key, count)
        if key == "t":
            # Subtract the common epoch before addition to preserve very
            # short bunches. A constant offset cancels exactly.
            first = np.argmax(data["status"] == 1)
            if np.all(delta == delta[first]) and np.isfinite(delta[first]):
                continue
            data[key] = data[key] - data[key][first]
            delta = delta - delta[first]
        data[key] = data[key] + delta
    return data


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
