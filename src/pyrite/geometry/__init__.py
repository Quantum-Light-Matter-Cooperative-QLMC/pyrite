"""Public sample geometry, targets, and physical bodies.

This is a lazy canonical import facade. Existing root and implementation imports
remain valid and refer to the same objects; no configuration is converted here.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyrite.bodies import (
        RectangularBody as RectangularBody,
    )
    from pyrite.bodies import (
        SubstanceRef as SubstanceRef,
    )
    from pyrite.campaign.assembly import CSG as CSG
    from pyrite.campaign.assembly import Assembly as Assembly
    from pyrite.campaign.assembly import Box as Box
    from pyrite.campaign.assembly import Cylinder as Cylinder
    from pyrite.campaign.assembly import PhotonSceneInspection as PhotonSceneInspection
    from pyrite.campaign.assembly import Placement as Placement
    from pyrite.campaign.assembly import ProfileSlab as ProfileSlab
    from pyrite.campaign.assembly import Quadric as Quadric
    from pyrite.campaign.assembly import RayCrossing as RayCrossing
    from pyrite.campaign.assembly import RaySpan as RaySpan
    from pyrite.campaign.assembly import Sphere as Sphere
    from pyrite.campaign.assembly_photons import prepare_photon_geometry as prepare_photon_geometry
    from pyrite.campaign.filter_presets import load_filter as load_filter
    from pyrite.campaign.filter_presets import load_filters as load_filters
    from pyrite.campaign.geometry import (
        BlazedGrooves as BlazedGrooves,
    )
    from pyrite.campaign.geometry import (
        CrystalCut as CrystalCut,
    )
    from pyrite.campaign.geometry import (
        Footprint as Footprint,
    )
    from pyrite.campaign.geometry import (
        Layer as Layer,
    )
    from pyrite.campaign.geometry import (
        Slab as Slab,
    )
    from pyrite.campaign.geometry import (
        Stack as Stack,
    )
    from pyrite.campaign.target import Target as Target
    from pyrite.campaign.target_presets import load_target as load_target
    from pyrite.instrument import Filter as Filter
    from pyrite.instrument.model import FilterPlate as FilterPlate
    from pyrite.instrument.model import Slit as Slit

_EXPORTS = {
    "prepare_photon_geometry": ("pyrite.campaign.assembly_photons", "prepare_photon_geometry"),
    "Assembly": ("pyrite.campaign.assembly", "Assembly"),
    "Box": ("pyrite.campaign.assembly", "Box"),
    "CSG": ("pyrite.campaign.assembly", "CSG"),
    "Cylinder": ("pyrite.campaign.assembly", "Cylinder"),
    "PhotonSceneInspection": ("pyrite.campaign.assembly", "PhotonSceneInspection"),
    "Placement": ("pyrite.campaign.assembly", "Placement"),
    "RayCrossing": ("pyrite.campaign.assembly", "RayCrossing"),
    "RaySpan": ("pyrite.campaign.assembly", "RaySpan"),
    "ProfileSlab": ("pyrite.campaign.assembly", "ProfileSlab"),
    "Quadric": ("pyrite.campaign.assembly", "Quadric"),
    "Sphere": ("pyrite.campaign.assembly", "Sphere"),
    "BlazedGrooves": ("pyrite.campaign.geometry", "BlazedGrooves"),
    "CrystalCut": ("pyrite.campaign.geometry", "CrystalCut"),
    "Filter": ("pyrite.instrument", "Filter"),
    "FilterPlate": ("pyrite.instrument", "FilterPlate"),
    "Footprint": ("pyrite.campaign.geometry", "Footprint"),
    "Layer": ("pyrite.campaign.geometry", "Layer"),
    "load_target": ("pyrite.campaign.target_presets", "load_target"),
    "load_filter": ("pyrite.campaign.filter_presets", "load_filter"),
    "load_filters": ("pyrite.campaign.filter_presets", "load_filters"),
    "RectangularBody": ("pyrite.bodies", "RectangularBody"),
    "Slab": ("pyrite.campaign.geometry", "Slab"),
    "Slit": ("pyrite.instrument", "Slit"),
    "Stack": ("pyrite.campaign.geometry", "Stack"),
    "SubstanceRef": ("pyrite.bodies", "SubstanceRef"),
    "Target": ("pyrite.campaign.target", "Target"),
}

__all__ = [
    "prepare_photon_geometry",
    "Assembly",
    "Box",
    "CSG",
    "Cylinder",
    "PhotonSceneInspection",
    "Placement",
    "RayCrossing",
    "RaySpan",
    "ProfileSlab",
    "Quadric",
    "Sphere",
    "BlazedGrooves",
    "CrystalCut",
    "Filter",
    "FilterPlate",
    "Footprint",
    "Layer",
    "load_filter",
    "load_filters",
    "load_target",
    "RectangularBody",
    "Slab",
    "Slit",
    "Stack",
    "SubstanceRef",
    "Target",
]


def __getattr__(name: str) -> Any:
    """Resolve a canonical API name without eagerly loading numerical engines."""
    try:
        module, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
