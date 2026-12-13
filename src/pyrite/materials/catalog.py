"""Immutable material catalog loaded from the packaged TOML schema.

The public module owns catalog loading, caching, and the default singleton. Schema
records and parsing helpers live in private sibling modules.
"""

import functools
from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import cast

from .. import _config_presets
from .._absorption_pruning_profile import profile_absorption_prunings
from .._catalog_layout import CatalogLayoutError, Sources, catalog_root, selected_catalog
from .._catalog_layout import load_raw as _load_raw
from .._catalog_layout import read_sources as _read_sources
from .._cone_split_profile import profile_cone_splits
from .._cxr_vocabulary import translate_catalog_fields
from .._photon_config import PhotonTransport
from ._beam_detector_parse import _parse_beams, _parse_detectors
from ._catalog_decode import CxrGridByEnergy, _Errors, _grid
from ._curves import resolve_object_curves
from ._gratings import parse_gratings
from ._mosaic_selection import validate_mosaic_selection
from ._named_filters import resolve_named_filters
from ._named_targets import resolve_named_targets
from ._parse import (
    _load_profile_artifacts,
    _parse_crystals,
    _parse_energy_grids,
    _parse_materials,
    _parse_media,
    _parse_profile_cxr_grid_policy,
    _parse_profiles,
)
from ._schema import (
    _PROFILE_SCALAR_NUMERICS_KEYS,
    CrystalInfo,
    CrystalSpec,
    LayerSpec,
    MaterialCatalog,
    MaterialConfigError,
    MaterialSpec,
    MaterialValidationSpec,
    MediumSpec,
    ScanSpec,
)


def load_material_catalog(
    path: Path | None = None,
    *,
    profile: str = "standard",
) -> MaterialCatalog:
    """Load, validate, and deeply freeze a material catalog.

    Parameters
    ----------
    path
        Single-file TOML catalog or catalog directory (one file per object).
        ``None`` loads the selected catalog directory (packaged by default).
    profile
        Profile whose inherited scan grids and artifact references are resolved.

    Returns
    -------
    MaterialCatalog
        Validated immutable schema-version-1 catalog.

    Raises
    ------
    MaterialConfigError
        If the file cannot be read, parsed, or validated for ``profile``.
    """
    source = selected_catalog() if path is None else Path(path)

    try:
        sources = _read_sources(source)
    except CatalogLayoutError as exc:
        raise MaterialConfigError(exc.messages) from exc
    except OSError as exc:
        raise MaterialConfigError((f"{source}: {exc}",)) from exc

    return _load_material_catalog_cached(source, sources, profile, catalog_root(source).resolve())


def _catalog_from_text(text: str, *, path: Path, profile: str = "standard") -> MaterialCatalog:
    """Validate an editor draft with the selected asset root, without writing it.

    A synthetic single-file origin retains the same relative CIF, GDF and grid
    artifact resolution as a temporary file beside the selected catalog. This
    also works before a new user layer exists.
    """
    root = catalog_root(path).resolve()
    origin = root / ".pyrite-catalog-draft.toml"
    return _load_material_catalog_cached(
        origin, ((origin.name, text.encode("utf-8")),), profile, root
    )


@functools.lru_cache(maxsize=32)
def _load_material_catalog_cached(
    source: Path,
    sources: Sources,
    profile: str,
    _asset_root: Path,
) -> MaterialCatalog:
    # Referenced asset paths depend on the selected user-layer root as well
    # as source bytes. Keep that root in the parse-cache key.
    errors = _Errors()

    try:
        raw = _load_raw(sources, origin=source)
    except CatalogLayoutError as exc:
        raise MaterialConfigError(exc.messages) from exc

    if not isinstance(raw, Mapping):
        raise MaterialConfigError((f"{source}: root must be a table",))

    try:
        translate_catalog_fields(raw)
    except ValueError as exc:
        raise MaterialConfigError((str(exc),)) from exc

    errors.keys(
        raw,
        "catalog",
        {
            "schema_version",
            "profiles",
            "crystals",
            "media",
            "materials",
            "energy_grids",
            "beams",
            "detectors",
            "filters",
            "targets",
            "gratings",
            *_config_presets.TABLES,
        },
    )
    version = raw.get("schema_version")
    if type(version) is not int or version != 1:
        errors.add("schema_version", "must equal 1")
    for key in ("profiles", "crystals", "media", "materials"):
        if key not in raw:
            errors.add(key, "missing required table")
    preset_tables, profile_rows, profile_preset_refs = _resolve_presets(raw, errors)
    named_filters, profile_rows, profile_filter_refs = resolve_named_filters(
        raw.get("filters"), profile_rows, errors
    )
    profiles = _parse_profiles(profile_rows, errors)
    beams = _parse_beams(raw.get("beams", {}), errors)
    detectors, detector_labels = _parse_detectors(raw.get("detectors", {}), errors)
    gratings = parse_gratings(raw.get("gratings", {}), errors)
    profile_artifacts, profile_energy_grid_refs = _load_profile_artifacts(
        source, profiles, profile, errors
    )
    crystals = _parse_crystals(raw.get("crystals"), errors, source=source)
    media = _parse_media(raw.get("media"), errors)
    energy_grids = _parse_energy_grids(raw.get("energy_grids", {}), errors)
    resolved_energy_grid_refs: dict[str, str] = {}
    materials = _parse_materials(
        raw.get("materials"),
        crystals,
        media,
        energy_grids,
        errors,
        profiles,
        profile_artifacts,
        resolved_energy_grid_refs,
        profile_name=profile,
    )
    named_targets, materials, profile_target_refs = resolve_named_targets(
        raw.get("targets"), profiles, materials, crystals, media, errors
    )
    if errors.items:
        raise MaterialConfigError(errors.items, profile=profile)
    mosaic_selections = _resolve_profile_mosaic(profiles, materials, crystals, errors)
    profile_memberships = {
        name: tuple(cast("list[str]", row["materials"]))
        for name, row in profiles.items()
        if isinstance(row.get("materials"), list)
    }
    profile_beams = _resolve_profile_beams(profiles, beams, source, errors)
    if errors.items:
        raise MaterialConfigError(errors.items, profile=profile)
    profile_detectors = _resolve_profile_detectors(profiles, detectors, errors)
    if errors.items:
        raise MaterialConfigError(errors.items, profile=profile)
    profile_emissions = {
        name: cast(str, row["emission"])
        for name, row in profiles.items()
        if isinstance(row.get("emission"), str)
    }
    profile_temporal_profiles = {
        name: True for name, row in profiles.items() if row.get("temporal_profile") is True
    }
    profile_precisions = {
        name: MappingProxyType(dict(cast("Mapping[str, object]", row["precision"])))
        for name, row in profiles.items()
        if isinstance(row.get("precision"), Mapping)
    }
    profile_cxr_grid_policies = {
        name: MappingProxyType(dict(cast("Mapping[str, object]", row["line_grid_policy"])))
        for name, row in profiles.items()
        if isinstance(row.get("line_grid_policy"), Mapping)
    }
    profile_transport_numerics = _resolve_profile_transport_numerics(profiles, errors)
    if errors.items:
        raise MaterialConfigError(errors.items, profile=profile)
    profile_filters = {
        name: cast(tuple[Mapping[str, object], ...], row["filters"])
        for name, row in profiles.items()
        if isinstance(row.get("filters"), tuple)
    }
    profile_physical_detectors = {
        name: cast(Mapping[str, object], row["physical_detector"])
        for name, row in profiles.items()
        if isinstance(row.get("physical_detector"), Mapping)
    }
    profile_detector_sets = _resolve_profile_detector_sets(
        profiles, detectors, profile_detectors, profile_physical_detectors, errors
    )
    curves = resolve_object_curves(source, detectors, profile_detector_sets, gratings, errors)
    if errors.items:
        raise MaterialConfigError(errors.items, profile=profile)
    return MaterialCatalog(
        schema_version=1,
        crystals=MappingProxyType(crystals),
        media=MappingProxyType(media),
        materials=MappingProxyType(materials),
        material_keys=tuple(materials),
        profile_names=tuple(profiles),
        profile_memberships=MappingProxyType(profile_memberships),
        profile_beams=MappingProxyType(profile_beams),
        profile_detectors=MappingProxyType(profile_detectors),
        profile_emissions=MappingProxyType(profile_emissions),
        profile_mosaic_selections=MappingProxyType(mosaic_selections),
        profile_temporal_profiles=MappingProxyType(profile_temporal_profiles),
        profile_precisions=MappingProxyType(profile_precisions),
        profile_cone_splits=MappingProxyType(profile_cone_splits(profiles)),
        profile_absorption_prunings=MappingProxyType(profile_absorption_prunings(profiles)),
        profile_transport_numerics=MappingProxyType(profile_transport_numerics),
        profile_cxr_grid_policies=MappingProxyType(profile_cxr_grid_policies),
        profile_photon_transports=_resolve_profile_photon_transports(profiles),
        profile_filters=MappingProxyType(profile_filters),
        named_filters=named_filters,
        named_targets=named_targets,
        profile_target_refs=profile_target_refs,
        profile_filter_refs=profile_filter_refs,
        profile_physical_detectors=MappingProxyType(profile_physical_detectors),
        profile_detector_sets=MappingProxyType(profile_detector_sets),
        profile_energy_grid_refs=MappingProxyType(profile_energy_grid_refs),
        resolved_energy_grid_refs=MappingProxyType(resolved_energy_grid_refs),
        beams=MappingProxyType(beams),
        beam_keys=tuple(beams),
        detectors=MappingProxyType(detectors),
        detector_labels=MappingProxyType(detector_labels),
        detector_keys=tuple(detectors),
        preset_tables=preset_tables,
        profile_preset_refs=profile_preset_refs,
        gratings=MappingProxyType(gratings),
        curves=MappingProxyType(curves),
    )


def _resolve_profile_photon_transports(profiles):
    return MappingProxyType(
        {
            name: selection
            for name, row in profiles.items()
            if isinstance(selection := row.get("photon_transport"), PhotonTransport)
        }
    )


def _resolve_profile_mosaic(
    profiles: Mapping[str, Mapping[str, object]],
    materials: Mapping[str, MaterialSpec],
    crystals: Mapping[str, CrystalSpec],
    errors: _Errors,
) -> dict[str, tuple[str | None, float | None]]:
    selections: dict[str, tuple[str | None, float | None]] = {}
    for name, row in profiles.items():
        grade = row.get("mosaic_grade")
        fwhm_deg = row.get("mosaic_fwhm_deg")
        if grade is None and fwhm_deg is None:
            continue
        try:
            validate_mosaic_selection(grade, fwhm_deg)
        except ValueError as exc:
            errors.add(f"profiles.{name}", str(exc))
            continue
        if isinstance(grade, str):
            for key in cast("list[str]", row.get("materials", list(materials))):
                if key not in materials:
                    continue  # Profile membership validation owns this error.
                crystal = crystals[materials[key].crystal_key]
                try:
                    crystal.grade_fwhm_deg(grade)
                except ValueError as exc:
                    errors.add(f"profiles.{name}.mosaic_grade", str(exc))
        selections[name] = (
            cast("str | None", grade),
            None if fwhm_deg is None else float(cast("float", fwhm_deg)),
        )
    return selections


def _resolve_profile_beams(
    profiles: Mapping[str, Mapping[str, object]],
    beams: Mapping[str, Mapping[str, object]],
    source: Path,
    errors: _Errors,
) -> dict[str, Mapping[str, object]]:
    """Resolve value-only beam specs, then anchor relative GDF asset paths."""
    resolved: dict[str, Mapping[str, object]] = {}
    for name, row in profiles.items():
        value = row.get("beam")
        if isinstance(value, Mapping):
            resolved[name] = MappingProxyType(dict(cast("Mapping[str, object]", value)))
            continue
        if not isinstance(value, str):
            continue
        named = beams.get(value)
        if named is None:
            errors.add(f"profiles.{name}.beam", f"unknown beam {value!r}")
            continue
        # The reference name and display label must not shape the beam payload.
        resolved[name] = MappingProxyType({k: v for k, v in named.items() if k != "label"})
    for name, fields in resolved.items():
        if "gdf_path" not in fields:
            continue
        beam_path = Path(str(fields["gdf_path"])).expanduser()
        if not beam_path.is_absolute():
            beam_path = catalog_root(source) / beam_path
        resolved[name] = MappingProxyType({**fields, "gdf_path": str(beam_path.resolve())})
    return resolved


def _resolve_profile_detectors(
    profiles: Mapping[str, Mapping[str, object]],
    detectors: Mapping[str, Mapping[str, object]],
    errors: _Errors,
) -> dict[str, Mapping[str, object]]:
    """Resolve the legacy scalar detector field, retaining validated inline specs."""
    resolved: dict[str, Mapping[str, object]] = {}
    for name, row in profiles.items():
        value = row.get("detector")
        if isinstance(value, Mapping):
            # _parse_profiles already validated the inline block.
            resolved[name] = cast("Mapping[str, object]", value)
            continue
        if not isinstance(value, str):
            continue
        named = detectors.get(value)
        if named is None:
            errors.add(f"profiles.{name}.detector", f"unknown detector {value!r}")
            continue
        resolved[name] = named
    return resolved


def _resolve_profile_transport_numerics(
    profiles: Mapping[str, Mapping[str, object]], errors: _Errors
) -> dict[str, Mapping[str, object]]:
    """Freeze scalar numerical controls and decoded electron-count sweeps."""
    resolved: dict[str, Mapping[str, object]] = {}
    for name, row in profiles.items():
        numerics = {key: row[key] for key in _PROFILE_SCALAR_NUMERICS_KEYS if key in row}
        for key in ("n_electrons", "n_electrons_brem"):
            if key not in row:
                continue
            grid = _grid(row[key], f"profiles.{name}.{key}", errors)
            if grid is not None:
                numerics[key] = tuple(int(value) for value in grid)
        if numerics:
            resolved[name] = MappingProxyType(numerics)
    return resolved


def _resolve_detector_collection(
    declared: Mapping[str, object],
    detectors: Mapping[str, Mapping[str, object]],
    path: str,
    errors: _Errors,
) -> dict[str, Mapping[str, object]]:
    """Resolve a validated explicit detector collection without legacy fallbacks."""
    resolved: dict[str, Mapping[str, object]] = {}
    for detector_id, value in declared.items():
        if not isinstance(value, str):
            resolved[detector_id] = cast(Mapping[str, object], value)
            continue
        spec = detectors.get(value)
        if spec is None:
            errors.add(f"{path}.{detector_id}", f"unknown detector {value!r}")
            continue
        resolved[detector_id] = spec
    return resolved


def _resolve_profile_detector_sets(
    profiles: Mapping[str, Mapping[str, object]],
    detectors: Mapping[str, Mapping[str, object]],
    profile_detectors: Mapping[str, Mapping[str, object]],
    profile_physical_detectors: Mapping[str, Mapping[str, object]],
    errors: _Errors,
) -> dict[str, Mapping[str, Mapping[str, object]]]:
    """Resolve explicit detector sets or synthesize the legacy/default collection."""
    sets: dict[str, Mapping[str, Mapping[str, object]]] = {}
    for name, row in profiles.items():
        declared = row.get("detectors")
        if isinstance(declared, Mapping):
            resolved = _resolve_detector_collection(
                declared, detectors, f"profiles.{name}.detectors", errors
            )
        else:
            resolved = {}
            if name in profile_physical_detectors:
                resolved["physical"] = profile_physical_detectors[name]
            if name in profile_detectors:
                resolved["default"] = profile_detectors[name]
            if not resolved:
                resolved["default"] = MappingProxyType({})
        sets[name] = MappingProxyType(resolved)
    return sets


def _resolve_presets(
    raw: Mapping[str, object], errors: _Errors
) -> tuple[
    Mapping[str, Mapping[str, Mapping[str, object]]], object, Mapping[str, Mapping[str, str]]
]:
    """Validate physics/numerics presets and fold them into referencing profiles.

    Returns the frozen valid presets and each profile's references, both keyed
    by table, and the profile rows to parse (ADR-0021).
    """
    presets: dict[_config_presets.PresetKind, dict[str, Mapping[str, object]]] = {}
    for kind in _config_presets.KINDS:
        table = raw.get(kind.table, {})
        if not isinstance(table, Mapping):
            errors.add(kind.table, "must be a table")
            table = {}
        valid = presets[kind] = {}
        for name, row in table.items():
            problems = _config_presets.preset_errors(kind, name, row)
            for path, message in problems:
                errors.add(path, message)
            if problems:
                continue
            if "line_grid_policy" in row:
                _parse_profile_cxr_grid_policy(
                    row["line_grid_policy"], f"{kind.table}.{name}.line_grid_policy", errors
                )
            valid[name] = cast("Mapping[str, object]", row)
    rows, references, problems = _config_presets.resolve_profile_rows(raw.get("profiles"), presets)
    for path, message in problems:
        errors.add(path, message)
    frozen = {
        kind.table: MappingProxyType(
            {name: _config_presets.frozen_preset(row) for name, row in rows_by_name.items()}
        )
        for kind, rows_by_name in presets.items()
    }
    refs = {table: MappingProxyType(mapping) for table, mapping in references.items()}
    return MappingProxyType(frozen), rows, MappingProxyType(refs)


_DEFAULT_CATALOG: MaterialCatalog | None = None
_DEFAULT_CATALOG_LOCK = Lock()


# Test hook: clear the parse cache (e.g. after monkeypatching CIF loaders).
load_material_catalog.cache_clear = _load_material_catalog_cached.cache_clear  # ty: ignore[missing-attribute]


def _get_default_catalog() -> MaterialCatalog:
    """Load the bundled catalog once, on first package-level access."""
    global _DEFAULT_CATALOG
    if _DEFAULT_CATALOG is None:
        with _DEFAULT_CATALOG_LOCK:
            if _DEFAULT_CATALOG is None:
                _DEFAULT_CATALOG = load_material_catalog()
    return _DEFAULT_CATALOG


def _refresh_default_catalog(catalog: MaterialCatalog) -> None:
    """Refresh loaded PyRITE conveniences without mutating immutable snapshots.

    Domain modules retain imported default catalog bindings. Replace only those
    bindings that still refer to the old singleton, leaving explicit catalogs
    alone. The mutable compatibility crystal/label registries update in place
    so existing references to those registries also see newly registered keys.
    """
    import sys

    global _DEFAULT_CATALOG
    with _DEFAULT_CATALOG_LOCK:
        previous = _DEFAULT_CATALOG
        _DEFAULT_CATALOG = catalog
        for name, module in tuple(sys.modules.items()):
            if name.startswith("pyrite.") and module is not None:
                namespace = vars(module)
                if previous is not None and namespace.get("CATALOG") is previous:
                    namespace["CATALOG"] = catalog
                if previous is not None and namespace.get("MATERIALS") is previous.material_keys:
                    namespace["MATERIALS"] = catalog.material_keys
        package = sys.modules.get("pyrite.materials")
        if package is not None:
            namespace = vars(package)
            namespace["CATALOG"] = catalog
            if "MATERIALS" in namespace:
                namespace["MATERIALS"] = catalog.material_keys
            labels = namespace.get("MATERIAL_LABELS")
            if isinstance(labels, dict):
                labels.clear()
                labels.update({key: spec.label for key, spec in catalog.materials.items()})
        crystal_module = sys.modules.get("pyrite.materials.crystal")
        if crystal_module is not None:
            registry = vars(crystal_module).get("CRYSTALS")
            if registry is not None:
                projected = crystal_module.load_crystals(catalog)
                registry.clear()
                registry.update(projected)
            basis_cache = vars(crystal_module).get("_RECIP_BASIS_CACHE")
            if basis_cache is not None:
                basis_cache.clear()


__all__ = [
    "CrystalInfo",
    "CrystalSpec",
    "LayerSpec",
    "CxrGridByEnergy",
    "MaterialCatalog",
    "MaterialConfigError",
    "MaterialSpec",
    "MaterialValidationSpec",
    "MediumSpec",
    "ScanSpec",
    "load_material_catalog",
]
