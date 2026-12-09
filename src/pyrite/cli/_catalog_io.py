"""Shared TOML helpers for catalog-editing CLI commands.

Catalog document accessors (``RANGES``, ``*_rows``, ``range_values`` ...) are
owned by :mod:`pyrite.campaign._profile_document`; they are re-exported here so
CLI commands keep one import surface.
"""

from pathlib import Path
from typing import Any

import tomlkit

from pyrite._catalog_layout import (
    BundledProfileError,
    bundled_catalog,
    object_sources,
    read_raw_with_origins,
    read_text,
    write_text,
)
from pyrite._cxr_vocabulary import CATALOG_FIELDS, REMOVED_CATALOG_KEYS
from pyrite.campaign._profile_document import (  # noqa: F401
    RANGES,
    beam_rows,
    detector_rows,
    display,
    material_rows,
    profile_overrides,
    profile_rows,
    range_values,
    values_item,
)
from pyrite.campaign.profile_filters import filter_rows  # noqa: F401
from pyrite.console.config import catalog_path
from pyrite.console.output import CLIError

_CATALOG_PATH = bundled_catalog()
DEFAULT_PROFILE = "standard"


def active_catalog_path() -> Path:
    """Selected catalog, retaining the legacy test override for the default."""
    selected = catalog_path()
    return _CATALOG_PATH if selected == bundled_catalog().resolve() else selected


def require_writable_object(table, name):
    """Reject bundled mutations before asking for confirmation."""
    from pyrite._catalog_layout import require_writable_object as check

    check(active_catalog_path(), table, name)


def require_new_object(rows, kind, name):
    """Reserve existing names case-insensitively, matching directory catalogs."""
    existing = next((key for key in rows if key.casefold() == name.casefold()), None)
    if existing is not None:
        raise ValueError(
            f"{kind} {name!r} already exists as {existing!r}; "
            f"choose a new name or edit it with: pyrite {kind} set {existing}"
        )


def current_text(path=None):
    """Return the catalog as one TOML text (a directory is assembled)."""
    return read_text(active_catalog_path() if path is None else path)


def catalog_text(path=None):
    text = current_text(path)
    from .._cxr_vocabulary import translate_catalog_text

    return text, tomlkit.parse(translate_catalog_text(text))


# The editor accepts historical grid names. List commands do not project
# these fields, so a lone historical spelling need not trigger a reparse.
_LISTING_GRID_ALIASES = {key: CATALOG_FIELDS[key] for key in ("E_grid_cxr", "E_grid_cxr_by_energy")}
_LEGACY_LISTING_KEYS = frozenset(REMOVED_CATALOG_KEYS) | (
    frozenset((*CATALOG_FIELDS.values(), "line_by_energy")).difference(
        _LISTING_GRID_ALIASES.values()
    )
)
_LISTING_NAME_KEYS = frozenset(CATALOG_FIELDS)


def _has_legacy_listing_keys(value: Any) -> bool:
    """Detect keys requiring the editor's original diagnostics or translation."""
    if isinstance(value, dict):
        if _LEGACY_LISTING_KEYS.intersection(value):
            return True
        if any(new in value and old in value for new, old in _LISTING_GRID_ALIASES.items()):
            return True
        return any(_has_legacy_listing_keys(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_legacy_listing_keys(child) for child in value)
    return False


def _listing_names_safe(document: dict[str, Any]) -> bool:
    """Refuse unusual projected names that the text adapter could rewrite."""
    for table in ("profiles", "beams", "detectors"):
        rows = document.get(table, {})
        if not isinstance(rows, dict) or _LISTING_NAME_KEYS.intersection(rows):
            return False
        for row in rows.values():
            if not isinstance(row, dict):
                return False
            if row.get("label") is not None and not isinstance(row["label"], str):
                return False
            if table != "profiles":
                continue
            for key in ("overrides", "energy_grid_refs", "detectors"):
                names = row.get(key, {})
                if isinstance(names, dict) and _LISTING_NAME_KEYS.intersection(names):
                    return False
    return True


def _editable_listing(table: str):
    """Compatibility path for malformed or vocabulary-sensitive documents."""
    path = active_catalog_path()
    _, document = catalog_text(path)
    return document, object_sources(path, table)


def catalog_listing(table: str):
    """Read only the fields needed by profile, beam and detector list commands.

    List payloads use names, references, labels and counts, not translated
    numerical fields. Parse all files (including unrelated objects) to retain
    syntax checking, but avoid the TOMLKit assemble/serialize/reparse cycle.
    Fall back to the editor for its established diagnostics and alias semantics.
    The returned document is not suitable for editing or scientific validation.
    """
    try:
        document, sources = read_raw_with_origins(active_catalog_path(), table)
    except (OSError, ValueError):
        return _editable_listing(table)
    if _has_legacy_listing_keys(document) or not _listing_names_safe(document):
        return _editable_listing(table)
    return document, sources


def is_unchanged(document, original):
    """Compare edits in the same vocabulary as the editable catalog view."""
    from .._cxr_vocabulary import translate_catalog_text

    return document.as_string() == tomlkit.parse(translate_catalog_text(original)).as_string()


def render_catalog(document):
    """Serialize an editable catalog using canonical names in the same order."""
    from .._cxr_vocabulary import translate_catalog_text

    return translate_catalog_text(document.as_string(), canonical=True)


def validated_catalog(path, text, *, profile="standard"):
    """Parse proposed catalog ``text`` beside ``path`` and return the catalog.

    ``profile`` selects whose energy-grid references are resolved, as a run
    would.
    """
    from pyrite.catalog_edit import validate as validate_draft

    return validate_draft(path, text, profile=profile)


def validate(path, text):
    """Load ``text`` as the catalog at ``path`` would, without touching it."""
    validated_catalog(path, text)


def atomic_write(path, text):
    """Store ``text``; a directory catalog rewrites only changed object files.

    Refusing to change a bundled demo profile is a runtime failure (exit 1)
    naming the ``create --from`` copy, not a traceback.
    """
    from .._cxr_vocabulary import translate_catalog_text

    text = translate_catalog_text(text, canonical=True)
    try:
        write_text(path, text)
    except BundledProfileError as exc:
        raise CLIError(str(exc)) from None


def beams_table(document):
    """Return the writable top-level ``[beams]`` table, creating it if absent."""
    beams = document.get("beams")
    if beams is None:
        beams = tomlkit.table()
        document["beams"] = beams
    elif not isinstance(beams, dict):
        raise ValueError("catalog beams table must be a table")
    return beams


def detectors_table(document):
    """Return writable top-level ``[detectors]``, creating it if absent."""
    detectors = document.get("detectors")
    if detectors is None:
        detectors = tomlkit.table()
        document["detectors"] = detectors
    elif not isinstance(detectors, dict):
        raise ValueError("catalog detectors table must be a table")
    return detectors


def existing_profile(document, name):
    profiles = profile_rows(document)
    if name not in profiles:
        raise ValueError(f"unknown profile: {name}")
    return profiles[name]


def effective_range_rows(document, material, profile_name, *, catalog=None):
    """Report profile ranges, using the run's resolved scan for attached targets."""
    materials = material_rows(document)
    if material not in materials:
        raise ValueError(f"unknown material: {material}")
    profile = existing_profile(document, profile_name)
    override = profile_overrides(profile).get(material, {})
    if not isinstance(override, dict):
        raise ValueError(f"overrides.{material} must be a table")
    target = (
        None if catalog is None else catalog.profile_target_refs.get(profile_name, {}).get(material)
    )
    scan = catalog.materials[material].scan if catalog is not None and target is not None else None
    rows = []
    for label, key in RANGES.items():
        overridden = key in override
        source = "overridden" if overridden else "inherited"
        if scan is None:
            values = range_values(override if overridden else profile, key)
        else:
            values = getattr(scan, key).tolist()
            if key != "energy_keV":
                source = f"preset:{target}"
        rows.append(
            {
                "name": label,
                "catalog_key": key,
                "values": values,
                "source": source,
                "overridden": overridden,
            }
        )
    return rows
