"""Catalog vocabulary adapters; resolved identity payloads keep historical keys."""

import re
from collections.abc import MutableMapping

#: Adaptive-sampling table fields: canonical TOML name -> stored vocabulary
#: (``pyrite._precision.STORED_KEYS``), the keys ``Precision.from_dict`` reads.
ADAPTIVE_SAMPLING_FIELDS = {
    "min_histories": "min_electrons",
    "max_histories": "max_electrons",
    "max_history_share": "max_electron_share",
    "min_effective_histories": "min_effective_electrons",
    "pilot_histories": "pilot_electrons",
    "brem_min_histories": "brem_min_electrons",
    "brem_max_histories": "brem_max_electrons",
}

CATALOG_FIELDS = {
    "cxr_histories": "n_electrons",
    "brem_histories": "n_electrons_brem",
    "adaptive_sampling": "precision",
    **ADAPTIVE_SAMPLING_FIELDS,
    "cxr_grid_policy": "line_grid_policy",
    "E_grid_cxr": "E_grid_line",
    "E_grid_cxr_by_energy": "E_grid_line_by_energy",
}

_CANONICAL_KEYS = {internal: key for key, internal in CATALOG_FIELDS.items()}

#: Removed spellings (#1007, #1253) and the canonical key replacing each, or
#: ``None`` for a key to delete. They error on read: an alias would keep two names
#: for one sampling control.
REMOVED_CATALOG_KEYS: dict[str, str | None] = {
    "cxr_trials": "cxr_histories",
    "brem_trials": "brem_histories",
    "cxr_electrons": "cxr_histories",
    "brem_electrons": "brem_histories",
    "n_electrons": "cxr_histories",
    "n_electrons_brem": "brem_histories",
    "precision": "adaptive_sampling",
    **{internal: key for key, internal in ADAPTIVE_SAMPLING_FIELDS.items()},
    "stability_blocks": "stability_checks",
    "block_histories": None,
    "block_electrons": None,
}


def catalog_key(key: str) -> str:
    """User-facing catalog spelling of a parsed field, for error messages."""
    return _CANONICAL_KEYS.get(key, key)


def _removed_key_message(key: str, prefix: str = "") -> str:
    replacement = REMOVED_CATALOG_KEYS[key]
    fix = (
        "delete it (transport chunks are sized automatically)"
        if replacement is None
        else f"rename it to {replacement!r}"
    )
    return f"{prefix}{key}: catalog key was removed; {fix}"


_ASSIGNMENT = re.compile(r"\s*=")
_BARE_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUOTED_PATH_PART = re.compile(r'"(?:\\.|[^"\\])*"|\'[^\']*\'')


def _is_catalog_header_key(prefix: str) -> bool:
    if not prefix.lstrip().startswith("["):
        return False
    prefix = _QUOTED_PATH_PART.sub("NAME", prefix.strip(" ["))
    parts = [part for part in prefix.split(".") if part]
    match parts:
        case [] | ["profiles", _, "overrides", _] | ["materials", _, "scan"]:
            return True
        case [kind, _]:
            return kind in {"profiles", "energy_grids", "numerics"}
        case _:
            return False


def _quoted_content_end(text: str, start: int, delimiter: str) -> int:
    """Find the end of a quoted token, honoring basic-string escapes."""
    cursor = start + len(delimiter)
    while cursor < len(text):
        if delimiter[0] == '"' and text[cursor] == "\\":
            cursor += 2
        elif text.startswith(delimiter, cursor):
            break
        else:
            cursor += 1
    return cursor


def _catalog_token(text: str, start: int) -> tuple[int, str, str]:
    """Scan one fragment; only bare and singly delimited keys are candidates."""
    character = text[start]
    if character == "#":
        stop = text.find("\n", start)
        return (len(text) if stop < 0 else stop), "", ""
    if character in {'"', "'"}:
        delimiter = character * (3 if text.startswith(character * 3, start) else 1)
        end = _quoted_content_end(text, start, delimiter)
        token = text[start + 1 : end] if len(delimiter) == 1 else ""
        return min(len(text), end + len(delimiter)), delimiter, token
    bare = _BARE_KEY.match(text, start)
    if bare is None:
        return start + 1, "", ""
    return bare.end(), "", bare[0]


def translate_catalog_text(text: str, *, canonical: bool = False) -> str:
    """Rename TOML keys without moving fields or changing unrelated fragments.

    Reading (``canonical=False``) raises ``ValueError`` on a removed key;
    ``canonical=True`` renders the editable view back to canonical names.
    """
    names = dict(_CANONICAL_KEYS if canonical else CATALOG_FIELDS)
    names["line_by_energy"] = "cxr_by_energy"
    removed = {} if canonical else REMOVED_CATALOG_KEYS

    output = []
    cursor = 0
    while cursor < len(text):
        start = cursor
        cursor, delimiter, token = _catalog_token(text, start)
        raw = text[start:cursor]
        if token in names or token in removed:
            prefix = text[text.rfind("\n", 0, start) + 1 : start]
            if _ASSIGNMENT.match(text, cursor) or _is_catalog_header_key(prefix):
                if token in removed:
                    raise ValueError(_removed_key_message(token))
                raw = delimiter + names[token] + delimiter
        output.append(raw)
    return "".join(output)


def translate_catalog_fields(value, *, canonical: bool = False, _path: str = ""):
    """Translate mutable catalog tables in place, preserving TOML comments.

    Reject duplicate spellings even if equal; silently choosing one would make
    subsequent profile edits ambiguous. Reading rejects removed keys. This
    adapter never processes persisted run records or identity payloads.
    """
    if isinstance(value, MutableMapping):
        if not canonical:
            for key in value:
                if key in REMOVED_CATALOG_KEYS:
                    raise ValueError(_removed_key_message(key, _path))
        if "line_by_energy" in value:
            if "cxr_by_energy" in value:
                raise ValueError("cannot specify both line_by_energy and cxr_by_energy")
            value["cxr_by_energy"] = value.pop("line_by_energy")
        for new, old in CATALOG_FIELDS.items():
            source, target = (old, new) if canonical else (new, old)
            if source in value:
                if target in value:
                    raise ValueError(f"cannot specify both {old} and {new}")
                value[target] = value.pop(source)
        for name, child in value.items():
            translate_catalog_fields(child, canonical=canonical, _path=f"{_path}{name}.")
    elif isinstance(value, (list, tuple)):
        for child in value:
            translate_catalog_fields(child, canonical=canonical, _path=_path)
    return value
