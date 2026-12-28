"""On-disk layout of a material catalog: one TOML file, or one file per object.

A catalog path is either a single schema-version-1 TOML file or a catalog
directory::

    catalog.toml            # root keys only (``schema_version``)
    <table>/<name>.toml     # body of ``[<table>.<name>]``, without the header
    cifs/                  # catalog-owned crystal structures
    curves/                # tabulated instrument curves (CSV or TOML)
    energy-grid-artifacts/ # immutable grid artifacts (not catalog source)

The object name is the file stem, so a name and its file cannot disagree and a
name cannot be defined twice. Entries whose name starts with ``.`` are ignored
(editor and atomic-write temporaries). Directory objects are ordered by name.

Readers get either the plain ``tomllib`` document (:func:`load_raw`) or one
assembled TOML text (:func:`read_text`) that CLI editors mutate as if it were a
single file; :func:`write_text` splits such a text back and rewrites only the
object files whose content changed. This module stays import-light (no
``pyrite.materials``) because shell completion and checkpoint identity read
catalog keys through it; ``tomlkit`` is imported only by the text round trip.
"""

import re
import tomllib
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from ._util.io import atomic_write_text
from .paths import data_dir

MANIFEST = "catalog.toml"
ARTIFACT_DIR = "energy-grid-artifacts"
CURVE_DIR = "curves"
#: Catalog-owned asset directories: referenced by objects, never parsed as tables.
ASSET_DIRS = ("cifs", CURVE_DIR)
OBJECT_TABLES = (
    "detectors",
    "profiles",
    "crystals",
    "media",
    "materials",
    "beams",
    "energy_grids",
    "physics",
    "numerics",
    "filters",
    "targets",
    "gratings",
)
LAYERED_TABLES = OBJECT_TABLES
_EXPECTED_ENTRIES = (
    ", ".join((MANIFEST, *(f"{name}/" for name in (*ASSET_DIRS, ARTIFACT_DIR)), "or one of"))
    + " "
    + ", ".join(f"{table}/" for table in OBJECT_TABLES)
)
_STEM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

Sources = tuple[tuple[str, bytes], ...]


class CatalogLayoutError(ValueError):
    """A catalog directory violates the one-object-per-file layout."""

    def __init__(self, messages: tuple[str, ...]):
        self.messages = messages
        super().__init__("\n".join(messages))


def bundled_catalog() -> Path:
    """Return the packaged catalog directory."""
    return data_dir() / "catalog"


def selected_catalog() -> Path:
    """Return the effective complete catalog for the current invocation."""
    from .console.config import catalog_path, resolve

    if resolve("catalog.path").source == "built-in default":
        return bundled_catalog()
    return catalog_path()


def user_layer() -> Path:
    """Return the user catalog layer (``catalog.user``) read over the bundled catalog."""
    from .console.config import user_catalog_path

    return user_catalog_path()


_BUNDLED_PROFILE_WRITES: ContextVar[bool] = ContextVar("bundled_profile_writes", default=False)


@contextmanager
def bundled_profile_writes() -> Generator[None]:
    """Maintainer context: edit bundled objects without the user layer."""
    token = _BUNDLED_PROFILE_WRITES.set(True)
    try:
        yield
    finally:
        _BUNDLED_PROFILE_WRITES.reset(token)


def is_layered(path: Path | str) -> bool:
    """Whether ``path`` is the bundled catalog read with the user layer's objects.

    False inside :func:`bundled_profile_writes`, where bundled objects are
    edited as a plain directory catalog.
    """
    return not _BUNDLED_PROFILE_WRITES.get() and Path(path).resolve() == bundled_catalog().resolve()


def catalog_root(path: Path | str) -> Path:
    """Directory that anchors artifacts and relative paths for ``path``.

    The bundled catalog is read-only package data, so its root is the user
    layer: energy-grid artifacts and candidate-validation files live there.
    """
    path = Path(path)
    if is_layered(path):
        return user_layer()
    return path if path.is_dir() else path.parent


def artifact_root(path: Path | str) -> Path:
    """Immutable grid-artifact store, separate from the default config catalog.

    Independently selected catalogs still own their own artifacts, as does an
    explicitly configured user layer (the remote staging contract).
    """
    if is_layered(path):
        from .console.config import resolve, user_artifact_dir
        from .paths import config_dir

        if resolve("catalog.user").source == "built-in default":
            selected = user_artifact_dir()
            legacy = config_dir() / ARTIFACT_DIR
            if not selected.exists() and legacy.is_dir() and not legacy.is_symlink():
                return legacy
            return selected
    return catalog_root(path) / ARTIFACT_DIR


def _visible(entries):
    return sorted(entry for entry in entries if not entry.name.startswith("."))


def _table_files(table_dir: Path, table: str, errors: list[str]) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    folded: dict[str, Path] = {}
    for entry in _visible(table_dir.iterdir()):
        if entry.suffix != ".toml" or not entry.is_file():
            errors.append(f"{entry}: expected a <name>.toml object file")
            continue
        if not _STEM_RE.fullmatch(entry.stem):
            errors.append(
                f"{entry}: object name must use letters, digits, '.', '_', '-' "
                "and start with a letter or digit"
            )
            continue
        clash = folded.setdefault(entry.stem.casefold(), entry)
        if clash is not entry:
            errors.append(
                f"{entry}: name differs from {clash.name} only by case "
                "(collides on case-insensitive filesystems)"
            )
            continue
        files.append((f"{table}/{entry.name}", entry))
    return files


def source_files(path: Path | str) -> tuple[tuple[str, Path], ...]:
    """Return ``(relative path, file)`` for every catalog source file.

    For the bundled catalog this includes the user layer's object tables
    (:func:`user_layer`); user names may not reuse bundled names in the same table.
    Raises :class:`CatalogLayoutError` for layout violations.
    """
    path = Path(path)
    if not path.is_dir():
        return ((path.name, path),)
    errors: list[str] = []
    files: list[tuple[str, Path]] = []
    manifest = path / MANIFEST
    if not manifest.is_file():
        errors.append(f"{manifest}: missing catalog manifest")
    for entry in _visible(path.iterdir()):
        if entry.name == MANIFEST:
            continue
        if entry.name in (ARTIFACT_DIR, *ASSET_DIRS) and entry.is_dir():
            continue
        if entry.name not in OBJECT_TABLES or not entry.is_dir():
            errors.append(f"{entry}: unexpected catalog entry; expected {_EXPECTED_ENTRIES}")
    if manifest.is_file():
        files.append((MANIFEST, manifest))
    for table in OBJECT_TABLES:
        table_dir = path / table
        if table_dir.is_dir():
            files.extend(_table_files(table_dir, table, errors))
    if is_layered(path):
        bundled = {relative.casefold(): file for relative, file in files}
        layer = user_layer()
        for table in LAYERED_TABLES:
            user_table = layer / table
            if not user_table.is_dir():
                continue
            if user_table.is_symlink():
                errors.append(f"{user_table}: unsafe symlink in user catalog")
                continue
            for relative, file in _table_files(user_table, table, errors):
                if file.is_symlink():
                    errors.append(f"{file}: unsafe symlink in user catalog")
                    continue
                clash = bundled.get(relative.casefold())
                if clash is not None:
                    kind = "demo profile" if table == "profiles" else table
                    errors.append(
                        f"{file}: name is reserved by bundled {kind} {clash}; rename your object"
                    )
                    continue
                files.append((relative, file))
    if errors:
        raise CatalogLayoutError(tuple(errors))
    return tuple(files)


def object_sources(path: Path | str, table: str) -> dict[str, str]:
    """Map object names to ``bundled``, ``user``, or ``catalog`` origins."""
    path = Path(path)
    if not path.is_dir():
        return dict.fromkeys(object_keys(path, table), "catalog")
    return _directory_object_sources(path, table, source_files(path))


def _directory_object_sources(
    path: Path, table: str, files: tuple[tuple[str, Path], ...]
) -> dict[str, str]:
    bundled = path.resolve() == bundled_catalog().resolve()
    layer = user_layer().resolve() if is_layered(path) else None
    sources: dict[str, str] = {}
    for relative, file in files:
        if not relative.startswith(f"{table}/"):
            continue
        name = relative.removeprefix(f"{table}/").removesuffix(".toml")
        if layer is not None and file.resolve().is_relative_to(layer):
            sources[name] = "user"
        else:
            sources[name] = "bundled" if bundled else "catalog"
    return sources


def profile_sources(path: Path | str) -> dict[str, str]:
    """Map profile names to ``bundled``, ``user``, or ``catalog`` origins."""
    return object_sources(path, "profiles")


def read_sources(path: Path | str) -> Sources:
    """Return ``(relative path, bytes)`` for every catalog source file.

    A single-file catalog yields one entry named after the file; the bundled
    catalog also yields the user layer's objects (see :func:`source_files`).
    Raises :class:`CatalogLayoutError` for layout violations and
    :class:`OSError` when a file cannot be read.
    """
    return tuple((relative, file.read_bytes()) for relative, file in source_files(path))


def _split_name(relative: str) -> tuple[str, str] | None:
    if relative == MANIFEST or "/" not in relative:
        return None
    table, filename = relative.split("/", 1)
    return table, filename.removesuffix(".toml")


def load_raw(sources: Sources, *, origin: Path | str) -> dict[str, Any]:
    """Assemble :func:`read_sources` output into one plain TOML document.

    Raises :class:`CatalogLayoutError` naming each file that fails to parse or
    places content where the layout does not allow it.
    """
    origin = Path(origin)
    directory = origin.is_dir()
    errors: list[str] = []
    parsed: list[tuple[str, dict[str, Any]]] = []
    for relative, content in sources:
        try:
            parsed.append((relative, tomllib.loads(content.decode("utf-8"))))
        except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            # The physical source path is needed only for diagnostics.
            location = origin / relative if directory else origin
            if directory and not location.is_file() and is_layered(origin):
                location = user_layer() / relative
            errors.append(f"{location}: {exc}")
    if errors:
        raise CatalogLayoutError(tuple(errors))
    if not directory:
        return parsed[0][1]
    raw: dict[str, Any] = {}
    for relative, document in parsed:
        name = _split_name(relative)
        if name is None:
            misplaced = sorted(key for key in document if key in OBJECT_TABLES)
            errors.extend(
                f"{origin / relative}: [{key}] belongs in {key}/<name>.toml" for key in misplaced
            )
            raw.update(document)
            continue
        table, stem = name
        raw.setdefault(table, {})[stem] = document
    if errors:
        raise CatalogLayoutError(tuple(errors))
    return raw


def read_raw(path: Path | str) -> dict[str, Any]:
    """Read and assemble the plain TOML document for a file or directory catalog."""
    return load_raw(read_sources(path), origin=path)


def read_raw_with_origins(path: Path | str, table: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Read a plain catalog and one table's origins using one file inventory."""
    path = Path(path)
    files = source_files(path)
    raw = load_raw(tuple((relative, file.read_bytes()) for relative, file in files), origin=path)
    if path.is_dir():
        return raw, _directory_object_sources(path, table, files)
    rows = raw.get(table, {})
    return raw, dict.fromkeys(rows, "catalog") if isinstance(rows, dict) else {}


def read_text(path: Path | str) -> str:
    """Return the catalog as one TOML text, assembling a directory if needed."""
    path = Path(path)
    if not path.is_dir():
        return path.read_text(encoding="utf-8")
    import tomlkit
    from tomlkit.items import Table, Trivia

    sources = read_sources(path)
    document = tomlkit.document()
    tables: dict[str, Any] = {}
    for relative, content in sources:
        text = content.decode("utf-8")
        name = _split_name(relative)
        if name is None:
            document = tomlkit.parse(text)
            continue
        table, stem = name
        if table not in tables:
            tables[table] = tomlkit.table(is_super_table=True)
        body = tomlkit.parse(text.rstrip() + "\n\n")
        tables[table].append(stem, Table(body, Trivia(), False))
    for table in OBJECT_TABLES:
        if table in tables:
            document.append(table, tables[table])
    return tomlkit.dumps(document)


def split_text(text: str) -> dict[str, str]:
    """Split an assembled catalog text into ``{relative path: file text}``."""
    import tomlkit

    document = tomlkit.parse(text)
    files: dict[str, str] = {}
    for table in OBJECT_TABLES:
        rows = document.get(table)
        if rows is None:
            continue
        for stem, row in rows.items():
            if not isinstance(row, dict):
                raise CatalogLayoutError((f"{table}.{stem}: catalog objects must be tables",))
            if not _STEM_RE.fullmatch(stem):
                raise CatalogLayoutError(
                    (f"{table}.{stem}: name cannot be stored as {table}/{stem}.toml",)
                )
            row.invalidate_display_name()
            files[f"{table}/{stem}.toml"] = row.as_string().strip() + "\n"
        del document[table]
    files[MANIFEST] = tomlkit.dumps(document).strip() + "\n"
    return files


class BundledProfileError(CatalogLayoutError):
    """A user edit would change a bundled object (historic profile error name)."""


def _bundled_object_message(table: str, name: str) -> str:
    if table in ("profiles", "beams", "detectors", "targets"):
        kind = table.removesuffix("s")
        description = "a bundled demo" if table == "profiles" else "bundled"
        create = "create clone" if table == "detectors" else "create"
        return (
            f"{kind} {name!r} is {description} and is read-only; copy it with "
            f"'pyrite {kind} {create} NAME --from {name}' (maintainers: 'pyrite-dev {kind}')"
        )
    if table in ("physics", "numerics"):
        return (
            f"{table} preset {name!r} is a bundled reference and is read-only; copy it with "
            f"'pyrite {table} create NAME --from {name}'"
        )
    relative = MANIFEST if table == MANIFEST else f"{table}/{name}.toml"
    return (
        f"{relative} is bundled and read-only; choose a new user object name "
        "or select an independent complete catalog"
    )


def require_writable_object(path: Path | str, table: str, name: str) -> None:
    """Reject bundled object edits before validation, previews, or prompts."""
    if is_layered(path) and (Path(path) / table / f"{name}.toml").is_file():
        raise BundledProfileError((_bundled_object_message(table, name),))


def write_text(path: Path | str, text: str) -> None:
    """Atomically store an assembled catalog text at ``path``.

    A single-file catalog is replaced whole. A directory catalog rewrites only
    object files whose text changed, creates new objects, and deletes objects
    absent from ``text``; each file replacement is atomic. For the bundled
    catalog, new objects go to the user layer and bundled objects are
    read-only (edit them inside :func:`bundled_profile_writes`).
    """
    path = Path(path)
    if not path.is_dir():
        atomic_write_text(path, text)
        return
    wanted = split_text(text)
    files = dict(source_files(path))
    layered = is_layered(path)

    def target(relative: str) -> Path:
        existing = files.get(relative)
        if existing is not None:
            return existing
        if layered and relative.split("/", 1)[0] in LAYERED_TABLES:
            return user_layer() / relative
        return path / relative

    def protected(file: Path, relative: str) -> bool:
        return layered and file.is_relative_to(path.resolve())

    def changed_content(relative: str, content: str) -> bool:
        if relative not in files:
            return True
        # Assembly and splitting discard an object's boundary whitespace. An
        # edit elsewhere must not reformat such a hand-authored file.
        original = files[relative].read_text().strip()
        content = content.strip()
        if original == content:
            return False
        from ._cxr_vocabulary import translate_catalog_text

        # A vocabulary adapter must not rewrite an otherwise untouched object,
        # including read-only bundled profiles or legacy user-layer fragments.
        return translate_catalog_text(original, canonical=True) != translate_catalog_text(
            content, canonical=True
        )

    changed = {
        relative: content
        for relative, content in wanted.items()
        if changed_content(relative, content)
    }
    removed = [relative for relative in files if relative not in wanted]
    blocked = sorted(
        relative
        for relative in (*changed, *removed)
        if relative in files and protected(files[relative].resolve(), relative)
    )
    if blocked:
        raise BundledProfileError(
            tuple(
                _bundled_object_message(relative.split("/", 1)[0], Path(relative).stem)
                for relative in blocked
            )
        )
    for relative, content in changed.items():
        atomic_write_text(target(relative), content)
    for relative in removed:
        files[relative].unlink()


def object_keys(path: Path | str, table: str) -> tuple[str, ...]:
    """Return ``table`` names cheaply: file stems for a directory catalog."""
    path = Path(path)
    if path.is_dir():
        roots = [path]
        if table in LAYERED_TABLES and is_layered(path):
            roots.append(user_layer())
        keys: dict[str, None] = {}
        for root in roots:
            table_dir = root / table
            if table_dir.is_dir():
                keys.update(
                    (entry.stem, None)
                    for entry in _visible(table_dir.iterdir())
                    if entry.suffix == ".toml" and _STEM_RE.fullmatch(entry.stem)
                )
        return tuple(keys)
    with path.open("rb") as source:
        rows = tomllib.load(source).get(table, {})
    return tuple(rows) if isinstance(rows, dict) else ()


__all__ = [
    "ARTIFACT_DIR",
    "ASSET_DIRS",
    "CURVE_DIR",
    "LAYERED_TABLES",
    "object_sources",
    "MANIFEST",
    "OBJECT_TABLES",
    "BundledProfileError",
    "CatalogLayoutError",
    "artifact_root",
    "bundled_catalog",
    "bundled_profile_writes",
    "catalog_root",
    "is_layered",
    "load_raw",
    "object_keys",
    "profile_sources",
    "require_writable_object",
    "read_raw",
    "read_raw_with_origins",
    "read_sources",
    "read_text",
    "source_files",
    "split_text",
    "user_layer",
    "write_text",
]
