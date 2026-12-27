"""Interface-independent catalog drafts, validation, diffs and atomic saving."""

import difflib
from dataclasses import dataclass, field
from pathlib import Path

import tomlkit
from tomlkit.toml_document import TOMLDocument

from ._catalog_layout import catalog_root, read_text, write_text
from ._cxr_vocabulary import translate_catalog_text


def validate(path, text, *, profile="standard"):
    """Validate draft bytes with the selected catalog's relative asset paths.

    No validation file is written and no missing catalog directory is created.
    ``text`` may be the canonical or the editable view of a parsed document.
    """
    from .materials.catalog import _catalog_from_text

    canonical = translate_catalog_text(text, canonical=True)
    return _catalog_from_text(canonical, path=Path(path), profile=profile)


def catalog_diff(original: str, proposed: str) -> str:
    """Compare canonical TOML without reporting vocabulary aliases as edits."""
    return "".join(
        difflib.unified_diff(
            translate_catalog_text(original, canonical=True).splitlines(True),
            proposed.splitlines(True),
            "catalog (current)",
            "catalog (proposed)",
        )
    )


def _destination(path: Path) -> Path:
    return (catalog_root(path) if path.is_dir() else path).resolve()


@dataclass(frozen=True)
class CatalogRevision:
    """The exact on-disk selection reviewed for an edit or foreground run."""

    path: Path
    destination: Path
    original: str = field(repr=False)

    def require_current(self):
        if _destination(self.path) != self.destination or read_text(self.path) != self.original:
            raise ValueError("catalog changed while editing; reopen and reapply the draft")


@dataclass
class CatalogDraft:
    """In-memory transaction; constructing/editing/cancelling never saves.

    ``path`` is explicit: callers resolve catalog precedence once at entry.
    Domain validation and bundled/user-layer permissions remain authoritative.
    """

    path: Path
    original: str
    document: TOMLDocument
    destination: Path = field(init=False)

    def __post_init__(self):
        self.destination = _destination(self.path)

    def revision(self):
        return CatalogRevision(self.path, self.destination, self.original)

    @classmethod
    def open(cls, path):
        path = Path(path)
        original = read_text(path)
        return cls(path, original, tomlkit.parse(translate_catalog_text(original)))

    def serialize(self):
        return translate_catalog_text(tomlkit.dumps(self.document), canonical=True)

    def diff(self):
        return catalog_diff(self.original, self.serialize())

    def validate(self, *, profile="standard"):
        return validate(self.path, self.serialize(), profile=profile)

    def require_current(self):
        """Reject changes to either the writable layer or the assembled input."""
        self.revision().require_current()

    def save(self):
        """Validate, reject concurrent changes, then atomically save selected objects."""
        proposed = self.serialize()
        validate(self.path, proposed)
        self.require_current()
        write_text(self.path, proposed)
        self.original = read_text(self.path)
