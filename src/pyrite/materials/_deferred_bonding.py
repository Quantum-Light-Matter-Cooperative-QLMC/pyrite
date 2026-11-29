"""Lazy, read-only bonding-charge projection for a crystal registry entry."""

from collections.abc import Mapping
from threading import Lock


class _DeferredBondingTable(Mapping[tuple[int, int, int], complex]):
    """Read-only, per-registry-entry table realized at first value access.

    Keep the same source spec and arithmetic as the eager projection. A
    catalog refresh constructs new entries, so derived data cannot survive a
    change in the owning spec. No global or persisted cache is introduced.
    """

    def __init__(self, spec):
        self._spec = spec
        self._table: Mapping[tuple[int, int, int], complex] | None = None
        self._lock = Lock()

    def _values(self) -> Mapping[tuple[int, int, int], complex]:
        if self._table is None:
            with self._lock:
                if self._table is None:
                    # Resolve the owner at first use, preserving its test seam.
                    from .crystal import _bonding_table

                    self._table = _bonding_table(self._spec)
        assert self._table is not None
        return self._table

    def __getitem__(self, key):
        return self._values()[key]

    def __iter__(self):
        return iter(self._values())

    def __len__(self):
        return len(self._values())

    def __reversed__(self):
        return reversed(tuple(self._values()))

    def copy(self):
        return dict(self._values())

    def __or__(self, other):
        return self.copy() | other

    def __ror__(self, other):
        return other | self.copy()

    def __repr__(self):
        return repr(self.copy())
