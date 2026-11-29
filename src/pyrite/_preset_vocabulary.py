"""Named preset schema metadata without importing typed calculation models."""

from dataclasses import dataclass

from ._numerics_vocabulary import (
    CHANNELING_KEYS,
    PHYSICS_FIELDS,
    PROFILE_NUMERICS_KEYS,
    SAMPLING_KEYS,
)

EMISSION_VALUES = ("incoherent", "coherent", "both")
METADATA_KEYS = ("description",)
#: Keys of one sampling policy: a profile setting any of them takes none of
#: them from its numerics preset, so fixed counts and adaptive sampling never mix.
SAMPLING_POLICY_KEYS = (*SAMPLING_KEYS, "precision")


@dataclass(frozen=True)
class PresetKind:
    """One named-preset table and the profile keys it owns."""

    table: str
    #: Owned profile keys with scalar values, in profile-schema order.
    scalar_keys: tuple[str, ...]
    #: Owned profile keys holding nested tables.
    table_keys: tuple[str, ...] = ()

    @property
    def keys(self) -> tuple[str, ...]:
        return (*self.scalar_keys, *self.table_keys)

    @property
    def reference_key(self) -> str:
        return self.table


# Channeling is a profile-only [channeling] table (#1017), not a preset field.
_PRESET_KEYS = tuple(key for key in PROFILE_NUMERICS_KEYS if key not in CHANNELING_KEYS)
PHYSICS = PresetKind(
    "physics", ("emission", *(key for key in _PRESET_KEYS if key in PHYSICS_FIELDS))
)
NUMERICS = PresetKind(
    "numerics",
    tuple(key for key in _PRESET_KEYS if key not in PHYSICS_FIELDS),
    ("precision", "line_grid_policy"),
)
KINDS = (PHYSICS, NUMERICS)
TABLES = tuple(kind.table for kind in KINDS)
