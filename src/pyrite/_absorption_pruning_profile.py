"""The catalog profile ``absorption_pruning`` key (#1568).

``absorption_pruning = true`` opts a profile into
:class:`~pyrite._absorption_pruning.AbsorptionPruning` at the qualified
threshold; ``absorption_pruning = { threshold = ... }`` sets the threshold.
The route ``model`` is versioned by PyRITE and is not a profile field. Absent,
the final continuum is analog and nothing joins case or dataset identity.
Import-light: the material catalog parser uses it.
"""

from collections.abc import Callable, Mapping

from ._absorption_pruning import _REFUSED_KEYS, AbsorptionPruning

#: Profile fields, in display order, with their CLI spellings.
FIELDS = {"threshold": "threshold"}


def absorption_pruning_from_profile(value: object) -> AbsorptionPruning:
    """Return the policy a profile ``absorption_pruning`` value describes.

    Raises ``ValueError`` naming the bad field or the accepted forms.
    """
    if value is True:
        return AbsorptionPruning()
    if not isinstance(value, Mapping):
        raise ValueError(
            "must be true (the qualified threshold) or a table of absorption pruning "
            "fields; remove the key to turn pruning off"
        )
    unknown = sorted(set(value) - set(FIELDS))
    if unknown:
        raise ValueError(f"unknown field(s) {unknown}; allowed: {sorted(FIELDS)}")
    return AbsorptionPruning.from_dict(dict(value))


def profile_refusals(row: Mapping[str, object]) -> list[str]:
    """Reasons ``row`` (a preset-folded profile) cannot prune.

    Mirrors :meth:`AbsorptionPruning.validate_case` on the profile keys that
    decide it, so a refused combination fails at catalog load, not mid-run.
    """
    if row.get("channeling_model") not in (None, False, "off", "none"):
        return [f"channeling: {_REFUSED_KEYS['channeling']}"]
    return []


def check_profile(
    row: Mapping[str, object], path: str, add: Callable[[str, str], None]
) -> AbsorptionPruning | None:
    """Validate ``row["absorption_pruning"]``, if any; report problems with ``add``."""
    if "absorption_pruning" not in row:
        return None
    key_path = f"{path}.absorption_pruning"
    try:
        policy = absorption_pruning_from_profile(row["absorption_pruning"])
    except ValueError as exc:
        add(key_path, str(exc))
        return None
    for reason in profile_refusals(row):
        add(key_path, f"absorption pruning does not support {reason}")
    return policy


def profile_absorption_prunings(
    profiles: Mapping[str, Mapping[str, object]],
) -> dict[str, AbsorptionPruning]:
    """Policies of the validated profile rows that opt in, keyed by profile."""
    return {
        name: absorption_pruning_from_profile(row["absorption_pruning"])
        for name, row in profiles.items()
        if "absorption_pruning" in row
    }


__all__ = [
    "FIELDS",
    "absorption_pruning_from_profile",
    "check_profile",
    "profile_absorption_prunings",
    "profile_refusals",
]
