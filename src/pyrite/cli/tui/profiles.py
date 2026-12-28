"""Stage profile edits through the catalog editor and the CLI range converters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from pyrite.campaign._profile_document import (
    EXTRA_RANGES,
    RANGES,
    resolved_range_values,
    values_item,
)
from pyrite.campaign.configuration_editor import ConfigurationEditor
from pyrite.campaign.profile_detectors import profile_detector_entries
from pyrite.campaign.profile_lifecycle import creation_template
from pyrite.campaign.profile_membership import group_materials
from pyrite.campaign.profile_precision import enable_precision
from pyrite.campaign.profile_summary import profile_payload
from pyrite.cli._profile_ranges import RANGE_OPTIONS
from pyrite.console.output import COUNT_CSV, POSITIVE_FLOAT, POSITIVE_INT

from ._validation import FormError, convert_field

AXES = {
    "energy": "Beam energy [keV]",
    "thickness": "Crystal thickness [Å]",
    "polar": "Polar tilt [deg, 0 ≤ angle < 90]",
    "azimuth": "Azimuth [deg, 0–360]",
}
COUNTS = {"ne_line": "CXR histories", "ne_brem": "Bremsstrahlung histories"}
ADAPTIVE = {
    "target_rse": ("CXR target relative standard error", POSITIVE_FLOAT),
    "min_electrons": ("Minimum histories", POSITIVE_INT),
    "max_electrons": ("Maximum histories", POSITIVE_INT),
    "brem_target_rse": ("Brem target relative standard error", POSITIVE_FLOAT),
    "brem_min_electrons": ("Brem minimum histories", POSITIVE_INT),
    "brem_max_electrons": ("Brem maximum histories", POSITIVE_INT),
}
_AXES = {key: parser for key, _, parser, _ in RANGE_OPTIONS}
_OVERRIDES = ("physics", "numerics", "emission", "energy_model", "straggling")


def _short(items, limit=6, *, numeric=False):
    parts = [f"{item:g}" if numeric else str(item) for item in items[:limit]]
    if len(items) > limit:
        parts.append(f"… +{len(items) - limit}")
    return ", ".join(parts)


def target_notice(row) -> str:
    """Named targets replace the profile's geometry for the mapped materials."""
    if not (targets := row.get("targets")):
        return ""
    names = _short([f"{key} → {name}" for key, name in targets.items()])
    return f"Named targets override thickness and both tilts for {names}."


def _sampling_label(info):
    sampling = info["adaptive_sampling"]
    if policy := sampling["effective"]:
        return f"Adaptive ({sampling['source']}), target RSE {policy['target_rse']:g}"
    if info["effective_emission"] == "incoherent":
        return "Fixed counts"
    return f"Fixed · {sampling['fixed_reason']}"


def profile_summary(editor: ConfigurationEditor, *, run=False) -> str:
    """Quick human summary, including the origin of the sampling policy."""
    info = profile_payload(editor.draft.document, editor.profile)
    members = info["materials"]
    scope = "All catalog materials" if members is None else _short(members) or "None selected"
    beam = info["beam_ref"] or ("inline" if info["beam"] is not None else "not set")
    lines = [] if run else [f"Materials    {scope}"]
    lines.append(f"Beam         {beam}")
    for key, detector in info["detectors"].items():
        value = detector["reference"] or "inline"
        if not any(k in editor.row for k in ("detectors", "detector", "physical_detector")):
            value = "not set"
        lines.append(f"Detector     {key} → {value} ({detector['kind']})")
    lines.append(f"Emission     {info['effective_emission']}")
    for kind, name in info["presets"].items():
        if name:
            lines.append(f"{kind.title():<13}{name}")
    if not run:
        lines.extend(_profile_defaults(editor.row, info))
    if info["filters"]:
        lines.append(f"Filters      {len(info['filters'])} plates")
    return "\n".join(lines)


def _profile_defaults(row, info):
    """Show stored profile defaults only until per-material run resolution."""
    labels = {
        "energy": ("Energy", "keV"),
        "thickness": ("Thickness", "Å"),
        "polar": ("Polar", "deg"),
        "azimuth": ("Azimuth", "deg"),
        "ne_line": ("CXR", "histories"),
        "ne_brem": ("Brem", "histories"),
    }
    yield ""
    for axis in info["ranges"]:
        name, unit = labels[axis["name"]]
        values = _short(axis["values"], numeric=True)
        yield f"{name:<13}{values} {unit}"
    if "thickness_layers" in row:
        layers = resolved_range_values(row, "thickness_layers")
        yield f"Thickness    {_short(layers, numeric=True)} layers"
    if notice := target_notice(info):
        yield notice
    yield f"Profile sampling    {_sampling_label(info)}"
    if info["overrides"]:
        yield "Material overrides    " + _short(list(info["overrides"]))
    if info["adaptive_sampling"]["source"] == "default":
        yield "Run review resolves sampling for each material."
    if any("acquisition" in d["settings"] for d in info["detectors"].values()):
        yield "Counting detectors require fixed history counts."


def _reference(value):
    return str(value) if isinstance(value, str) else ""


def _grid_input(grid):
    """Keep generated descriptors untouched unless explicitly replaced."""
    if isinstance(grid, Mapping):
        return ", ".join(str(v) for v in grid.get("values", ()))
    return str(grid)


def _mode(row):
    if "precision" in row:
        return "adaptive"
    if any(key in row for key in EXTRA_RANGES.values()):
        return "fixed"
    return "inherit"


class ProfileEdit:
    """An edit starts from one snapshot. Only explicitly changed controls are patched."""

    def __init__(self, editor: ConfigurationEditor, action: str):
        self.editor = editor
        self.action = action
        self.document = editor.draft.document
        self.row = creation_template(self.document) if action == "new" else editor.row
        self.detectors = profile_detector_entries(self.row)
        self.members = self.row.get("materials")
        self.values = self._initial_values()

    def _initial_values(self) -> dict[str, str]:
        row = self.row
        values = {key: str(row.get(key, "")) for key in _OVERRIDES}
        values["beam"] = _reference(row.get("beam"))
        for index, entry in enumerate(self.detectors.values()):
            values[f"detector-{index}"] = _reference(entry)
        for label, key in {**RANGES, **EXTRA_RANGES}.items():
            values[label] = _grid_input(row.get(key, ""))
        values["sampling"] = _mode(row)
        for key in ADAPTIVE:
            values[key] = str(row.get("precision", {}).get(key, ""))
        return values

    def _sampling(self, data, patch):
        mode = data["sampling"]
        if mode != self.values["sampling"]:
            patch.update(dict.fromkeys((*EXTRA_RANGES.values(), "precision")))
        if mode == "fixed":
            for field, key in EXTRA_RANGES.items():
                raw = data[field]
                if not raw and self.values["sampling"] != "fixed":
                    raise FormError(
                        f"{COUNTS[field]}: supply a positive count for fixed sampling.",
                        {field: "required"},
                    )
                if raw != self.values[field]:
                    patch[key] = (
                        values_item(convert_field(field, COUNTS[field], COUNT_CSV, raw))
                        if raw
                        else None
                    )
            if not any(
                data[field] or (not self.values[field] and key in self.row)
                for field, key in EXTRA_RANGES.items()
            ):
                raise ValueError("Enter fixed history counts or select Inherit.")
        if mode == "adaptive":
            updates = {}
            for key, (label, parser) in ADAPTIVE.items():
                if data[key] != self.values[key]:
                    updates[key] = convert_field(key, label, parser, data[key])
            if not updates and self.values["sampling"] != mode:
                raise ValueError("Set a target RSE or history limit, or use Inherit for defaults.")
            return updates
        return {}

    def stage(
        self, name: str, values: Mapping[str, str], members: Iterable[str] | None
    ) -> ConfigurationEditor:
        self.editor.draft.require_current()
        data = {**self.values, **{k: v.strip() for k, v in values.items()}}
        patch: dict[str, Any] = {}
        selected = list(members) if members is not None else None
        if selected != self.members:
            patch["materials"] = (
                group_materials(self.document, selected) if selected is not None else None
            )
        staged = self.editor
        if self.action == "new":
            # Compute template overrides for exactly the selected members, even
            # when the final profile will leave membership open to future additions.
            initial = selected if selected is not None else self.document["materials"]
            staged = staged.create(name.strip(), materials=",".join(initial))
            if selected is None:
                patch["materials"] = None
        elif self.action == "clone":
            staged = staged.create(name.strip(), staged.profile)
        for field, key in RANGES.items():
            if data[field] != self.values[field]:
                patch[key] = values_item(
                    convert_field(field, AXES[field], _AXES[field], data[field])
                )
        for key in (*_OVERRIDES, "beam"):
            if data[key] != self.values[key]:
                patch[key] = data[key] or None
        if patch.get("straggling") is not None:
            patch["straggling"] = patch["straggling"] == "True"
        policy = self._sampling(data, patch)
        staged = staged.patch(patch)
        for index, identifier in enumerate(self.detectors):
            field = f"detector-{index}"
            if data[field] != self.values[field]:
                staged = staged.detector(identifier, values=data[field])
        if policy:
            enable_precision(staged.draft.document, staged.profile, policy)
        staged.validate()
        if not staged.draft.diff():
            raise ValueError("No profile settings changed.")
        return staged
