"""Detector form model for the terminal editor.

Use the same unit converters and detector patches as the batch CLI. Review the
validated catalog draft and equivalent commands before explicitly saving it.
"""

import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import click
from tomlkit.exceptions import ParseError

from pyrite._catalog_layout import catalog_root, is_layered, object_sources, require_writable_object
from pyrite.catalog_edit import CatalogDraft
from pyrite.cli._unit_params import canonical_unit, unit_csv, unit_float, unit_pair
from pyrite.console.output import (
    FINITE_FLOAT,
    MEASURED_EDGES_CSV,
    NONNEGATIVE_FLOAT,
    NONNEGATIVE_INT,
    POSITIVE_FLOAT,
    POSITIVE_INT,
)
from pyrite.detectors.editing import (
    PIXEL_FIELDS,
    POINT_DETECTOR_KIND,
    SCALAR_FIELDS,
    create_detector,
    patch_detector,
    pixel_changes,
)

KINDS = ("scalar", "planar")
_ANGLE = unit_float(click.FloatRange(0.0, 180.0), "deg", "angle", "angle")
_FREE_ANGLE = unit_float(FINITE_FLOAT, "deg", "angle", "angle")
_SPAN = unit_float(click.FloatRange(0.0, 180.0, min_open=True), "deg", "angle", "angle")
_SOLID_ANGLE = unit_float(
    click.FloatRange(0.0, 4.0 * math.pi, min_open=True), "sr", "solid angle", "solid_angle"
)
_SHAPE = click.Tuple((POSITIVE_INT, POSITIVE_INT))
_BIN_WIDTH = unit_float(POSITIVE_FLOAT, "eV", "energy")


@dataclass(frozen=True)
class Field:
    """One editor input; ``key`` is the CLI option's parameter name."""

    key: str
    flag: str
    label: str
    kind: str
    section: str
    type: click.ParamType
    help: str

    @property
    def unit(self):
        item = self.type.types[0] if isinstance(self.type, click.Tuple) else self.type
        return canonical_unit(item) or ""

    @property
    def choices(self):
        return tuple(self.type.choices) if isinstance(self.type, click.Choice) else None

    @property
    def arity(self):
        return len(self.type.types) if isinstance(self.type, click.Tuple) else 1


# fmt: off
FIELDS = (
    Field("observation_angle_deg", "--observation-angle", "Observation angle", "scalar",
          "Acceptance", _ANGLE, "Angle from the beam axis, [0, 180]."),
    Field("polar_acceptance_deg", "--polar-acceptance", "Polar acceptance", "scalar",
          "Acceptance", _SPAN, "Full polar acceptance span, (0, 180]."),
    Field("solid_angle_sr", "--solid-angle", "Solid angle", "scalar", "Acceptance",
          _SOLID_ANGLE, "Solid angle, (0, 4 pi]."),
    Field("distance_mm", "--distance-mm", "Distance", "planar", "Geometry",
          unit_float(POSITIVE_FLOAT, "mm", "length"), "Required source-to-detector distance."),
    Field("polar_deg", "--polar-deg", "Centre polar angle", "planar", "Geometry",
          _ANGLE, "Detector-centre polar angle from the beam axis, [0, 180]."),
    Field("azimuth_deg", "--azimuth-deg", "Centre azimuth", "planar", "Geometry",
          _FREE_ANGLE, "Detector-centre azimuth."),
    Field("roll_deg", "--roll-deg", "Roll", "planar", "Geometry", _FREE_ANGLE,
          "Roll about the detector normal."),
    Field("offset_mm", "--offset-mm", "Offset X Y", "planar", "Geometry",
          unit_pair(FINITE_FLOAT, "mm", "length"), "Detector-local centre offset."),
    Field("shape", "--shape", "Pixels ROWS COLS", "planar", "Geometry",
          _SHAPE, "Pixel counts, default 256 256."),
    Field("pitch_mm", "--pitch-mm", "Pitch Y X", "planar", "Geometry",
          unit_pair(POSITIVE_FLOAT, "mm", "length"), "Pixel pitch, default 0.055 0.055."),
    Field("angular_shape", "--angular-shape", "Angular shape ROWS COLS", "planar", "Scoring",
          _SHAPE, "Directions evaluated per transport, at most the pixel counts."),
    Field("reconstruction", "--reconstruction", "Reconstruction", "planar", "Scoring",
          click.Choice(("nearest_tile", "bilinear_tile")), "Own tile, or blended neighbour tiles."),
    Field("response", "--response", "Response", "planar", "Response",
          click.Choice(("ideal", "timepix3")), "Unit-efficiency ideal, or uncalibrated Timepix3."),
    Field("timepix_thickness_um", "--timepix-thickness-um", "Timepix3 thickness", "planar",
          "Response", unit_float(POSITIVE_FLOAT, "um", "length"), "Timepix3 sensor thickness."),
    Field("timepix_bias_v", "--timepix-bias-v", "Timepix3 bias", "planar", "Response",
          unit_float(POSITIVE_FLOAT, "V", "electric potential"), "Timepix3 sensor bias."),
    Field("timepix_input_bin_ev", "--timepix-input-bin-ev", "Timepix3 input bin", "planar",
          "Response", _BIN_WIDTH, "Response-model incident-energy bin width."),
    Field("timepix_output_bin_ev", "--timepix-output-bin-ev", "Timepix3 output bin", "planar",
          "Response", _BIN_WIDTH, "Native measured-energy bin width."),
    Field("timepix_samples", "--timepix-samples", "Timepix3 samples", "planar", "Response",
          POSITIVE_INT, "Response Monte Carlo photons per input bin."),
    Field("timepix_seed", "--timepix-seed", "Timepix3 seed", "planar", "Response",
          NONNEGATIVE_INT, "Response-matrix seed."),
    Field("exposure_s", "--exposure-s", "Exposure", "planar", "Acquisition",
          unit_float(POSITIVE_FLOAT, "s", "time"), "Integration time."),
    Field("reporting_bins", "--reporting-bins", "Reporting bins", "planar", "Acquisition",
          click.Choice(("native",)), "Union of native response bins. Excludes explicit bins."),
    Field("measured_edges_ev", "--measured-edges-ev", "Measured edges", "planar", "Acquisition",
          unit_csv(MEASURED_EDGES_CSV, "eV", "energy"), "Comma-separated increasing bin edges."),
    Field("measured_range_ev", "--measured-range-ev", "Measured range MIN MAX", "planar",
          "Acquisition", unit_pair(NONNEGATIVE_FLOAT, "eV", "energy"),
          "Uniform range. Set the bin width too."),
    Field("measured_bin_width_ev", "--measured-bin-width-ev", "Measured bin width", "planar",
          "Acquisition", _BIN_WIDTH, "Uniform reporting-bin width."),
    Field("hit_threshold_ev", "--hit-threshold-ev", "Hit threshold", "planar", "Acquisition",
          unit_float(NONNEGATIVE_FLOAT, "eV", "energy"), "Post-response measured-energy cut."),
    Field("realization", "--realization", "Realization", "planar", "Acquisition",
          click.Choice(("expected", "poisson")), "Expected counts or a seeded Poisson draw."),
    Field("realization_seed", "--realization-seed", "Realization seed", "planar", "Acquisition",
          NONNEGATIVE_INT, "Seed for a Poisson realization."),
)
# fmt: on
BY_KEY = {item.key: item for item in FIELDS}
LABEL = "label"
_TOML = {**{key: (None, key) for key in SCALAR_FIELDS}, **PIXEL_FIELDS}
_RESPONSE_KEYS = {name for section, name, *_ in PIXEL_FIELDS.values() if section == "response"}
_UNIFORM = {"measured_range_ev", "measured_bin_width_ev"}


class FormError(ValueError):
    """Invalid editor input; ``fields`` maps field keys to messages."""

    def __init__(self, message, fields=None):
        self.fields = dict(fields or {})
        super().__init__(message)


def fields_for(kind):
    if kind == POINT_DETECTOR_KIND:
        return (BY_KEY["observation_angle_deg"],)
    return tuple(item for item in FIELDS if item.kind == kind)


def detector_kind(row):
    if row.get("kind") == POINT_DETECTOR_KIND:
        return POINT_DETECTOR_KIND
    return "planar" if "distance_mm" in row else "scalar"


def _text(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list | tuple):
        parts = [_text(item) for item in value]
        separator = ", " if any(" " in part for part in parts) else " "
        return separator.join(parts)
    return str(value)


def form_values(row):
    """Stored detector ``row`` as editor text, keyed like :data:`FIELDS`."""
    values = {LABEL: str(row.get("label", ""))}
    for key, (section, *names) in _TOML.items():
        table = row if section is None else row.get(section, {})
        if not isinstance(table, dict) or not all(name in table for name in names):
            continue
        items = [table[name] for name in names]
        if key == "measured_edges_ev" and isinstance(items[0], list | tuple):
            # TOML allows mixed numbers and quantities. The CLI's CSV syntax
            # requires units on every nonzero number if any item has one.
            edges = items[0]
            unit = " eV" if any(isinstance(item, str) for item in edges) else ""
            values[key] = ",".join(
                _text(item) if isinstance(item, str) else _text(item) + unit for item in edges
            )
        else:
            values[key] = _text(items[0] if len(items) == 1 else items)
    return values


def parse_field(key, text):
    """Typed value of one field's ``text``; ``None`` when blank."""
    text = text.strip()
    if not text:
        return None
    spec = BY_KEY[key]
    raw = text
    if spec.arity > 1:
        # A comma preserves the spaces inside each quantity ("50 um, 0.1 mm").
        # A lone "50 um" must not be interpreted as a pair of 50 mm and 1 um.
        raw = (
            [part.strip() for part in text.split(",")]
            if "," in text
            else re.split(r"\s+(?=[+-]?(?:[.\d]|nan|inf))", text, flags=re.IGNORECASE)
        )
        if len(raw) != spec.arity or not all(raw):
            message = f"enter {spec.arity} numbers (use commas between quantities)"
            raise FormError(f"{spec.label}: {message}", {key: message})
    try:
        value = spec.type.convert(raw, None, None)
        if isinstance(value, float) and not math.isfinite(value):
            raise click.BadParameter("must be finite")
    except click.BadParameter as exc:
        raise FormError(f"{spec.label}: {exc.message}", {key: exc.message}) from None
    except (ImportError, OverflowError) as exc:
        raise FormError(f"{spec.label}: {exc}", {key: str(exc)}) from None
    return tuple(value) if spec.arity > 1 else value


def parse_fields(values, keys):
    """Parse every ``keys`` entry of ``values``, collecting all field errors."""
    typed, errors = {}, {}
    for key in keys:
        try:
            typed[key] = parse_field(key, values.get(key, ""))
        except FormError as exc:
            errors[key] = str(exc)
    if errors:
        raise FormError("\n".join(errors.values()), errors)
    return typed


def _cli_value(spec, value):
    if spec.key == "measured_edges_ev":
        return [",".join(_text(item) for item in value)]
    if spec.arity > 1:
        return [_text(item) for item in value]
    return [_text(value)]


@dataclass(frozen=True)
class DetectorEntry:
    name: str
    kind: str
    source: str
    label: str
    writable: bool


@dataclass
class StagedEdit:
    """A validated, unsaved draft plus the equivalent ``pyrite detector`` call."""

    draft: CatalogDraft
    mode: str
    name: str
    kind: str
    source: str | None = None
    label: str | None = None
    options: dict = field(default_factory=dict)

    def diff(self):
        return self.draft.diff()

    def cli_commands(self):
        """``pyrite`` argument lists that stage the same catalog change, in order.

        ``detector create clone`` takes no field options, so a modified clone is
        a clone followed by ``detector set``.
        """
        fields = [
            item
            for key, value in self.options.items()
            for item in (BY_KEY[key].flag, *_cli_value(BY_KEY[key], value))
        ]
        label = ["--label", self.label] if self.label is not None else []
        prefix = [] if is_layered(self.draft.path) else ["--catalog", str(self.draft.path)]
        if self.mode == "create":
            return [[*prefix, "detector", "create", self.kind, self.name, *label, *fields]]
        commands = []
        if self.mode == "clone":
            commands.append(
                [*prefix, "detector", "create", "clone", self.name, "--from", self.source, *label]
            )
            label = []
        if label or fields:
            commands.append([*prefix, "detector", "set", self.name, "--yes", *label, *fields])
        return commands


class DetectorSession:
    """Detector browser/editor state over one explicitly selected catalog path.

    The caller resolves catalog precedence once (``--catalog`` >
    ``PYRITE_CATALOG`` > ``catalog.path`` > bundled with the user layer).
    """

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.reload()

    def reload(self):
        """Refresh the editable snapshot only after a successful read."""
        try:
            draft = CatalogDraft.open(self.path)
            sources = object_sources(self.path, "detectors")
            destination = catalog_root(self.path).resolve()
        except (OSError, ValueError, ParseError) as exc:
            raise FormError(str(exc)) from None
        rows = draft.document.get("detectors", {})
        if not isinstance(rows, dict) or any(not isinstance(row, dict) for row in rows.values()):
            raise FormError("Each named detector must be a TOML table.")
        self._base = draft
        self.sources = sources
        self.destination = destination

    def rows(self):
        return self._base.document.get("detectors", {})

    def entries(self):
        return [
            DetectorEntry(
                name,
                detector_kind(row),
                self.sources.get(name, "catalog"),
                str(row.get("label", "")),
                self.sources.get(name) != "bundled",
            )
            for name, row in self.rows().items()
        ]

    def _row(self, name):
        if name not in self.rows():
            raise FormError(f"unknown detector {name!r}. Choose a saved detector.")
        return self.rows()[name]

    def form(self, name):
        return form_values(self._row(name))

    def _check_layer(self):
        if catalog_root(self.path).resolve() != self.destination:
            raise FormError(
                "The writable catalog layer changed while editing. Reopen the detector."
            )

    def stage(self, mode, name, values, *, kind="scalar", source=None, initial=None):
        """Create, clone or edit a detector on an isolated copy of the opened catalog."""
        self._check_layer()
        name = name.strip()
        if mode == "create":
            if kind not in KINDS:
                raise FormError("Choose a scalar or planar detector.")
            keys = [item.key for item in fields_for(kind)]
            initial = {}
        elif mode in ("edit", "clone"):
            row = self._row(source if mode == "clone" else name)
            kind = detector_kind(row)
            stored = form_values(row)
            if initial is not None and initial != stored:
                raise FormError("catalog changed while editing. Reopen the detector.")
            initial = stored
            values = {**initial, **values}
            keys = _changed(kind, row, values, initial)
        else:
            raise FormError(f"unknown detector operation {mode!r}")

        label = values.get(LABEL, "").strip()
        if label == initial.get(LABEL, "").strip():
            label = None
        if mode == "edit" and not keys and label is None:
            raise FormError("no changes to save")
        typed = parse_fields(values, keys)
        options = {key: value for key, value in typed.items() if value is not None}
        staged = StagedEdit(
            deepcopy(self._base),
            mode,
            name,
            kind,
            source if mode == "clone" else None,
            label,
            options,
        )
        try:
            _apply(staged)
            staged.draft.validate()
        except (OSError, ValueError, ParseError, OverflowError, TypeError) as exc:
            raise FormError(str(exc)) from None
        return staged

    def save(self, staged):
        """Revalidate and save only the reviewed catalog draft."""
        if staged.draft.path != self.path:
            raise FormError("The draft belongs to a different catalog.")
        self._check_layer()
        try:
            staged.draft.save()
        except (OSError, ValueError, ParseError, OverflowError, TypeError) as exc:
            raise FormError(str(exc)) from None
        self.reload()


def _apply(staged):
    """Use the same domain patches as the equivalent typed CLI invocation."""
    draft = staged.draft
    scalar = {key: value for key, value in staged.options.items() if key in SCALAR_FIELDS}
    pixel = pixel_changes(staged.options)
    if staged.mode == "create":
        create_detector(
            draft.document,
            staged.name,
            label=staged.label,
            scalar=scalar,
            pixel=pixel,
            kind=staged.kind,
        )
        return
    if staged.mode == "clone":
        target = create_detector(
            draft.document, staged.name, source=staged.source, label=staged.label
        )
    else:
        require_writable_object(draft.path, "detectors", staged.name)
        target = draft.document["detectors"][staged.name]
        if staged.label is not None:
            target["label"] = staged.label
    patch_detector(target, scalar, pixel)


def _changed(kind, row, values, initial):
    """Patch only changed fields. A uniform range and width must travel together."""
    for section in ("scorer", "response", "acquisition"):
        if not isinstance(row.get(section, {}), dict):
            raise FormError(f"Detector {section} must be a TOML table.")
    if kind == POINT_DETECTOR_KIND and any(
        values.get(key, "").strip() for key in ("polar_acceptance_deg", "solid_angle_sr")
    ):
        raise FormError("A point detector has no angular acceptance.")
    keys = {
        item.key
        for item in fields_for(kind)
        if values.get(item.key, "").strip() != initial.get(item.key, "").strip()
    }
    if "response" in keys and set(row.get("response", {})) - _RESPONSE_KEYS:
        raise FormError("Changing the response would remove settings outside this editor.")
    cleared = sorted(key for key in keys if not values[key].strip())
    if cleared:
        labels = ", ".join(BY_KEY[key].label for key in cleared)
        raise FormError(
            f"Cannot clear {labels} here. Use pyrite detector reset NAME SECTION for "
            "scorer, response or acquisition. Replace geometry values directly.",
            dict.fromkeys(cleared, "clearing is not supported"),
        )
    if keys & _UNIFORM:
        keys |= _UNIFORM
    return [item.key for item in fields_for(kind) if item.key in keys]
