"""Manage named catalog detector-geometry objects."""

import difflib
import re
from copy import copy

import click
from tomlkit.exceptions import ParseError

from pyrite._catalog_layout import object_sources
from pyrite.campaign.profile_detectors import PHYSICAL_SECTIONS
from pyrite.cli import _catalog_io
from pyrite.cli import _completion as _cli_completion
from pyrite.cli._deprecations import DeprecatingGroup
from pyrite.cli.commands._detector_shared import (
    apply_detector_fields,
    collect_detector_updates,
    detector_cli_options,
    point_option,
)
from pyrite.cli.commands._pixel_detector_shared import pixel_changes, pixel_cli_options
from pyrite.console import json as cli_json
from pyrite.console.output import (
    CLIError,
    confirm_destructive,
    emit_json_result,
    emit_result,
    output_option,
)
from pyrite.console.tables import emit_named_list, emit_object, flatten

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_DISPLAY_FIELDS = (
    ("observation_angle_deg", "observation angle", "deg"),
    ("polar_acceptance_deg", "polar acceptance (full span)", "deg"),
    ("solid_angle_sr", "solid angle", "sr"),
)


def _unknown_detector(document, name):
    known = _catalog_io.detector_rows(document)
    suggestions = difflib.get_close_matches(name, known, n=3, cutoff=0.5)
    message = f"unknown detector: {name}"
    if suggestions:
        message += f". Did you mean: {', '.join(suggestions)}?"
    message += f". Create it first with: pyrite detector create scalar {name}"
    raise ValueError(message)


def _existing_detector(document, name):
    detectors = _catalog_io.detector_rows(document)
    if name not in detectors:
        _unknown_detector(document, name)
    return detectors[name]


def _check_name(name):
    if not _NAME_RE.fullmatch(name):
        raise click.UsageError(
            f"invalid detector name {name!r}: use letters, digits, '.', '_', '-' "
            "(start with a letter or digit)"
        )


def _referencing_profiles(document, name):
    return sorted(
        profile_name
        for profile_name, row in _catalog_io.profile_rows(document).items()
        if isinstance(row, dict)
        and (
            row.get("detector") == name
            or (isinstance(row.get("detectors"), dict) and name in row["detectors"].values())
        )
    )


def _write(document, original, dry_run, done_message):
    try:
        proposed = _catalog_io.render_catalog(document)
        _catalog_io.validate(_catalog_io.active_catalog_path(), proposed)
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    if dry_run:
        from pyrite.catalog_edit import catalog_diff

        emit_result(catalog_diff(original, proposed))
        return 0
    _catalog_io.atomic_write(_catalog_io.active_catalog_path(), proposed)
    emit_result(done_message)
    return 0


def _detector_payload(document, name):
    row = _existing_detector(document, name)
    payload = row.unwrap() if hasattr(row, "unwrap") else dict(row)
    return {"name": name, **payload}


def _emit_show(payload, origin=None):
    rows: list[tuple[str, object]] = [("label", payload["label"])] if payload.get("label") else []
    if payload.get("kind") == "point":
        rows.append(("kind", "point (zero angular acceptance)"))
    for key, label, unit in _DISPLAY_FIELDS:
        if key in payload:
            rows.append((label, f"{payload[key]:g} {unit}"))
    if "distance_mm" in payload:
        for key in (
            "distance_mm",
            "polar_deg",
            "azimuth_deg",
            "roll_deg",
            "offset_mm",
            "size_mm",
            "shape",
            "pitch_mm",
            "scorer",
            "response",
            "acquisition",
        ):
            if key in payload:
                value = payload[key]
                rows += flatten(value, f"{key}.") if isinstance(value, dict) else [(key, value)]
    emit_object(payload["name"], rows, origin=origin)


@click.group(
    name="detector", cls=DeprecatingGroup, deprecation_prefix="detector", no_args_is_help=True
)
def command():
    """Manage named detector geometries, attachable to profiles by name.

    Scalar detectors carry observation angle, full polar acceptance, and solid
    angle. Pixel detectors use --distance-mm and optional pixel geometry, scorer,
    response and acquisition fields. Use reset NAME SECTION to clear optional
    sections. Scalar acceptance and pixel geometry cannot be combined.
    The bundled reference detector integrates
    the Timepix3 chip aperture at 400 mm as one scalar detector with ideal
    response: raw spectra, without pixel binning or count acquisition.

    With the bundled catalog selected, new detectors go to the user catalog
    layer (catalog.user / PYRITE_USER_CATALOG). Bundled names are read-only;
    copy one with create clone NAME --from SOURCE. A complete external catalog is
    edited in place. list reports bundled, user or catalog sources.

    \b
    Examples:
      pyrite detector list
      pyrite detector create clone mine --from reference
      pyrite detector show reference
      pyrite detector create scalar standard-90 --observation-angle 90
      pyrite detector set standard-90 --solid-angle 0.066
      pyrite detector rename standard-90 eds
      pyrite detector delete eds -y
    """


@command.command("list")
@output_option
def list_command(json_output):
    """List named detectors with source, labels and profile-reference counts."""
    try:
        document, sources = _catalog_io.catalog_listing("detectors")
        rows = [
            {
                "name": name,
                "source": sources[name],
                "label": row.get("label") if isinstance(row, dict) else None,
                "referenced_by": _referencing_profiles(document, name),
            }
            for name, row in _catalog_io.detector_rows(document).items()
        ]
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure("cxr.detector.list", {"detectors": []}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    if json_output:
        emit_json_result(cli_json.JsonResult("cxr.detector.list", {"detectors": rows}))
        return 0
    emit_named_list(
        (
            (row["name"], row["source"], len(row["referenced_by"] or []), row["label"])
            for row in rows
        ),
        noun="detector",
        create_hint="pyrite detector create scalar NAME --observation-angle 90",
    )
    return 0


@command.command("show")
@click.argument("name", shell_complete=_cli_completion.complete_detector)
@output_option
def show_command(name, json_output):
    """Show one named detector's geometry."""
    try:
        _text, document = _catalog_io.catalog_text()
        payload = _detector_payload(document, name)
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure("cxr.detector.show", {}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    if json_output:
        emit_json_result(cli_json.JsonResult("cxr.detector.show", payload))
        return 0
    origin = object_sources(_catalog_io.active_catalog_path(), "detectors").get(name, "catalog")
    _emit_show(payload, origin)
    return 0


@click.command("create")
@click.argument("name")
@click.option(
    "--from",
    "source",
    shell_complete=_cli_completion.complete_detector,
    help="Copy an existing detector; field options override the copy.",
)
@click.option("--label", help="Display-only description; never affects parameter_sha256.")
@detector_cli_options
@pixel_cli_options
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def create_command(
    name,
    source,
    label,
    observation_angle_deg,
    polar_acceptance_deg,
    solid_angle_sr,
    dry_run,
    **values,
):
    """Create a reusable named detector geometry NAME.

    Use --from DETECTOR to copy an existing geometry, scorer, response and
    acquisition. Otherwise requires at least one detector-geometry option.
    """
    _check_name(name)
    updates = collect_detector_updates(observation_angle_deg, polar_acceptance_deg, solid_angle_sr)
    pixel = pixel_changes(values)
    if not updates and not any(pixel) and source is None:
        raise click.UsageError("provide at least one detector-geometry option")
    try:
        original, document = _catalog_io.catalog_text()
        detectors = _catalog_io.detector_rows(document)
        _catalog_io.require_new_object(detectors, "detector", name)
        from pyrite.detectors.editing import create_detector

        create_detector(
            document,
            name,
            source=source,
            label=label,
            scalar=updates,
            pixel=pixel,
            kind=values.pop("_kind", None),
        )
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    return _write(document, original, dry_run, f"created detector {name}")


def _stage_fields(target, updates, pixel):
    """Report edits to stored pixel settings, including removed response or bin keys."""
    existing = {
        section: dict(target[section]) for section in PHYSICAL_SECTIONS if section in target
    }
    apply_detector_fields(target, updates, pixel)
    return [
        section
        for section, fields in existing.items()
        if any(target[section].get(key) != value for key, value in fields.items())
    ]


@command.command("set")
@click.argument("name", shell_complete=_cli_completion.complete_detector)
@click.option("--label", help="Display-only description; never affects parameter_sha256.")
@detector_cli_options
@point_option
@pixel_cli_options
@click.option("-y", "--yes", "yes", is_flag=True, help="Skip overwrite confirmation.")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def set_command(
    name,
    label,
    observation_angle_deg,
    polar_acceptance_deg,
    solid_angle_sr,
    point,
    yes,
    dry_run,
    **values,
):
    """Update fields on an existing named detector NAME."""
    updates = collect_detector_updates(
        observation_angle_deg, polar_acceptance_deg, solid_angle_sr, point=point
    )
    pixel = pixel_changes(values)
    if not updates and not any(pixel) and label is None:
        raise click.UsageError("provide --label or a detector-geometry option")
    try:
        original, document = _catalog_io.catalog_text()
        target = _existing_detector(document, name)
        _catalog_io.require_writable_object("detectors", name)
        overwriting = [key for key in (*updates, *pixel[0]) if key in target]
        if point:  # --point removes any stored acceptance
            overwriting += [
                key for key in ("polar_acceptance_deg", "solid_angle_sr") if key in target
            ]
        if label is not None and "label" in target:
            overwriting.append("label")
        overwriting.extend(_stage_fields(target, updates, pixel))
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    if overwriting and not yes and not dry_run:
        click.confirm(
            f"overwrite {', '.join(overwriting)} on detector {name}?",
            err=True,
            abort=True,
        )
    if label is not None:
        target["label"] = label
    return _write(document, original, dry_run, f"updated detector {name}")


@command.command("rename")
@click.argument("name", shell_complete=_cli_completion.complete_detector)
@click.argument("new_name")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def rename_command(name, new_name, dry_run):
    """Rename NAME and update every referencing profile atomically."""
    _check_name(new_name)
    if new_name == name:
        raise CLIError(f"detector {name!r} already named {new_name!r}")
    try:
        original, document = _catalog_io.catalog_text()
        detectors = _catalog_io.detector_rows(document)
        _catalog_io.require_new_object(detectors, "detector", new_name)
        target = _existing_detector(document, name)
        _catalog_io.require_writable_object("detectors", name)
        del detectors[name]
        detectors[new_name] = target
        for profile_name in _referencing_profiles(document, name):
            profile = _catalog_io.profile_rows(document)[profile_name]
            if profile.get("detector") == name:
                profile["detector"] = new_name
            collection = profile.get("detectors")
            if isinstance(collection, dict):
                for detector_id, reference in collection.items():
                    if reference == name:
                        collection[detector_id] = new_name
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    return _write(document, original, dry_run, f"renamed detector {name} to {new_name}")


@command.command("delete")
@click.argument("name", shell_complete=_cli_completion.complete_detector)
@click.option("-y", "--yes", "yes", is_flag=True, help="Delete the exact previewed detector.")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; delete nothing.")
@output_option
def delete_command(name, yes, dry_run, json_output):
    """Delete an unreferenced named detector; irreversible."""
    if dry_run and json_output:
        raise click.UsageError("--dry-run and --output json cannot be combined")
    if json_output and not yes:
        raise click.UsageError(
            "--output json requires --yes; prompts are disabled in machine-output mode"
        )
    try:
        original, document = _catalog_io.catalog_text()
        _existing_detector(document, name)
        _catalog_io.require_writable_object("detectors", name)
        referents = _referencing_profiles(document, name)
        if referents:
            raise ValueError(
                f"cannot delete detector {name!r}; still referenced by profiles: "
                + ", ".join(referents)
            )
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure("cxr.detector.delete", {}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    del _catalog_io.detector_rows(document)[name]
    if dry_run:
        return _write(document, original, True, "")
    if not yes:
        _write(document, original, True, "")
        if not confirm_destructive(False, f"delete detector {name!r}? this cannot be undone"):
            return 0
    proposed = _catalog_io.render_catalog(document)
    try:
        current = _catalog_io.current_text()
        if current != original:
            raise ValueError("material catalog changed after preview; rerun command")
        _catalog_io.validate(_catalog_io.active_catalog_path(), proposed)
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure("cxr.detector.delete", {}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    _catalog_io.atomic_write(_catalog_io.active_catalog_path(), proposed)
    if json_output:
        emit_json_result(cli_json.JsonResult("cxr.detector.delete", {"deleted": name}))
        return 0
    emit_result(f"deleted detector {name}")
    return 0


@command.command("reset")
@click.argument("name", shell_complete=_cli_completion.complete_detector)
@click.argument("sections", nargs=-1, required=True, type=click.Choice(PHYSICAL_SECTIONS))
@click.option("-y", "--yes", is_flag=True, help="Remove the selected sections without prompting.")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def reset_command(name, sections, yes, dry_run):
    """Clear optional scorer, response or acquisition sections of a named detector.

    Use delete NAME for full removal. Changes affect every referencing profile.
    """
    try:
        original, document = _catalog_io.catalog_text()
        target = _existing_detector(document, name)
        _catalog_io.require_writable_object("detectors", name)
        for section in sections:
            if section not in target:
                raise ValueError(f"detector {name!r} has no {section} section")
            del target[section]
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    if not dry_run and not confirm_destructive(
        yes, f"Remove {', '.join(sections)} from detector {name}?"
    ):
        return 0
    return _write(document, original, dry_run, f"reset detector {name}")


@command.group("create")
def typed_create():
    """Create a scalar or planar detector, or clone an existing named detector.

    Fields have the same units and defaults as the API. Edits are validated
    before an atomic save; --dry-run previews a TOML diff without saving.
    """


def _register_create(kind):
    scalar_names = {"observation_angle_deg", "polar_acceptance_deg", "solid_angle_sr"}
    common = {"name", "source", "label", "dry_run"}
    params = [
        copy(param)
        for param in create_command.params
        if param.name in common
        or (kind != "clone" and ((param.name in scalar_names) == (kind == "scalar")))
    ]
    if kind == "clone":
        next(param for param in params if param.name == "source").required = True

    @click.pass_context
    def create(ctx, **values):
        return ctx.invoke(create_command, **values, _kind=None if kind == "clone" else kind)

    typed_create.add_command(
        click.Command(
            kind,
            params=params,
            callback=create,
            help={
                "scalar": "Create an angle/acceptance/solid-angle detector (deg, sr).",
                "planar": "Create a planar pixel detector (distance/pitch in mm).",
                "clone": "Copy an existing detector with required --from SOURCE.",
            }[kind],
        )
    )


for _kind in ("scalar", "planar", "clone"):
    _register_create(_kind)
