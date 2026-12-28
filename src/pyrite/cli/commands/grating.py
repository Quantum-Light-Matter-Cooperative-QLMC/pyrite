"""Inspect and maintain named grating records in the selected catalog."""

from collections.abc import Mapping

import click
import tomlkit

from pyrite._catalog_layout import _STEM_RE, object_sources
from pyrite.cli import _catalog_io
from pyrite.cli._unit_params import unit_float, unit_pair
from pyrite.cli.commands._instrument_catalog import catalog_result, curve_summary, range_text
from pyrite.cli.commands._profile_shared import write
from pyrite.console.output import confirm_destructive, emit_result, output_option
from pyrite.console.tables import display, emit_object, emit_table, flatten, object_origin


@click.group("grating")
def command():
    """Inspect and edit diffraction gratings and their mounts."""


@command.command("list")
@output_option(wide=True)
def list_command(json_output):
    """List gratings, groove densities (per mm), orders and efficiency curves."""
    from pyrite.materials import load_material_catalog

    payload = {"gratings": []}
    with catalog_result("cxr.grating.list", json_output, payload):
        path = _catalog_io.active_catalog_path()
        sources = object_sources(path, "gratings")
        payload["gratings"] = [
            {
                "name": name,
                "source": sources[name],
                "groove_density_per_mm": row["groove_density_per_mm"],
                "order": row["order"],
                "efficiency_curve": row.get("efficiency_curve"),
                "description": row.get("description"),
            }
            for name, row in load_material_catalog(path).gratings.items()
        ]
    if not json_output:
        emit_table(
            ("name", "source", "grooves/mm", "order", "curve", "description"),
            (
                (
                    row["name"],
                    object_origin(row["source"]),
                    row["groove_density_per_mm"],
                    row["order"],
                    row["efficiency_curve"],
                    row["description"] or "",
                )
                for row in payload["gratings"]
            ),
            empty="no gratings; create one with: pyrite grating create NAME",
        )


@command.command("show")
@click.argument("name")
@output_option(wide=True)
def show_command(name, json_output):
    """Inspect a grating, its mount and a summary of its efficiency curve."""
    from pyrite.materials import load_material_catalog

    payload = {}
    with catalog_result("cxr.grating.show", json_output, payload):
        path = _catalog_io.active_catalog_path()
        catalog = load_material_catalog(path)
        if name not in catalog.gratings:
            raise ValueError(f"unknown grating {name!r}; see pyrite grating list")
        row = catalog.gratings[name]
        definition = {k: dict(v) if isinstance(v, Mapping) else v for k, v in row.items()}
        origin = object_sources(path, "gratings")[name]
        summary = None
        if "efficiency_curve" in row:
            summary = curve_summary(catalog.curves[str(row["efficiency_curve"])])
        payload.update(name=name, origin=origin, definition=definition, curve=summary)
    if not json_output:
        rows = flatten(definition)
        if summary:
            rows.append(
                (
                    "curve",
                    f"{summary['quantity']}, {range_text(summary)}, "
                    f"{summary['points']} points, confidential={display(summary['confidential'])}",
                )
            )
        emit_object(f"grating {name}", rows, origin=origin)


def _change(action, name, operation, dry_run, json_output, *, new=None):
    payload = {"name": name, "dry_run": dry_run}
    if new is not None:
        payload["new"] = new
    with catalog_result(f"cxr.grating.{action}", json_output, payload):
        _text, doc = _catalog_io.catalog_text()
        original = _catalog_io.render_catalog(doc)
        operation(doc)
        verb = {"create": "created", "set": "updated", "rename": "renamed", "delete": "deleted"}
        done = f"{verb[action]} grating {name}"
        if new is not None:
            done += f" to {new}"

        def emit(text):
            if not json_output:
                emit_result(text)
            elif dry_run:
                payload["diff"] = text

        return write(doc, original, dry_run, done, emit=emit)


def _existing(doc, name):
    rows = doc.get("gratings", {})
    if not isinstance(rows, dict):
        raise ValueError("gratings must be a table")
    if name not in rows:
        raise ValueError(f"unknown grating {name!r}; see pyrite grating list")
    if not isinstance(rows[name], dict):
        raise ValueError(f"gratings.{name} must be a table")
    return rows[name]


def _new(doc, name):
    if not _STEM_RE.fullmatch(name):
        raise ValueError("grating name must start with a letter/digit and use [A-Za-z0-9._-]")
    if "gratings" not in doc:
        doc["gratings"] = tomlkit.table(is_super_table=True)
    if not isinstance(doc["gratings"], dict):
        raise ValueError("gratings must be a table")
    _catalog_io.require_new_object(doc["gratings"], "grating", name)


def _edit_options(function):
    return output_option(wide=True)(
        click.option(
            "--dry-run", is_flag=True, help="Validate and show the TOML diff without writing."
        )(function)
    )


def _fields(function):
    from pyrite.materials._gratings import ORDER_CONVENTIONS

    length = unit_float(float, "mm", "length")
    angle = unit_float(float, "deg", "angle", "angle")
    fields = (
        ("--label", str, "Display label."),
        ("--description", str, "Description."),
        (
            "--groove-density-per-mm",
            unit_float(float, "1/mm", "inverse length"),
            "Positive groove count per mm.",
        ),
        ("--order", int, "Nonzero signed diffraction order."),
        (
            "--order-convention",
            click.Choice(sorted(ORDER_CONVENTIONS)),
            "Sign convention for the grating equation.",
        ),
        ("--coating", str, "Coating material."),
        ("--blank-mm", unit_pair(float, "mm", "length"), "Blank width and length in mm."),
        ("--efficiency-curve", str, "Curve name in curves/ or 'none' to remove the reference."),
        ("--r-mm", length, "Entrance slit to grating distance in mm."),
        ("--alpha-deg", angle, "Incidence angle from the normal in degrees."),
        ("--band-nm", unit_pair(float, "nm", "length"), "Increasing wavelength limits in nm."),
        (
            "--r-prime-mm",
            unit_pair(float, "mm", "length"),
            "Image distances in mm at the band ends.",
        ),
        (
            "--beta-deg",
            unit_pair(float, "deg", "angle", "angle"),
            "Diffraction angles in degrees at the band ends.",
        ),
        (
            "--beta-h-deg",
            angle,
            "Focal-plane normal from the grating normal, in (-180, 180) degrees.",
        ),
        ("--r-h-prime-mm", length, "Perpendicular distance from grating to focal plane in mm."),
        ("--focal-plane-length-mm", length, "Focal plane length in mm."),
    )
    for option, kind, help_text in reversed(fields):
        function = click.option(option, type=kind, help=help_text)(function)
    return function


def _update(row, values):
    from pyrite.materials._gratings import _MOUNT_KEYS

    if "mount" not in row:
        row["mount"] = {}
    if not isinstance(row["mount"], dict):
        raise ValueError("grating mount must be a table with r_mm and alpha_deg")
    for key, value in values.items():
        if value is None:
            continue
        if key == "efficiency_curve" and value == "none":
            row.pop(key, None)
            continue
        key = key.replace("_h_", "_H_")
        table = row["mount"] if key in _MOUNT_KEYS else row
        table[key] = list(value) if isinstance(value, tuple) else value


@command.command("create")
@click.argument("name")
@click.option("--from", "source", help="Copy a named grating before applying overrides.")
@_fields
@_edit_options
def create_command(name, source, dry_run, json_output, **values):
    """Create a writable grating. Supply groove density, order, order convention,
    r and alpha when creating without --from.
    """

    def op(doc):
        _new(doc, name)
        row = _existing(doc, source).unwrap() if source is not None else {}
        _update(row, values)
        doc["gratings"][name] = row

    return _change("create", name, op, dry_run, json_output)


@command.command("set")
@click.argument("name")
@_fields
@_edit_options
def set_command(name, dry_run, json_output, **values):
    """Update only the specified fields of a writable grating."""
    if all(value is None for value in values.values()):
        raise click.UsageError("pass at least one field option")

    def op(doc):
        _catalog_io.require_writable_object("gratings", name)
        _update(_existing(doc, name), values)

    return _change("set", name, op, dry_run, json_output)


def _unreferenced(doc, name, action):
    _catalog_io.require_writable_object("gratings", name)
    row = _existing(doc, name)
    # Guard explicit references in the source document before editing. Current
    # simulation profiles do not yet consume these records.
    for table in ("profiles", "detectors"):
        owners = doc.get(table, {})
        if not isinstance(owners, dict):
            raise ValueError(f"{table} must be a table")
        for owner, record in owners.items():
            if not isinstance(record, dict):
                raise ValueError(f"{table}.{owner} must be a table")
            reference = record.get("grating")
            if isinstance(reference, dict):
                reference = reference.get("ref")
            if reference == name:
                raise ValueError(f"cannot {action} referenced grating {name!r}: {table}.{owner}")
    return row


@command.command("rename")
@click.argument("old")
@click.argument("new")
@_edit_options
def rename_command(old, new, dry_run, json_output):
    """Rename an unreferenced writable grating."""

    def op(doc):
        row = _unreferenced(doc, old, "rename")
        _new(doc, new)
        del doc["gratings"][old]
        doc["gratings"][new] = row

    return _change("rename", old, op, dry_run, json_output, new=new)


@command.command("delete")
@click.argument("name")
@click.option("-y", "--yes", is_flag=True, help="Confirm deletion without prompting.")
@_edit_options
def delete_command(name, yes, dry_run, json_output):
    """Delete an unreferenced grating permanently. Curve files are retained."""

    def op(doc):
        _unreferenced(doc, name, "delete")
        del doc["gratings"][name]

    if not dry_run and not yes:
        if json_output:
            raise click.UsageError("--output json requires --yes or --dry-run")
        _change("delete", name, op, True, False)
        if not confirm_destructive(False, f"permanently delete grating {name!r}?"):
            return 0
    return _change("delete", name, op, dry_run, json_output)
