"""Read-only inspection of instrument curve assets, including unused files."""

from collections import defaultdict
from collections.abc import Mapping

import click

from pyrite import _catalog_layout as layout
from pyrite.cli import _catalog_io
from pyrite.cli.commands._instrument_catalog import catalog_result, curve_summary, range_text
from pyrite.console.output import output_option
from pyrite.console.tables import emit_object, emit_table, flatten, object_origin


def _assets(path, catalog, name=None):
    """Include hand-authored curves before any catalog object references them."""
    from pyrite.materials._curves import curve_path, parse_curve

    roots = [("catalog", layout.catalog_root(path))]
    if layout.is_layered(path):
        roots = [("bundled", path), ("user", layout.user_layer())]
    assets = {}
    for source, root in roots:
        directory = root / layout.CURVE_DIR
        if directory.is_symlink():
            raise ValueError(f"{directory}: unsafe symlink in curve path")
        if not directory.exists():
            continue
        names = (
            {name}
            if name is not None
            else {
                file.stem
                for file in directory.iterdir()
                if file.suffix in (".toml", ".csv") and not file.name.startswith(".")
            }
        )
        for key in sorted(names):
            file = curve_path(key, root)
            if file is None:
                continue
            if key in assets:
                raise ValueError(f"curve {key!r} exists in both bundled and user catalogs")
            curve = catalog.curves.get(key)
            if curve is None:
                try:
                    curve = parse_curve(key, file)
                except ValueError as exc:
                    raise ValueError(f"curve {key!r}: {exc}") from None
            assets[key] = (source, curve)
    return assets


def _usage(catalog):
    users = defaultdict(list)
    for name, row in catalog.gratings.items():
        if "efficiency_curve" in row:
            users[row["efficiency_curve"]].append(f"gratings.{name}")

    def detector(location, row):
        response = row.get("response")
        if isinstance(response, Mapping) and "qe_curve" in response:
            users[response["qe_curve"]].append(location)

    named = {id(row) for row in catalog.detectors.values()}
    for name, row in catalog.detectors.items():
        detector(f"detectors.{name}", row)
    for profile, detectors in catalog.profile_detector_sets.items():
        for key, row in detectors.items():
            if id(row) not in named:
                detector(f"profiles.{profile}.detectors.{key}", row)
    return users


@click.group("curve")
def command():
    """Inspect instrument curves authored in curves/ as CSV or TOML."""


@command.command("list")
@output_option(wide=True)
def list_command(json_output):
    """List curve ranges in file units, confidentiality and catalog uses."""
    from pyrite.materials import load_material_catalog

    payload = {"curves": []}
    with catalog_result("cxr.curve.list", json_output, payload):
        path = _catalog_io.active_catalog_path()
        catalog = load_material_catalog(path)
        users = _usage(catalog)
        payload["curves"] = [
            {"name": name, "source": source, **curve_summary(curve), "used_by": users[name]}
            for name, (source, curve) in _assets(path, catalog).items()
        ]
    if not json_output:
        emit_table(
            ("name", "source", "quantity", "range", "points", "confidential", "used by"),
            (
                (
                    row["name"],
                    object_origin(row["source"]),
                    row["quantity"],
                    range_text(row),
                    row["points"],
                    row["confidential"],
                    ", ".join(row["used_by"]) or "none",
                )
                for row in payload["curves"]
            ),
            empty="no curves",
        )


@command.command("show")
@click.argument("name")
@click.option("--values", is_flag=True, help="Include all samples in ascending eV and fractions.")
@output_option(wide=True)
def show_command(name, values, json_output):
    """Show provenance and range. JSON includes samples even for confidential curves."""
    from pyrite.materials import load_material_catalog

    payload = {}
    with catalog_result("cxr.curve.show", json_output, payload):
        path = _catalog_io.active_catalog_path()
        catalog = load_material_catalog(path)
        assets = _assets(path, catalog, name)
        if name not in assets:
            raise ValueError(f"unknown curve {name!r}; see pyrite curve list")
        origin, curve = assets[name]
        fields = {
            **curve_summary(curve),
            "label": curve.label,
            "source": curve.source,
            "revision": curve.revision,
            "digitization": curve.digitization,
            "used_by": _usage(catalog)[name],
        }
        payload.update(name=name, origin=origin, **fields)
        if json_output:
            payload.update(energy_eV=curve.energy_eV, value=curve.value)
    if not json_output:
        emit_object(f"curve {name}", flatten(fields), origin=origin)
        if values:
            emit_table(("energy (eV)", "value"), zip(curve.energy_eV, curve.value, strict=True))
