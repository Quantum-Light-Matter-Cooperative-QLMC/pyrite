"""Manage catalog profiles (``[profiles.*]`` named campaigns)."""

import re

import click
import tomlkit
from tomlkit.exceptions import ParseError

from pyrite._numerics_vocabulary import TRANSPORT_KEYS
from pyrite.campaign import _profile_document, profile_detectors
from pyrite.cli import _catalog_io
from pyrite.cli import _completion as _cli_completion
from pyrite.cli._deprecations import canonical_option, removed_option
from pyrite.cli._groups import LazyGroup
from pyrite.cli._unit_params import unit_csv
from pyrite.cli.commands import (
    _calculation_options,
    _profile_detectors,
    _profile_filters,
    _profile_presets,
)
from pyrite.cli.commands._profile_members import (
    add_membership as _add_membership,
)
from pyrite.cli.commands._profile_members import (
    csv_materials as _csv_materials,
)
from pyrite.cli.commands._profile_members import (
    remove_membership as _remove_membership,
)
from pyrite.cli.commands._profile_shared import (
    confirm_standard as _confirm_standard,
)
from pyrite.cli.commands._profile_shared import existing_profile as _existing_profile
from pyrite.cli.commands._profile_shared import write as _write
from pyrite.console import json as cli_json
from pyrite.console.output import (
    AZIMUTH_CSV_RANGE,
    COUNT_CSV,
    ENERGY_CSV_RANGE,
    THICKNESS_CSV_RANGE,
    TILT_CSV_RANGE,
    CLIError,
    confirm_destructive,
    emit_json_result,
    emit_result,
    flatten_option_values,
    output_option,
)
from pyrite.console.tables import emit_table, object_origin

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
#: Mirrors ``materials.catalog._EMISSION_VALUES`` (kept local, not imported,
#: to avoid coupling this CLI module to that private catalog constant).
_EMISSION_VALUES = ("incoherent", "coherent", "both")
_RANGE_OPTIONS = (
    (
        "thickness",
        "--thickness",
        unit_csv(THICKNESS_CSV_RANGE, "angstrom", "length"),
        "ANGSTROM,...",
    ),
    ("energy", "--energy", unit_csv(ENERGY_CSV_RANGE, "keV", "energy"), "KEV,..."),
    ("polar", "--polar", unit_csv(TILT_CSV_RANGE, "deg", "angle", "angle"), "DEG,..."),
    ("azimuth", "--azimuth", unit_csv(AZIMUTH_CSV_RANGE, "deg", "angle", "angle"), "DEG,..."),
)
_PROFILE_UPDATE_LABELS = {
    "ne_line": "cxr histories",
    "ne_brem": "brem histories",
}

#: History-count profile settings (plan P2.4): single-value grids, sweepable.
_ACTIVE_DETECTOR_FIELDS = profile_detectors.ACTIVE_DETECTOR_FIELDS


def _catalog_key(label):
    return _profile_document.catalog_key(label)


def _ne_cli_options(function):
    for old in ("--cxr-trials", "--cxr-electrons"):
        function = removed_option(old, "--cxr-histories")(function)
    for old in ("--brem-trials", "--brem-electrons"):
        function = removed_option(old, "--brem-histories")(function)
    function = canonical_option(
        "-b",
        "--brem-histories",
        "ne_brem",
        type=COUNT_CSV,
        metavar="N,...",
        help="Monte Carlo electron histories used to estimate bremsstrahlung; positive integers.",
    )(function)
    function = canonical_option(
        "-l",
        "--cxr-histories",
        "ne_line",
        type=COUNT_CSV,
        metavar="N,...",
        help="Monte Carlo electron histories used to estimate the CXR spectrum; positive integers.",
    )(function)
    return function


def _transport_cli_options(function):
    function = click.option(
        "--max-de-frac",
        type=click.FloatRange(min=0.0),
        metavar="FRACTION",
        help="Cap one transport row's fractional mean energy loss; requires midpoint.",
    )(function)
    function = click.option(
        "--energy-model",
        type=click.Choice(_calculation_options._ENERGY_MODEL_VALUES),
        help="Transport clock model (frozen or midpoint).",
    )(function)
    function = click.option(
        "--straggling/--no-straggling",
        default=None,
        help="Collision energy-loss straggling: restricted soft loss in shell mode (default on), Urban fluctuations with continuous stopping (choose explicitly).",
    )(function)
    return function


def _range_cli_options(function):
    for label, flag, param_type, metavar in reversed(_RANGE_OPTIONS):
        help_text = {
            "thickness": "Crystal thicknesses in angstrom.",
            "energy": "Beam energies in keV.",
            "polar": "Polar tilts in degrees [0, 90).",
            "azimuth": "Azimuth tilts in degrees [0, 360].",
        }[label]
        function = click.option(
            flag,
            type=param_type,
            multiple=True,
            metavar=f"{metavar} | START:STOP:STEP",
            help=(
                f"{help_text} Comma-separated, mixable with start:stop:step ranges; "
                "repeat to combine."
            ),
        )(function)
    return function


def _collect_updates(thickness, energy, polar, azimuth, ne_line=None, ne_brem=None):
    return {
        label: value
        for label, value in {
            "thickness": flatten_option_values(thickness),
            "energy": flatten_option_values(energy),
            "polar": flatten_option_values(polar),
            "azimuth": flatten_option_values(azimuth),
            "ne_line": ne_line,
            "ne_brem": ne_brem,
        }.items()
        if value is not None
    }


def _unknown_profile(document, name):
    return _profile_document.unknown_profile(document, name)


def _check_name(name):
    if not _NAME_RE.fullmatch(name):
        raise click.UsageError(
            f"invalid profile name {name!r}: use letters, digits, '.', '_', '-' "
            "(start with a letter or digit)"
        )


def _profile_payload(document, name):
    from pyrite.campaign import profile_summary

    return profile_summary.profile_payload(document, name)


def _profile_mosaic_payload(document, name):
    target = _existing_profile(document, name)
    if not any(key in target for key in ("mosaic_grade", "mosaic_fwhm_deg", "targets")):
        return {}
    from pyrite.materials import load_material_catalog

    catalog = load_material_catalog(_catalog_io.active_catalog_path(), profile=name)
    grade, fwhm_deg = catalog.profile_mosaic_selections.get(name, (None, None))
    members = catalog.profile_materials(name)
    materials = {
        material: _mosaic_material_payload(catalog, material, grade, fwhm_deg)
        for material in (catalog.material_keys if members is None else members)
    }
    if grade is None and fwhm_deg is None and not any(row["enabled"] for row in materials.values()):
        return {}
    return {
        "grade": grade,
        "measured_fwhm_deg": fwhm_deg,
        "materials": materials,
    }


def _mosaic_material_payload(catalog, material, grade, fwhm_deg):
    spec = catalog.material(material)
    enabled = bool(spec.target_fields and spec.target_fields["mosaic"])
    if not enabled:
        return {"enabled": False, "effective_fwhm_deg": None}
    crystal = catalog.crystal(spec.crystal_key)
    if grade is not None:
        fwhm_deg = crystal.grade_fwhm_deg(grade)
    elif fwhm_deg is None:
        grade, fwhm_deg = crystal.mosaic_grade, crystal.mosaic_fwhm_deg
    return {"enabled": True, "effective_grade": grade, "effective_fwhm_deg": fwhm_deg}


def _energy_grid_refs(profile):
    return _profile_document.energy_grid_refs(profile)


class _ProfileGroup(LazyGroup):
    """``pyrite profile NAME`` aliases ``pyrite profile show NAME``."""

    def resolve_command(self, ctx, args):
        if args and not args[0].startswith("-") and args[0] not in self.list_commands(ctx):
            args = ["show", *args]
        return super().resolve_command(ctx, args)

    def shell_complete(self, ctx, incomplete):
        items = list(super().shell_complete(ctx, incomplete))
        items.extend(_cli_completion.complete_profile(ctx, None, incomplete))
        return items


@click.group(
    name="profile",
    cls=_ProfileGroup,
    deprecation_prefix="profile",
    lazy_commands={
        "numerics": "pyrite.cli.commands.calculation.profile_numerics_command",
        "physics": "pyrite.cli.commands.calculation.profile_physics_command",
    },
    lazy_help={
        "numerics": "Show/edit PROFILE's sampling, mosaic, integration and grid fields.",
        "physics": "Show/edit PROFILE's physical models, cutoffs and emission.",
    },
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
def command():
    """Manage catalog scan profiles (named campaign defaults).

    Profiles are named campaigns in ``[profiles.*]``. They own default ranges,
    electron-count grids, beam policy, detector geometry, and optional material
    membership. An absent ``materials`` key means all catalog materials.
    Membership uses ``set|add|remove --material``; ``set --all-materials``
    restores implicit membership. Per-material
    effective material ranges are inspected with ``profile ranges show``.

    Catalog TOML accepts quoted physical quantity strings for the supported
    unit-bearing grid, beam, detector, filter, response, acquisition, Physics,
    and Numerics preset fields; they resolve to the same canonical values as
    numeric TOML. CLI numeric options continue to use the field units shown in
    their help. See
    docs/repo-design/physical-units.md for supported fields and examples.

    Where settings live: ranges, membership, beam/detector references and
    emission use ``set|add|remove``. PROFILE's own sampling, mosaic,
    integration and CXR-grid fields use ``profile numerics``, including
    adaptive sampling (``profile numerics adaptive-sampling``, the default
    unless fixed history counts are set); its physical models and cutoffs use
    ``profile physics``. Named presets those override are managed with
    ``pyrite numerics`` and ``pyrite physics`` and attached with ``set
    --numerics|--physics NAME``. Filters and detector membership use ``filter``
    and ``detector``. Each run scores every attached detector ID individually.
    Reusable beams and detectors are named objects
    edited with ``pyrite beam`` and ``pyrite detector``. The full map is
    docs/repo-design/profile-settings.md. Bundled demos are read-only (copy
    with ``create NAME --from DEMO``); yours live in ``catalog.user``.

    \b
    Examples:
      pyrite profile list
      pyrite profile show sub_100keV        (or: pyrite profile sub_100keV)
      pyrite profile create sub_100keV --energy 30:100:10
      pyrite profile set sub_100keV --detector eds
      pyrite profile detector add sub_100keV side --detector reference --dry-run
      pyrite profile detector add sub_100keV side --detector reference --yes
      pyrite profile detector list sub_100keV
      pyrite run sub_100keV
      pyrite profile numerics show sub_100keV
      pyrite profile numerics adaptive-sampling set sub_100keV --target-rse 0.02
      pyrite profile numerics set sub_100keV --cxr-histories 2000   (fixed counts)
      pyrite profile physics set sub_100keV --elastic-model mott
      pyrite profile numerics cxr-grid show sub_100keV
      pyrite profile add sub_100keV --energy 75
      pyrite profile set sub_100keV --material hopg,mose2
      pyrite profile rename sub_100keV sub100
      pyrite profile delete sub_100keV -y
    """


@command.group("ranges")
def ranges_command():
    """Inspect campaign sweep ranges, including per-material overrides."""


@ranges_command.command("show")
@click.argument("name", metavar="PROFILE", shell_complete=_cli_completion.complete_profile)
@click.argument("material", shell_complete=_cli_completion.complete_material)
@output_option
def ranges_show_command(name, material, json_output):
    """Show effective ranges and sources for MATERIAL in PROFILE.

    An attached target supplies the geometry. For a stack, thickness is the
    thickness of the entrance layer.

    Preserves the legacy cxr.material.show JSON envelope and units: energy in
    keV, thickness in angstrom, polar/azimuth in degrees. No files are changed.
    """
    from .material import _show

    return _show(material, name, json_output)


command.add_command(_profile_detectors.command)


command.add_command(_profile_filters.command)


@command.command("list")
@output_option
def list_command(json_output):
    """List profiles: source, membership, override, and grid-ref counts."""
    try:
        document, sources = _catalog_io.catalog_listing("profiles")
        profiles = _catalog_io.profile_rows(document)
        rows = [
            {
                "name": name,
                "source": sources.get(name, "catalog"),
                "materials": (
                    list(materials) if isinstance(materials := row.get("materials"), list) else None
                ),
                "overrides": sorted(
                    material
                    for material, override in _catalog_io.profile_overrides(row).items()
                    if isinstance(override, dict) and override
                ),
                "energy_grid_refs": _energy_grid_refs(row),
            }
            for name, row in profiles.items()
        ]
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure("cxr.profile.list", {"profiles": []}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    if json_output:
        emit_json_result(cli_json.JsonResult("cxr.profile.list", {"profiles": rows}))
        return 0
    emit_table(
        ("name", "origin", "materials", "overrides", "grid refs"),
        [
            (
                row["name"],
                object_origin(row["source"]),
                "all (implicit)" if row["materials"] is None else len(row["materials"]),
                len(row["overrides"] or []),
                len(row["energy_grid_refs"] or {}),
            )
            for row in rows
        ],
        empty="no profiles; create one with: pyrite profile create NAME",
    )
    return 0


@command.command("show")
@click.argument("name", shell_complete=_cli_completion.complete_profile)
@output_option(wide=True)
def show_command(name, json_output):
    """Show PROFILE in tables grouped by CLI settings owner.

    Sweep axes, instruments, numerics, precision, line-grid policy, energy grids
    and non-grid material overrides have separate sections. Energy grids report
    defaults, overrides and stored artifacts; uniform bounds resolve per case.
    Trial counts defer to the
    precision policy in adaptive mode.
    Use --output json for the stable automation payload."""
    try:
        _text, document = _catalog_io.catalog_text()
        payload = _profile_payload(document, name)
        mosaic = _profile_mosaic_payload(document, name)
        if mosaic:
            payload["mosaic"] = mosaic
        if not json_output:
            from pyrite.campaign import profile_numerics

            from . import _profile_show

            target = _existing_profile(document, name)
            resolution = profile_numerics.profile_resolution(document, target)
            grid_rows = _profile_show.energy_grid_rows(document, target)
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure("cxr.profile.show", {}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    if json_output:
        emit_json_result(cli_json.JsonResult("cxr.profile.show", payload))
        return 0
    names = {value: key for key, value in _calculation_options.FIELD_NAMES.items()}
    _profile_show.emit_show(payload, target, resolution, names, grid_rows)
    return 0


@command.command("create")
@click.argument("name")
@click.option(
    "--from",
    "source",
    metavar="SOURCE",
    shell_complete=_cli_completion.complete_profile,
    help=(
        "Explicitly clone SOURCE, including beam, detector, filters, emission, transport "
        "numerics, and line-grid policy; material overrides stay local."
    ),
)
@_range_cli_options
@_ne_cli_options
@_transport_cli_options
@click.option(
    "--beam",
    "beam_name",
    metavar="NAME",
    shell_complete=_cli_completion.complete_beam,
    help="Attach a named [beams.NAME] reference; create it with 'pyrite beam create'.",
)
@click.option(
    "--detector",
    "detector_name",
    metavar="NAME",
    shell_complete=_cli_completion.complete_detector,
    help=(
        "Attach or replace the sole detector. Add further detectors with 'profile detector add PROFILE ID --detector NAME'; "
        "edit a specific ID with 'profile detector set PROFILE ID'. The reference detector uses the Timepix3 "
        "aperture with ideal response and raw spectra. Create objects with 'pyrite detector create'."
    ),
)
@canonical_option(
    "--material",
    "materials",
    metavar="KEY,...",
    shell_complete=_cli_completion.complete_material_csv,
    help="Set explicit initial membership (comma-separated material keys).",
)
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def create_command(
    name,
    source,
    thickness,
    energy,
    polar,
    azimuth,
    ne_line,
    ne_brem,
    straggling,
    energy_model,
    max_de_frac,
    materials,
    beam_name,
    detector_name,
    dry_run,
):
    """Create a profile from packaged sweep defaults, or explicitly clone --from.

    Range options replace individual grids. ``--material`` replaces membership.
    Without --from, packaged standard per-material overrides are copied only
    for member materials; no line-grid policy or numerics are copied. An
    explicit --from clones instrument and physics sections (including numerics
    and the line-grid policy), plus ranges and membership; per-material
    overrides are not cloned. Beam phase space and detector geometry are set
    only through named objects: build them with ``pyrite beam create`` /
    ``pyrite detector create`` and attach them here with --beam NAME /
    --detector NAME. Use --detector reference for the ideal Timepix3 aperture.
    """
    _check_name(name)
    updates = _collect_updates(thickness, energy, polar, azimuth, ne_line, ne_brem)
    transport_updates = {
        key: value
        for key, value in (
            ("straggling", straggling),
            ("energy_model", energy_model),
            ("max_dE_frac", max_de_frac),
        )
        if value is not None
    }
    source_name = source
    try:
        original, document = _catalog_io.catalog_text()
        inherited = []
        if source is not None:
            source_row = _profile_document.profile_rows(document).get(source, {})
            inherited = [
                label
                for key, label in (
                    ("beam", "beam"),
                    ("detector", "detector"),
                    ("detectors", "detector collection"),
                    ("physical_detector", "physical detector"),
                    ("filters", "filters"),
                    ("targets", "targets"),
                    ("emission", "emission"),
                    ("temporal_profile", "temporal profile"),
                )
                if key in source_row
            ]
            if any(key in source_row for key in TRANSPORT_KEYS):
                inherited.append("transport numerics")
            if "line_grid_policy" in source_row:
                inherited.append("line-grid policy")
        from pyrite.campaign import profile_lifecycle

        profile_lifecycle.create_profile(
            document,
            name,
            source_name,
            updates=updates,
            beam_name=beam_name,
            detector_name=detector_name,
            transport_updates=transport_updates,
            materials=materials,
        )
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    message = f"created profile {name}"
    if source is not None:
        message += f" from {source}"
        if inherited:
            message += f" (inherited: {', '.join(inherited)})"
    return _write(document, original, dry_run, message)


@command.command("set")
@click.argument("name", shell_complete=_cli_completion.complete_profile)
@_range_cli_options
@_ne_cli_options
@_transport_cli_options
@click.option(
    "--beam",
    "beam_name",
    metavar="NAME",
    shell_complete=_cli_completion.complete_beam,
    help="Attach a named [beams.NAME] reference; create it with 'pyrite beam create'.",
)
@click.option(
    "--detector",
    "detector_name",
    metavar="NAME",
    shell_complete=_cli_completion.complete_detector,
    help=(
        "Attach or replace the sole detector. Add further detectors with 'profile detector add PROFILE ID --detector NAME'; "
        "edit a specific ID with 'profile detector set PROFILE ID'. The reference detector uses the Timepix3 "
        "aperture with ideal response and raw spectra. Create objects with 'pyrite detector create'."
    ),
)
@_profile_presets.attach_options
@canonical_option(
    "--material",
    "materials",
    metavar="KEY,...",
    shell_complete=_cli_completion.complete_material_csv,
    help="Replace explicit membership with comma-separated material keys.",
)
@click.option(
    "--all-materials",
    is_flag=True,
    help="Restore implicit membership in every catalog material.",
)
@click.option(
    "--emission",
    type=click.Choice(_EMISSION_VALUES),
    help="Replace the emission policy (incoherent/coherent/both).",
)
@click.option(
    "--mosaic-grade",
    metavar="GRADE",
    help="Choose a catalog rocking-curve grade, or use 'none' to restore the catalog default.",
)
@click.option(
    "--mosaic-fwhm-deg",
    type=click.FloatRange(min=0, min_open=True),
    metavar="DEG",
    help="Use a measured rocking-curve FWHM in degrees instead of a grade. Requires target mosaic.",
)
@click.option(
    "--temporal-profile/--no-temporal-profile",
    "temporal_profile",
    default=None,
    help=(
        "Also compute the line temporal intensity profile I(t) (photons/sr/electron/fs) "
        "beside each CXR spectrum. Off by default; on runs the slower per-reflection "
        "line route and changes the dataset identity."
    ),
)
@click.option("-y", "--yes", "yes", is_flag=True, help="Skip the 'standard' confirmation prompt.")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def set_command(
    name,
    thickness,
    energy,
    polar,
    azimuth,
    ne_line,
    ne_brem,
    straggling,
    energy_model,
    max_de_frac,
    materials,
    beam_name,
    detector_name,
    presets,
    all_materials,
    emission,
    mosaic_grade,
    mosaic_fwhm_deg,
    temporal_profile,
    yes,
    dry_run,
):
    """Replace ranges, instrument and model references, emission, or mosaic selection.

    NAME must already exist (create it with ``pyrite profile create``); unknown
    names error with suggestions. Editing 'standard' prompts for confirmation
    unless --yes is given; --dry-run never prompts. Emission replaces the
    supplied field; unlike range grids, it is not accepted by add/remove --
    except via --coherent/--incoherent for incremental switching. Beam phase
    space and detector geometry are set only through named objects: edit them
    with ``pyrite beam set`` / ``pyrite detector set``, or attach different ones
    here with --beam NAME / --detector NAME.
    """
    mosaic_selection = _mosaic_selection(mosaic_grade, mosaic_fwhm_deg)
    updates = _collect_updates(thickness, energy, polar, azimuth, ne_line, ne_brem)
    transport_updates = {
        key: value
        for key, value in (
            ("straggling", straggling),
            ("energy_model", energy_model),
            ("max_dE_frac", max_de_frac),
        )
        if value is not None
    }
    if materials is not None and all_materials:
        raise click.UsageError("--material and --all-materials are mutually exclusive")
    action_fields = [
        *(
            field
            for field, value in (("beam", beam_name), ("detector", detector_name))
            if value is not None
        ),
        *_profile_presets.tables(presets),
        *(
            field
            for field, value in (
                ("emission", emission),
                ("temporal profile", temporal_profile),
                ("mosaic selection", mosaic_selection),
            )
            if value is not None
        ),
        *transport_updates,
    ]
    changes_membership = materials is not None or all_materials
    if not any((updates, action_fields, changes_membership)):
        raise click.UsageError(
            "provide a range, beam, detector, preset, transport, membership, emission, "
            "temporal-profile, or mosaic selection option"
        )
    try:
        original, document = _catalog_io.catalog_text()
        from pyrite.campaign import profile_lifecycle

        overwriting = profile_lifecycle.set_profile(
            document,
            name,
            updates=updates,
            beam_name=beam_name,
            detector_name=detector_name,
            transport_updates=transport_updates,
            materials=materials,
            all_materials=all_materials,
            emission=emission,
            temporal_profile=temporal_profile,
            presets=presets,
            mosaic_selection=mosaic_selection,
        )
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    if any((overwriting, action_fields, changes_membership)):
        fields = ", ".join([*overwriting, *action_fields]) or "materials"
        _confirm_standard(name, f"set {fields} on", yes, dry_run)
    changes = "; ".join(
        (
            f"{_PROFILE_UPDATE_LABELS.get(label, label)} changed from "
            f"{_profile_document.display(overwriting[label])} "
            f"to {_profile_document.display(updates[label])}"
            if label in overwriting
            else f"{_PROFILE_UPDATE_LABELS.get(label, label)} set to "
            f"{_profile_document.display(updates[label])}"
        )
        for label in updates
    )
    return _write(
        document,
        original,
        dry_run,
        f"updated profile {name}{': ' + changes if changes else ''}",
    )


def _mosaic_selection(grade, fwhm_deg):
    if grade is not None:
        if fwhm_deg is not None:
            raise click.UsageError("--mosaic-grade and --mosaic-fwhm-deg are mutually exclusive")
        return {} if grade == "none" else {"mosaic_grade": grade}
    return None if fwhm_deg is None else {"mosaic_fwhm_deg": fwhm_deg}


def _merge_values(name, updates, *, add):
    original, document = _catalog_io.catalog_text()
    from pyrite.campaign import profile_lifecycle

    profile_lifecycle.merge_values(document, name, updates, add=add)
    return original, document


def _apply_emission_add(target, coherent, incoherent):
    from pyrite.campaign import profile_lifecycle

    return profile_lifecycle.apply_emission_add(target, coherent, incoherent)


def _apply_emission_remove(name, target, coherent, incoherent):
    from pyrite.campaign import profile_lifecycle

    return profile_lifecycle.apply_emission_remove(name, target, coherent, incoherent)


@command.command("add")
@click.argument("name", shell_complete=_cli_completion.complete_profile)
@_range_cli_options
@_ne_cli_options
@canonical_option(
    "--material",
    "materials",
    metavar="KEY,...",
    shell_complete=_cli_completion.complete_material_csv,
    help="Add comma-separated material keys to explicit membership.",
)
@click.option(
    "--coherent", is_flag=True, help="Add coherent emission (unions with any existing mode)."
)
@click.option(
    "--incoherent", is_flag=True, help="Add incoherent emission (unions with any existing mode)."
)
@click.option("-y", "--yes", "yes", is_flag=True, help="Skip the 'standard' confirmation prompt.")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def add_command(
    name,
    thickness,
    energy,
    polar,
    azimuth,
    ne_line,
    ne_brem,
    materials,
    coherent,
    incoherent,
    yes,
    dry_run,
):
    """Incrementally add values to profile grids, or emission modes.

    Incremental edit: ``pyrite profile add sub_100keV --energy 75`` inserts 75 keV
    without re-listing the grid. No prompt except on 'standard'. --coherent and
    --incoherent union into the profile's emission mode set; a set that ends up
    covering both modes auto-switches to 'both' (logged, not silent).
    """
    updates = _collect_updates(thickness, energy, polar, azimuth, ne_line, ne_brem)
    if not updates and materials is None and not coherent and not incoherent:
        raise click.UsageError("provide a range, membership, or emission option")
    try:
        if updates:
            original, document = _merge_values(name, updates, add=True)
        else:
            original, document = _catalog_io.catalog_text()
            _existing_profile(document, name)
        added = skipped = []
        if materials is not None:
            requested = _csv_materials(materials)
            added, skipped = _add_membership(document, name, requested)
        emission_result = None
        if coherent or incoherent:
            target = _existing_profile(document, name)
            emission_result = _apply_emission_add(target, coherent, incoherent)
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    action_bits = []
    if updates:
        action_bits.append("values")
    if materials is not None:
        action_bits.append("materials")
    if coherent or incoherent:
        action_bits.append("emission")
    action = f"add {'/'.join(action_bits) or 'materials'} to"
    _confirm_standard(name, action, yes, dry_run)
    message = f"updated profile {name}"
    if materials is not None:
        message += f": added {', '.join(added) or '(none)'}"
        if skipped:
            message += f"; already members: {', '.join(skipped)}"
    if emission_result is not None:
        label, added_modes, auto_both = emission_result
        message += f"; emission: added {', '.join(added_modes)}"
        if auto_both:
            message += f" (auto-switched to '{label}')"
    return _write(document, original, dry_run, message)


@command.command("remove")
@click.argument("name", shell_complete=_cli_completion.complete_profile)
@_range_cli_options
@canonical_option(
    "--material",
    "materials",
    metavar="KEY,...",
    shell_complete=_cli_completion.complete_material_csv,
    help="Remove comma-separated material keys from explicit membership.",
)
@click.option("--coherent", is_flag=True, help="Remove coherent emission from the mode set.")
@click.option("--incoherent", is_flag=True, help="Remove incoherent emission from the mode set.")
@click.option(
    "--beam",
    "detach_beam",
    is_flag=True,
    help="Detach the profile's beam (named reference or inline block).",
)
@_profile_presets.detach_options
@click.option("-y", "--yes", "yes", is_flag=True, help="Skip the 'standard' confirmation prompt.")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def remove_command(
    name,
    thickness,
    energy,
    polar,
    azimuth,
    materials,
    coherent,
    incoherent,
    detach_beam,
    detach,
    yes,
    dry_run,
):
    """Remove values from an existing profile's grids, or emission modes.

    Every listed grid value must be present; otherwise nothing is written.
    Catalog validation rejects removals that would empty a required grid.
    --coherent/--incoherent subtract from the profile's emission mode set; a
    requested mode not currently present errors. Emptying the set (e.g.
    removing the sole explicit mode) drops the ``emission`` key entirely,
    reverting to the built-in incoherent default. Removing one mode from
    'both' leaves the other explicit -- e.g. removing incoherent from 'both'
    leaves 'coherent'.
    """
    updates = _collect_updates(thickness, energy, polar, azimuth)
    if not (updates or materials is not None or coherent or incoherent) and not (
        detach_beam or detach
    ):
        raise click.UsageError("provide a range, membership, beam, preset, or emission option")
    try:
        if updates:
            original, document = _merge_values(name, updates, add=False)
        else:
            original, document = _catalog_io.catalog_text()
            _existing_profile(document, name)
        removed = missing = []
        if materials is not None:
            requested = _csv_materials(materials)
            removed, missing = _remove_membership(document, name, requested)
        emission_result = None
        if coherent or incoherent:
            target = _existing_profile(document, name)
            emission_result = _apply_emission_remove(name, target, coherent, incoherent)
        removed_beam = None
        if detach_beam:
            target = _existing_profile(document, name)
            existing_beam = target.get("beam")
            if existing_beam is None:
                raise ValueError(f"profile {name} has no beam to remove")
            removed_beam = str(existing_beam) if isinstance(existing_beam, str) else "(inline)"
            del target["beam"]
        detached = _profile_presets.detach(document, name, detach)
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    action_bits = []
    if updates:
        action_bits.append("values")
    if materials is not None:
        action_bits.append("materials")
    if coherent or incoherent:
        action_bits.append("emission")
    if detach_beam:
        action_bits.append("beam")
    action_bits.extend(detached)
    action = f"remove {'/'.join(action_bits) or 'materials'} from"
    _confirm_standard(name, action, yes, dry_run)
    message = f"updated profile {name}"
    if materials is not None:
        message += f": removed {', '.join(removed) or '(none)'}"
        if missing:
            message += f"; not members: {', '.join(missing)}"
    if emission_result is not None:
        label, removed_modes = emission_result
        message += f"; emission: removed {', '.join(removed_modes)}"
        message += f" (now '{label}')" if label is not None else " (no explicit emission left)"
    if removed_beam is not None:
        message += f"; beam: detached {removed_beam}"
    message += _profile_presets.detached_message(detached)
    return _write(document, original, dry_run, message)


@command.command("rename")
@click.argument("name", shell_complete=_cli_completion.complete_profile)
@click.argument("new_name")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; write nothing.")
def rename_command(name, new_name, dry_run):
    """Rename profile NAME to NEW_NAME.

    'standard' cannot be renamed: profile-name defaults throughout PyRITE
    assume it exists. NEW_NAME must not already exist. Migrates the profile's
    ``[energy_grids.NAME]`` fallback bucket (if any) to ``NEW_NAME`` alongside it.
    """
    if name == "standard":
        raise CLIError("cannot rename profile 'standard': the catalog schema requires it")
    _check_name(new_name)
    if new_name == name:
        raise CLIError(f"profile {name!r} already named {new_name!r}")
    try:
        original, document = _catalog_io.catalog_text()
        from pyrite.campaign import profile_lifecycle

        profile_lifecycle.rename_profile(document, name, new_name)
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    return _write(document, original, dry_run, f"renamed profile {name} to {new_name}")


@command.command("delete")
@click.argument("name", shell_complete=_cli_completion.complete_profile)
@click.option("-y", "--yes", "yes", is_flag=True, help="Delete the exact previewed profile.")
@click.option("--dry-run", is_flag=True, help="Print proposed TOML diff; delete nothing.")
@output_option
def delete_command(name, yes, dry_run, json_output):
    """Delete a profile; irreversible. 'standard' cannot be deleted.

    Blocked while the shared energy-grid store still references the profile
    (an ``[energy_grids.NAME]`` fallback bucket); referents are listed.
    """
    if dry_run and json_output:
        raise click.UsageError("--dry-run and --output json cannot be combined")
    if json_output and not yes:
        raise click.UsageError(
            "--output json requires --yes; prompts are disabled in machine-output mode"
        )
    if name == "standard":
        raise CLIError("cannot delete profile 'standard': the catalog schema requires it")
    try:
        original, document = _catalog_io.catalog_text()
        from pyrite.campaign import profile_lifecycle

        n_overrides = profile_lifecycle.delete_profile(document, name)
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure("cxr.profile.delete", {}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    if dry_run:
        return _write(document, original, True, "")
    if not yes:
        _write(document, original, True, "")
        if not confirm_destructive(
            False,
            f"delete profile {name!r} (ranges, {n_overrides} material overrides)? "
            "this cannot be undone",
        ):
            return 0
    proposed = tomlkit.dumps(document)
    try:
        current = _catalog_io.current_text()
        if current != original:
            raise ValueError("material catalog changed after preview; rerun command")
        _catalog_io.validate(_catalog_io.active_catalog_path(), proposed)
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure("cxr.profile.delete", {}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    _catalog_io.atomic_write(_catalog_io.active_catalog_path(), proposed)
    if json_output:
        emit_json_result(cli_json.JsonResult("cxr.profile.delete", {"deleted": name}))
        return 0
    emit_result(f"deleted profile {name}")
    return 0
