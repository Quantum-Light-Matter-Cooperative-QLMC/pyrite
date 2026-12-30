"""Numerics and Physics on the CLI: named presets and profile-scoped fields.

``pyrite numerics`` / ``pyrite physics`` manage named presets, like ``pyrite
beam`` and ``pyrite detector`` manage theirs. ``pyrite profile numerics`` /
``pyrite profile physics`` show and edit one profile's own fields, which
override its attached preset. The two field sets are disjoint and follow the
API partition (``pyrite._numerics.PHYSICS_KEYS``).
"""

from typing import Any, cast

import click
from tomlkit.exceptions import ParseError

from pyrite.campaign import _profile_document, config_presets, profile_numerics, profile_summary

from ..._config_presets import NUMERICS, PHYSICS
from ..._numerics import PHYSICS_KEYS
from ...console import json as cli_json
from ...console.output import CLIError, emit_json_result, emit_result, output_option
from .. import _catalog_io, _completion
from .._groups import LazyGroup
from . import _calculation_options, _calculation_view, _profile_shared
from ._profile_shared import confirm_standard, write

_EMISSION_CHOICE = click.Choice(("incoherent", "coherent", "both"))
_HISTORY_HELP = (
    "Setting --cxr-histories or --brem-histories selects fixed history counts; "
    "return to adaptive sampling with 'pyrite profile numerics adaptive-sampling "
    "enable PROFILE'."
)


def _field_names(physics):
    return _calculation_options.field_names(physics=physics)


def _noun(physics):
    return "physics" if physics else "numerics"


def _fail(schema, json_output, exc):
    if json_output:
        emit_json_result(cli_json.failure(schema, {}, str(exc)))
        return 1
    raise CLIError(str(exc)) from None


# --------------------------------------------------------------------------- #
# Profile-scoped fields: pyrite profile numerics|physics
# --------------------------------------------------------------------------- #


def _emission_row(document, target):
    preset, preset_fields = config_presets.profile_preset(document, PHYSICS, target)
    source = (
        "profile"
        if "emission" in target
        else f"preset {preset}"
        if "emission" in preset_fields
        else "built-in"
    )
    return {
        "key": "emission",
        "label": "emission",
        "explicit": target.get("emission"),
        "effective": target.get("emission", preset_fields.get("emission", "incoherent")),
        "source": source,
    }


def _show(name, json_output, *, physics):
    """Show PROFILE's own Numerics or Physics fields."""
    noun = _noun(physics)
    schema = "pyrite.profile.physics.show" if physics else "cxr.profile.numerics.show"
    try:
        _, document = _catalog_io.catalog_text()
        target = _profile_document.existing_profile(document, name)
        resolution = profile_numerics.profile_resolution(document, target)
        if not physics:
            resolution = resolution.with_local_math()
        groups = [
            {
                **group,
                "fields": [
                    row
                    for row in cast(list[dict[str, Any]], group["fields"])
                    if (row["key"] in PHYSICS_KEYS) == physics
                ],
            }
            for group in resolution.groups()
        ]
        fields = [row for group in groups for row in group["fields"]]
        if physics:
            fields.insert(0, _emission_row(document, target))
        kind = PHYSICS if physics else NUMERICS
        preset = config_presets.profile_preset(document, kind, target)[0]
        if physics:
            payload: dict[str, Any] = {"profile": name, "preset": preset, "fields": fields}
        else:
            payload = {
                "profile": name,
                "preset": preset,
                "groups": [group for group in groups if group["fields"]],
            }
    except (OSError, ValueError, ParseError) as exc:
        return _fail(schema, json_output, exc)
    if json_output:
        emit_json_result(cli_json.JsonResult(schema, payload))
        return 0
    emit_result(f"[{name} {noun}]  preset: {preset or 'none'}")
    if physics:
        _calculation_view.emit_physics(fields)
    else:
        adaptive = profile_summary.adaptive_resolution(document, target)
        _calculation_view.emit_numerics(fields, adaptive=adaptive)
        _profile_shared.emit_adaptive_fix(name, adaptive["fixed_reason"])
    return 0


def _sampling_mode(document, name):
    adaptive = profile_summary.adaptive_resolution(
        document, _profile_document.existing_profile(document, name)
    )
    if adaptive["effective"] is None:
        return f"sampling mode: fixed ({adaptive['fixed_reason']})"
    return f"sampling mode: adaptive ({adaptive['source']} policy)"


def _setter(name):
    return f"pyrite profile physics set {name}"


def _setter_error(exc, name, physics):
    """Coupled off-state refusals are usage errors naming the fix; others exit 1."""
    coupled = _profile_shared.coupled_error(exc, _setter(name)) if physics else None
    return coupled or CLIError(str(exc))


def _pop_fiber(values, fields):
    """Remove the ``--cxr-fiber-*`` values (named in ``fields``) from ``values``."""
    return {
        key: value
        for flag, key in fields.items()
        if (value := values.pop(flag.replace("-", "_"), None)) is not None
    }


def _set(name, yes, dry_run, *, physics, emission=None, **values):
    names = _calculation_options.FIELD_NAMES
    fiber = _pop_fiber(values, _calculation_options.FIBER_FIELDS)
    updates = {
        names[key.replace("_", "-")]: value for key, value in values.items() if value is not None
    }
    if not updates and not fiber and emission is None:
        raise click.UsageError("provide at least one setting option")
    try:
        original, document = _catalog_io.catalog_text()
        target = _profile_document.existing_profile(document, name)
        if emission is not None:
            target["emission"] = emission
        if fiber:  # first: it names a malformed stored table before validation does
            profile_numerics.set_fiber(document, name, fiber)
        # Always run: an empty update still checks the line-grid policy (#117).
        profile_numerics.set_numerics(document, name, updates)
        mode = _sampling_mode(document, name)
    except (OSError, ValueError, ParseError) as exc:
        raise _setter_error(exc, name, physics) from None
    noun = _noun(physics)
    confirm_standard(name, f"set {noun} on", yes, dry_run)
    sampled = any(key in ("n_electrons", "n_electrons_brem") for key in updates)
    done = f"updated {noun} for profile {name}" + (f"; {mode}" if sampled else "")
    return write(document, original, dry_run, done, setter=_setter(name))


def _reset(name, selected, yes, dry_run, *, physics):
    every = _profile_reset_choices(physics)
    fields = tuple(selected) or every
    fiber_fields = _calculation_options.FIBER_FIELDS
    table_choices = ("emission", _calculation_options.FIBER_RESET, *fiber_fields)
    try:
        original, document = _catalog_io.catalog_text()
        target = _profile_document.existing_profile(document, name)
        if "emission" in fields:
            target.pop("emission", None)
        keys = tuple(
            dict.fromkeys(
                _calculation_options.FIELD_NAMES[field]
                for field in fields
                if field not in table_choices
            )
        )
        if keys:
            profile_numerics.reset_numerics(document, name, keys)
        if _calculation_options.FIBER_RESET in fields:
            profile_numerics.reset_fiber(document, name, explicit=bool(selected))
        elif fiber_keys := tuple(fiber_fields[field] for field in fields if field in fiber_fields):
            profile_numerics.reset_fiber(document, name, fiber_keys)
    except (OSError, ValueError, ParseError) as exc:
        raise _setter_error(exc, name, physics) from None
    confirm_standard(name, f"reset {_noun(physics)} on", yes, dry_run)
    return write(
        document,
        original,
        dry_run,
        f"reset {_noun(physics)} for profile {name}",
        setter=_setter(name),
    )


def _validate(name):
    try:
        _, document = _catalog_io.catalog_text()
        _profile_document.existing_profile(document, name)
        _catalog_io.validated_catalog(
            _catalog_io.active_catalog_path(),
            _catalog_io.render_catalog(document),
            profile=name,
        )
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    emit_result(f"valid profile {name}")


def _profile_set_params(physics):
    params: list[click.Parameter] = [
        click.Argument(("name",), metavar="PROFILE", shell_complete=_completion.complete_profile),
        *_calculation_options.field_params(physics=physics),
        *(() if physics else _calculation_options.fiber_params()),
    ]
    if physics:
        params.append(
            click.Option(
                ("--emission",),
                type=_EMISSION_CHOICE,
                help="CXR modes; cross-model constraints are validated before saving.",
            )
        )
    params += [
        click.Option(("-y", "--yes"), is_flag=True, help="Skip the standard-profile confirmation."),
        click.Option(("--dry-run",), is_flag=True, help="Validate and preview without saving."),
    ]
    return params


def _profile_reset_choices(physics):
    names = tuple(_field_names(physics))
    if physics:
        return (*names, "emission")
    return (*names, _calculation_options.FIBER_RESET, *_calculation_options.FIBER_FIELDS)


def _reset_help(physics):
    text = "Reset selected fields, or every field this command owns, to the preset/default."
    if physics:
        return text
    return (
        f"{text}\n\ncxr-fiber removes PROFILE's whole [cxr_fiber] table; a cxr-fiber-* "
        "field reverts that table entry to its default (resetting the required cutoff "
        "alone is refused while other entries remain)."
    )


def _build_profile_group(physics):
    noun = _noun(physics)
    other = _noun(not physics)
    lazy = (
        {}
        if physics
        else {
            "adaptive-sampling": "pyrite.cli.commands._profile_precision.command",
            "cxr-grid": "pyrite.cli.commands._profile_cxr_grid.command",
            "cone-split": "pyrite.cli.commands._profile_cone_split.command",
            "absorption-pruning": "pyrite.cli.commands._profile_absorption_pruning.command",
        }
    )
    owns = (
        "physical models, cutoffs, straggling, emission and the channeling model"
        if physics
        else "history sampling (adaptive or fixed), reflections/mosaic, integration, math mode, "
        "the channeling grid, the CXR-grid policy, detector-cone splitting and absorption pruning"
    )
    group = LazyGroup(
        noun,
        lazy_commands=lazy,
        lazy_help={
            "adaptive-sampling": "Adaptive sampling policy or fixed history counts on PROFILE.",
            "cxr-grid": "PROFILE's automatic CXR photon-grid policy.",
            "cone-split": "Experimental detector-cone splitting on PROFILE (off by default).",
            "absorption-pruning": (
                "Experimental final-continuum absorption pruning on PROFILE (off by default)."
            ),
        },
        no_args_is_help=True,
        help=(
            f"Show and edit PROFILE's own {noun} fields: {owns}.\n\n"
            f"Profile fields override the attached named preset (pyrite {noun}; attach "
            f"with 'pyrite profile set PROFILE --{noun} NAME'). {other.capitalize()} fields "
            f"live under 'pyrite profile {other}'."
        ),
    )

    @group.command(
        "show",
        help=(
            "Show PROFILE's effective fields as SETTING / VALUE / SOURCE groups.\n\n"
            "SOURCE is profile (set on PROFILE), preset:NAME (from the attached "
            "preset) or default (built in)."
            + ("" if physics else " Math mode can also come from env:PYRITE_MATH or config.")
        ),
    )
    @click.argument("name", metavar="PROFILE", shell_complete=_completion.complete_profile)
    @output_option(wide=True)
    def show(name, json_output):
        return _show(name, json_output, physics=physics)

    group.add_command(
        _calculation_options.ChannelingSectionCommand(
            "set",
            params=_profile_set_params(physics),
            callback=lambda **values: _set(**values, physics=physics),
            help=(
                f"Set PROFILE {noun} fields; validate and atomically save, or preview with "
                "--dry-run." + ("" if physics else f"\n\n{_HISTORY_HELP}")
            ),
        )
    )

    @group.command("reset", help=_reset_help(physics))
    @click.argument("name", metavar="PROFILE", shell_complete=_completion.complete_profile)
    @click.argument(
        "selected",
        metavar="[FIELDS]...",
        nargs=-1,
        type=click.Choice(_profile_reset_choices(physics)),
    )
    @click.option("-y", "--yes", is_flag=True, help="Skip the standard-profile confirmation.")
    @click.option("--dry-run", is_flag=True, help="Validate and preview without saving.")
    def reset(name, selected, yes, dry_run):
        return _reset(name, selected, yes, dry_run, physics=physics)

    @group.command("validate")
    @click.argument("name", metavar="PROFILE", shell_complete=_completion.complete_profile)
    def validate(name):
        """Validate PROFILE without running a simulation or writing files."""
        _validate(name)

    return group


profile_numerics_command = _build_profile_group(physics=False)
profile_physics_command = _build_profile_group(physics=True)


# --------------------------------------------------------------------------- #
# Named presets: pyrite numerics|physics
# --------------------------------------------------------------------------- #


def _build_noun(kind, help_text, lazy_commands, lazy_help, lazy_hidden):
    from . import config_preset

    presets = config_preset.build(kind)
    physics = kind is PHYSICS
    group = LazyGroup(
        kind.table,
        lazy_commands=lazy_commands,
        lazy_help=lazy_help,
        lazy_hidden=lazy_hidden,
        removed_commands={"precision": "adaptive-sampling"} if not physics else None,
        context_settings={"help_option_names": ["-h", "--help"]},
        no_args_is_help=True,
        help=help_text,
    )
    for command in presets.commands.values():
        group.add_command(command)
    return group


physics_command = _build_noun(
    PHYSICS,
    """Manage named physics presets: models, cutoffs, straggling and emission.

    A profile attaches a preset with 'pyrite profile set PROFILE --physics NAME';
    the profile's own fields (pyrite profile physics) override it. Bundled
    presets are read-only; clone one with 'create NAME --from SOURCE'.
    brem_source is currently an API-only setting.
    """,
    {},
    {},
    (),
)

numerics_command = _build_noun(
    NUMERICS,
    """Manage named numerics presets: sampling, reflections/mosaic, integration.

    Switch sampling with 'pyrite numerics set NAME --sampling adaptive' or
    '--sampling fixed'.

    Attach a preset with 'pyrite profile set PROFILE --numerics NAME'.
    Profile settings (pyrite profile numerics) override the preset. Bundled
    presets are read-only; clone one with 'create NAME --from SOURCE'.
    Physical models live under pyrite physics.
    """,
    {
        "energy-grid": "pyrite.cli.commands.energy_grid_surface.material_command",
    },
    {"energy-grid": "Derive and inspect specialist photon-grid artifacts."},
    (),
)
