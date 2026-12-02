"""``pyrite profile numerics absorption-pruning``: a profile's pruning opt-in (#1568)."""

import click
import tomlkit
from tomlkit.exceptions import ParseError

from pyrite._absorption_pruning import LINE_PRUNING_MODEL, AbsorptionPruning
from pyrite._absorption_pruning_profile import FIELDS, absorption_pruning_from_profile
from pyrite.campaign._profile_document import existing_profile
from pyrite.cli import _catalog_io
from pyrite.cli import _completion as _cli_completion
from pyrite.cli.commands._profile_shared import confirm_standard, write
from pyrite.console import json as cli_json
from pyrite.console.output import CLIError, emit_json_result, emit_result, output_option
from pyrite.console.tables import emit_settings

_KEY = "absorption_pruning"
_SCHEMA = "pyrite.profile.numerics.absorption-pruning.show"
_DEFAULTS = AbsorptionPruning()
_ENABLE = "pyrite profile numerics absorption-pruning enable {name}"


def _field_options(function):
    """Attach one typed option per :class:`AbsorptionPruning` profile field."""
    function = click.option(
        "--lines/--no-lines",
        default=None,
        help=(
            "Also drop final incoherent CXR lines below the threshold (CuPy backend only; "
            "coherent, temporal and line-roulette profiles are refused). Default off."
        ),
    )(function)
    return click.option(
        "--threshold",
        type=click.FloatRange(min=0.0, max=1.0, min_open=True, max_open=True),
        metavar="T",
        help=(
            "Drop escape pieces whose transmission toward the detector is at most T at "
            "every photon node of a block, in (0, 1). The omitted yield is at most T times "
            f"the omitted unattenuated source. Default {_DEFAULTS.threshold:g}."
        ),
    )(function)


def _explicit(target):
    """PROFILE's explicit field overrides, ``{}`` for the defaults, or ``None`` when off."""
    value = target.get(_KEY)
    if value is None:
        return None
    plain = value.unwrap() if hasattr(value, "unwrap") else value
    absorption_pruning_from_profile(plain)  # refuses a malformed stored value
    return {} if plain is True else dict(plain)


def _store(target, explicit):
    """Write ``true`` for the defaults, else an inline table in field order."""
    if not explicit:
        target[_KEY] = True
        return
    table = tomlkit.inline_table()
    for key in FIELDS:
        if key in explicit:
            table[key] = explicit[key]
    target[_KEY] = table


def _updates(values):
    """Validate supplied options at the CLI boundary before editing a profile."""
    updates = {key: value for key, value in values.items() if value is not None}
    # Click's FloatRange may accept NaN; the policy's own check refuses it.
    for key, value in updates.items():
        try:
            absorption_pruning_from_profile({key: value})
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint=f"--{FIELDS[key]}") from None
    return updates


def _shown(value):
    # repr keeps every digit of the threshold that is stored and hashed.
    return str(value).lower() if isinstance(value, bool) else repr(value)


def _fields(explicit):
    explicit = explicit or {}
    return [
        {
            "key": key,
            "explicit": explicit.get(key),
            "effective": explicit.get(key, getattr(_DEFAULTS, key)),
            "source": "profile" if key in explicit else "built-in default",
        }
        for key in FIELDS
    ]


def _edit(name, yes, dry_run, action, change):
    """Load PROFILE, apply ``change(target)`` and validate/write; ``None`` means no change."""
    try:
        original, document = _catalog_io.catalog_text()
        target = existing_profile(document, name)
        done = change(target)
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    if done is None:
        return 0
    confirm_standard(name, action, yes, dry_run)
    return write(document, original, dry_run, done)


@click.group("absorption-pruning")
def command():
    """Opt PROFILE into experimental absorption pruning (``profiles.NAME.absorption_pruning``).

    Drops final bremsstrahlung-continuum escape pieces whose transmission
    toward the detector is at most the threshold at every node of a photon
    block; with --lines, also final incoherent CXR lines whose escape
    transmission is below it. For the positive continuum source the omitted yield is at most
    threshold times the omitted unattenuated source: a conditional absolute
    bound, never a relative or per-energy one. Off by default (analog scoring).

    Only FP64 GPU BremsLib calls above the workload admission floor prune;
    CPU, FP32, EEDL and small calls score the analog continuum and record why
    in the run provenance. CXR lines prune only with --lines (CuPy only);
    characteristic X-rays, adaptive monitors, reflection selection and grid
    certification are never pruned. Channeling
    profiles are refused: validation fails and nothing is written.

    The record joins case and dataset identity: enabling or editing it gives
    new checkpoints, and earlier results stay under their old identity.

    \b
    Examples:
      pyrite profile numerics absorption-pruning enable thick-w
      pyrite profile numerics absorption-pruning set thick-w --threshold 1e-10
      pyrite profile numerics absorption-pruning set mose2-thick --lines
      pyrite profile numerics absorption-pruning show thick-w
      pyrite profile numerics absorption-pruning reset thick-w
      pyrite profile numerics absorption-pruning disable thick-w
    """


@command.command("show")
@click.argument("name", metavar="PROFILE", shell_complete=_cli_completion.complete_profile)
@output_option
def show_command(name, json_output):
    """Show whether PROFILE prunes, and each field's effective value and source."""
    try:
        _text, document = _catalog_io.catalog_text()
        explicit = _explicit(existing_profile(document, name))
    except (OSError, ValueError, ParseError) as exc:
        if json_output:
            emit_json_result(cli_json.failure(_SCHEMA, {}, str(exc)))
            return 1
        raise CLIError(str(exc)) from None
    fields = _fields(explicit)
    lines = explicit is not None and any(
        row["key"] == "lines" and row["effective"] for row in fields
    )
    payload = {
        "profile": name,
        "enabled": explicit is not None,
        "model": _DEFAULTS.model,
        **({"lines_model": LINE_PRUNING_MODEL} if lines else {}),
        "fields": fields,
    }
    if json_output:
        emit_json_result(cli_json.JsonResult(_SCHEMA, payload))
        return 0
    if explicit is None:
        emit_result(f"[{name} absorption-pruning]  off (analog continuum)")
        emit_result(f"enable with: {_ENABLE.format(name=name)}")
        return 0
    models = f"{_DEFAULTS.model}, {LINE_PRUNING_MODEL}" if lines else _DEFAULTS.model
    emit_result(f"[{name} absorption-pruning]  on  model: {models}")
    emit_settings(
        None, [(row["key"], row["effective"], row["source"]) for row in payload["fields"]]
    )
    return 0


def _common(function):
    function = click.option("--dry-run", is_flag=True, help="Validate and preview; write nothing.")(
        function
    )
    function = click.option(
        "-y", "--yes", is_flag=True, help="Skip the standard-profile confirmation."
    )(function)
    return function


@command.command("enable")
@click.argument("name", metavar="PROFILE", shell_complete=_cli_completion.complete_profile)
@_field_options
@_common
def enable_command(name, yes, dry_run, **values):
    """Turn pruning on for PROFILE, at the qualified threshold unless --threshold is given.

    On a profile that already prunes, a supplied threshold is set as by set.
    """
    updates = _updates(values)

    def change(target):
        explicit = _explicit(target)
        if explicit is not None and not updates:
            emit_result(f"profile {name}: absorption pruning already enabled")
            return None
        _store(target, {**(explicit or {}), **updates})
        return f"enabled absorption pruning for profile {name}"

    return _edit(name, yes, dry_run, "enable absorption pruning on", change)


@command.command("set")
@click.argument("name", metavar="PROFILE", shell_complete=_cli_completion.complete_profile)
@_field_options
@_common
def set_command(name, yes, dry_run, **values):
    """Set fields on a PROFILE that already prunes; unspecified fields are kept."""
    updates = _updates(values)
    if not updates:
        raise click.UsageError(
            "provide at least one of " + ", ".join(f"--{flag}" for flag in FIELDS.values())
        )

    def change(target):
        explicit = _explicit(target)
        if explicit is None:
            raise click.UsageError(
                f"profile {name} does not prune; turn it on with: {_ENABLE.format(name=name)}"
            )
        _store(target, {**explicit, **updates})
        changes = ", ".join(f"{FIELDS[key]}={_shown(value)}" for key, value in updates.items())
        return f"updated absorption pruning for profile {name}: {changes}"

    return _edit(name, yes, dry_run, "set absorption pruning on", change)


@command.command("reset")
@click.argument("name", metavar="PROFILE", shell_complete=_cli_completion.complete_profile)
@click.argument(
    "fields", metavar="[FIELDS]...", nargs=-1, type=click.Choice(tuple(FIELDS.values()))
)
@_common
def reset_command(name, fields, yes, dry_run):
    """Return selected FIELDS, or every field, to the qualified defaults; pruning stays on."""
    keys = {key for key, flag in FIELDS.items() if flag in fields} if fields else set(FIELDS)

    def change(target):
        explicit = _explicit(target)
        if explicit is None:
            raise click.UsageError(
                f"profile {name} does not prune; nothing to reset (turn it off with disable)"
            )
        if not keys & set(explicit):
            emit_result(f"profile {name}: nothing to reset")
            return None
        _store(target, {key: value for key, value in explicit.items() if key not in keys})
        return f"reset absorption pruning fields for profile {name}"

    return _edit(name, yes, dry_run, "reset absorption pruning on", change)


@command.command("disable")
@click.argument("name", metavar="PROFILE", shell_complete=_cli_completion.complete_profile)
@_common
def disable_command(name, yes, dry_run):
    """Turn pruning off for PROFILE (analog continuum); removes the stored fields."""

    def change(target):
        if _KEY not in target:
            emit_result(f"profile {name}: absorption pruning already off")
            return None
        del target[_KEY]
        return f"disabled absorption pruning for profile {name}"

    return _edit(name, yes, dry_run, "disable absorption pruning on", change)
