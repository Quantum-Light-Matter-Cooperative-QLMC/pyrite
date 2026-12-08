"""User configuration CRUD for remote compute destinations."""

import json
from dataclasses import asdict

import click

from ...console.output import confirm_destructive, emit_result, output_option
from ...console.tables import emit_object, emit_table, flatten
from ...remote import targets
from .._deprecations import removed_option


@click.group("target", no_args_is_help=True)
def command():
    """Configure named SSH/SLURM destinations in your user config."""


def _show(value, json_output):
    emit_result(json.dumps(value) if json_output else json.dumps(value, indent=2))


@command.command("list")
@output_option
def list_command(json_output):
    """List configured targets."""
    named = targets.named_targets()
    if json_output:
        _show({name: asdict(value) for name, value in named.items()}, json_output)
        return
    emit_table(
        ("name", "host", "gpu", "partition", "description"),
        [
            (name, value.host, value.gpu_vendor, value.partition, value.description or "")
            for name, value in named.items()
        ],
        empty="no remote targets; add one with: pyrite remote target add NAME",
    )


@command.command("show")
@click.argument("name")
@output_option
def show_command(name, json_output):
    """Show one resolved named target."""
    value = asdict(targets.resolve_target(name))
    if json_output:
        _show(value, json_output)
        return
    emit_object(name, flatten({key: item for key, item in value.items() if key != "name"}))


_HELP = {
    "host": "SSH alias of the SLURM login node.",
    "remote_dir": "Checkout directory on the host (absolute or ~/path).",
    "pixi": "pixi executable on the host (default ~/.pixi/bin/pixi).",
    "gpu_vendor": "auto, nvidia, amd, intel, or none (CPU-only: no GPU gres, runtime-cpu environment).",
    "partition": "SLURM partition.",
    "nodelist": "SLURM node list, or 'any'.",
    "gres": "SLURM gres request, e.g. gpu:1 (default); omitted for gpu_vendor none, which refuses a GPU request.",
    "account": "SLURM account to charge; empty uses the site default.",
    "constraint": "SLURM node features, e.g. 'A100|H200'; empty for none.",
    "max_time": "Site wall-time cap, e.g. 1-00:00:00; replaces UNLIMITED and bounds --chunk-minutes.",
    "qos": "SLURM quality of service, e.g. highp; empty uses the site default.",
    "sbatch_extra": "Extra space-separated sbatch long options, e.g. '--reservation=lab --exclude=node3'; options PyRITE sets (time, output, partition, ...) are rejected.",
    "mail_type": "SLURM email events, e.g. END,FAIL or ALL; empty sends no email. Chunked runs mail once per slice.",
    "mail_user": "Email address or cluster username for SLURM mail; empty uses the submitting user.",
    "host_exec": "Prefix for helper Python on the host (pull, gc, trajectories), e.g. 'srun --time=00:30:00 --mem=8G'; empty runs it on the login node.",
    "nice": "SLURM --nice for chunked and background jobs (default 10000); 0 omits it, e.g. on age-priority queues.",
    "transfer_host": "SSH alias of a data-transfer node that shares remote_dir (e.g. a site DTN); sync uploads and pull/trajectory/performance downloads go there. Empty uses --host.",
    "environment": "pixi environment every job installs (pixi install --locked) and runs in, e.g. svml; empty uses the GPU vendor's (nvidia, amd or intel), or runtime-cpu for gpu_vendor none.",
    "env_transfer": "Environment provisioning: install (default) or pack (offline compute nodes).",
    "gpu_setup": "Site shell script sourced within a GPU allocation before selecting the runtime (absolute or ~/path).",
    "description": "Free-text note shown by list.",
}


def _fields(function):
    for field in reversed(targets._FIELDS):
        function = click.option(f"--{field.replace('_', '-')}", default=None, help=_HELP[field])(
            function
        )
    # #1462: environments moved from uv to pixi; neither old field has an alias.
    function = removed_option("--uv", "--pixi PATH")(function)
    function = removed_option("--extras", "--environment ENV")(function)
    return function


def _save(name, values, edit):
    # Targets of different GPU vendors may share a checkout: each installs its
    # own pixi environment (.pixi/envs/<env>), so neither rebuilds the other's.
    targets.save_target(name, {k: v for k, v in values.items() if v is not None}, edit=edit)
    emit_result(f"saved remote target {name}")


@command.command("add")
@click.argument("name")
@_fields
def add_command(name, **values):
    """Add a target; --host is required. Other fields use built-in defaults."""
    if values["host"] is None:
        raise click.UsageError("target add requires --host HOST")
    _save(name, values, False)


@command.command("edit")
@click.argument("name")
@_fields
def edit_command(name, **values):
    """Update only the supplied fields of an existing target."""
    _save(name, values, True)


@command.command("remove")
@click.argument("name")
@click.option("-y", "--yes", is_flag=True, help="Delete the previewed target.")
def remove_command(name, yes):
    """Preview or remove a target; removing the default clears its selection."""
    targets.resolve_target(name)
    emit_result(f"would remove remote target: {name}")
    if confirm_destructive(yes, "Remove this remote target?"):
        targets.remove_target(name)


@command.command("use")
@click.argument("name")
def use_command(name):
    """Select the default named target."""
    targets.default_target(name)
    emit_result(f"default remote target: {name}")


def _errors(function):
    from functools import wraps

    @wraps(function)
    def invoke(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (ValueError, TypeError) as exc:
            raise click.BadParameter(str(exc)) from exc

    return invoke


for _command in command.commands.values():
    _command.callback = _errors(_command.callback)
