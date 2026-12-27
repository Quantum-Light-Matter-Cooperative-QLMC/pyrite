"""PyRITE Click command-line entry point."""

import os
from collections.abc import Sequence
from pathlib import Path

import click

from .. import __version__
from ..console.output import color_option, run
from ._groups import LazyGroup

_COMMANDS = {
    "run": "pyrite.cli.commands.scan.command",
    "tui": "pyrite.cli.commands.tui.command",
    "app": "pyrite.cli.commands.app.command",
    "checkpoint": "pyrite.cli.commands.checkpoint.command",
    "trajectories": "pyrite.cli.commands.trajectories.command",
    "config": "pyrite.cli.commands.config.command",
    "remote": "pyrite.cli.commands.remote.command",
    "profile": "pyrite.cli.commands.profile.command",
    "physics": "pyrite.cli.commands.calculation.physics_command",
    "numerics": "pyrite.cli.commands.calculation.numerics_command",
    "material": "pyrite.cli.commands.material.command",
    "beam": "pyrite.cli.commands.beam.command",
    "detector": "pyrite.cli.commands.detector.command",
    "filter": "pyrite.cli.commands.filter.command",
    "grating": "pyrite.cli.commands.grating.command",
    "curve": "pyrite.cli.commands.curve.command",
    "target": "pyrite.cli.commands.target.command",
    "tables": "pyrite.cli.commands.tables.command",
    "doctor": "pyrite.cli.commands.doctor.command",
    "cache": "pyrite.cli.commands.cache.command",
}

_COMMAND_HELP = {
    "run": "Run a profile, physical scene or optical disk campaign.",
    "tui": "Configure profiles and run campaigns in a terminal.",
    "app": "Launch or export interactive analysis notebooks.",
    "checkpoint": "Inspect and manipulate local simulation checkpoints.",
    "trajectories": "List, describe, export, and score saved trajectory captures.",
    "config": "Set profile, catalog, workspace, and remote defaults.",
    "remote": "Run and manage MC sweeps on a remote GPU host.",
    "profile": "Manage named catalog campaigns and material membership.",
    "physics": "Manage named physics presets: models, cutoffs and emission.",
    "numerics": "Manage named numerics presets: sampling, mosaic and integration.",
    "material": "Inspect, validate, edit, and blaze individual materials.",
    "beam": "Manage named beams, attachable to profiles by name.",
    "detector": "Manage named detector geometries.",
    "filter": "Manage named reusable downstream filter plates and sequences.",
    "grating": "Inspect and edit named diffraction gratings and their mounts.",
    "curve": "Inspect tabulated instrument curves and their provenance.",
    "target": "Manage named reusable slab and stack targets.",
    "tables": "Inspect generated cross-section tables and external code trees.",
    "doctor": "Report backend and Ferrite kernel availability.",
    "cache": "Inspect and clear compiled CPU/GPU kernel caches.",
}


def _catalog_option(ctx: click.Context, _param: click.Parameter, catalog: Path | None) -> None:
    if catalog is None or ctx.resilient_parsing:
        return
    from ..materials.catalog import MaterialConfigError, load_material_catalog

    try:
        load_material_catalog(catalog)
    except MaterialConfigError as exc:
        raise click.BadParameter(str(exc), param_hint="--catalog") from exc
    previous = os.environ.get("PYRITE_CATALOG")
    os.environ["PYRITE_CATALOG"] = str(catalog.resolve())

    def restore_catalog() -> None:
        if previous is None:
            os.environ.pop("PYRITE_CATALOG", None)
        else:
            os.environ["PYRITE_CATALOG"] = previous

    ctx.call_on_close(restore_catalog)


@click.command(
    cls=LazyGroup,
    lazy_commands=_COMMANDS,
    lazy_help=_COMMAND_HELP,
    no_args_is_help=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.version_option(__version__, prog_name="PyRITE", message="PyRITE %(version)s")
@color_option
@click.option(
    "--catalog",
    type=click.Path(exists=True, path_type=Path),
    is_eager=True,
    callback=_catalog_option,
    expose_value=False,
    help=(
        "Use a complete catalog file or directory for this command; overrides "
        "PYRITE_CATALOG and catalog.path. Edits write there."
    ),
)
def command() -> None:
    """Manage coherent X-ray radiation simulation campaigns.

    Start with a named profile: it defines campaign ranges, workloads, and
    material membership. Then run campaigns, inspect checkpoints, or open analysis
    notebooks.

    Run ``pyrite COMMAND --help`` for command options, units, defaults, and side
    effects. Physical options take a bare number in the unit their help names, or
    an explicit unit string such as ``--distance-mm "5 cm"``. In comma-separated
    lists and start:stop:step ranges, give every number a unit or none:
    ``--thickness "100 um,0.2 mm"``, ``--energy "30 keV:60 keV:10 keV"``.

    \b
    Examples:
      pyrite config setup
      pyrite tui quickstart
      pyrite profile list
      pyrite profile show sub_100keV
      pyrite run sub_100keV -m hopg
      pyrite run sub_100keV --remote --dry-run
      pyrite app analysis launch
    """
    # Browsing and cancelling a draft must not move legacy files. The terminal
    # runner enables output migration only after a confirmed launch.
    if click.get_current_context().invoked_subcommand == "tui":
        return
    # Opt this process into moving legacy ./checkpoints-style outputs under
    # pyrite-output/ the first time a command resolves an output directory.
    from ..console.outputs import enable_legacy_migration

    enable_legacy_migration()
    # Only the CLI may move legacy authored catalog objects; API path lookups
    # remain side-effect-free.
    from ..console.config import enable_legacy_catalog_migration

    enable_legacy_catalog_migration()


def main(argv: Sequence[str] | None = None):
    """Run canonical ``pyrite`` preserving exit-code and stream contracts.

    Before any kernel module loads, unset ``NUMBA_CACHE_DIR``/``CUPY_CACHE_DIR``
    point at PyRITE's managed cache so compiled kernels persist across runs.
    """
    from .._jit_cache import apply_managed_cache_env

    apply_managed_cache_env()
    result = run(command, argv, prog_name="pyrite")
    if isinstance(result, int):
        raise SystemExit(result)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
