"""Optional terminal configuration and execution front end."""

import os
import sys

import click
from tomlkit.exceptions import ParseError

from pyrite.cli import _catalog_io, _completion
from pyrite.cli._extras import require_cli_extra
from pyrite.console.config import defer_legacy_catalog_migration, resolve
from pyrite.console.output import CLIError, color_enabled


def _open(profile):
    """Textual reads NO_COLOR at construction. Restore it before any runner handoff."""
    from pyrite.cli.tui.app import CampaignApp

    selected = resolve("profile.current", profile)
    initial = None if selected.source == "built-in default" else selected.value
    previous = os.environ.get("NO_COLOR")
    try:
        if color_enabled():
            os.environ.pop("NO_COLOR", None)
        else:
            os.environ["NO_COLOR"] = "1"
        return CampaignApp(_catalog_io.active_catalog_path(), initial)
    finally:
        if previous is None:
            os.environ.pop("NO_COLOR", None)
        else:
            os.environ["NO_COLOR"] = previous


@click.command("tui")
@click.argument("profile", required=False, shell_complete=_completion.complete_profile)
def command(profile):
    """Configure a campaign and launch a local run in an interactive terminal.

    Start on PROFILE, PYRITE_PROFILE or profile.current. With no selection,
    highlight quickstart when available. Browse profiles, beams and detectors.
    Clone bundled objects into the user layer or edit an external catalog in
    place. Review the TOML diff and choose Save to write. Cancel discards edits.

    Run shows the saved profile, materials, output path and equivalent command.
    Confirm to leave the editor and run in the foreground with normal progress
    and checkpoint handling. No simulation starts while browsing.

    Install with `pip install "pyrite-mc[tui]"`. Scripts can use `pyrite profile`,
    `pyrite detector` and `pyrite run` directly.

    \b
    Examples:
      pyrite tui quickstart
      pyrite --catalog ./lab-catalog tui
    """
    require_cli_extra("tui", feature="pyrite tui")
    if not all(stream.isatty() for stream in (sys.stdin, sys.stdout, sys.stderr)):
        raise click.UsageError(
            "pyrite tui needs an interactive terminal on stdin, stdout and stderr. For scripts use "
            "pyrite profile, pyrite detector or pyrite run."
        )

    try:
        with defer_legacy_catalog_migration():
            app = _open(profile)
            plan = app.run()
            if app.return_code or plan is None:
                return app.return_code or 0
            return plan.launch()
    except (OSError, ValueError, ParseError) as exc:
        raise CLIError(str(exc)) from None
    except KeyboardInterrupt:
        return 130
