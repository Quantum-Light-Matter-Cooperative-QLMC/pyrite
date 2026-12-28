"""Optional dependency, stream, selection and handoff contracts for pyrite tui."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from pyrite._util import extras
from pyrite.cli import command
from pyrite.cli.commands import tui
from pyrite.console import config, outputs
from tests.helpers.cli import assert_clean_result, invoke
from tests.helpers.user_catalog import copy_full_catalog


def test_help_is_lazy_even_when_textual_is_unavailable():
    probe = """\
import sys
from pyrite.cli import main
for args in (['--help'], ['tui', '-h'], ['profile', 'set', '-h'], ['detector', '-h']):
    try:
        main(args)
    except SystemExit as exc:
        assert exc.code == 0
assert 'textual' not in sys.modules
assert 'pyrite.cli.tui' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert "tui [OPTIONS] [PROFILE]" in result.stdout
    assert "Review the TOML diff" in result.stdout
    assert 'pip install "pyrite-mc[tui]"' in result.stdout


def test_missing_extra_is_actionable(monkeypatch):
    real = extras.find_spec
    monkeypatch.setattr(extras, "find_spec", lambda name: None if name == "textual" else real(name))
    result = invoke(command, ["tui"])
    assert result.exit_code == 1
    assert 'pip install "pyrite-mc[tui]"' in result.stderr
    assert "pixi install -e default" in result.stderr
    assert result.stdout == ""


def _terminal(monkeypatch, *, stdin=True, stdout=True, stderr=True):
    monkeypatch.setattr(
        tui,
        "sys",
        SimpleNamespace(
            stdin=SimpleNamespace(isatty=lambda: stdin),
            stdout=SimpleNamespace(isatty=lambda: stdout),
            stderr=SimpleNamespace(isatty=lambda: stderr),
        ),
    )


@pytest.mark.parametrize("stream", ["stdin", "stdout", "stderr"])
def test_noninteractive_use_rejected_before_any_migration(monkeypatch, stream):
    _terminal(monkeypatch, **{stream: False})
    monkeypatch.setattr(tui, "require_cli_extra", lambda *_a, **_k: None)
    result = invoke(command, ["tui"])
    assert result.exit_code == 2
    assert "interactive terminal" in result.stderr and "pyrite run" in result.stderr
    assert not result.stdout
    assert not config._catalog_migration_enabled
    assert not outputs._migration_enabled


@pytest.mark.parametrize("explicit", [False, True])
def test_selection_and_cancel_in_a_complete_catalog(monkeypatch, tmp_path, explicit):
    pytest.importorskip("textual")
    from pyrite.cli.tui.app import CampaignApp

    _terminal(monkeypatch)
    selected = copy_full_catalog(tmp_path / "catalog")
    monkeypatch.setenv("PYRITE_CATALOG", str(tmp_path / "ignored"))
    monkeypatch.setenv("PYRITE_PROFILE", "trajectory_demo")
    observed = []

    def cancel(app):
        observed.append((app.home.path, app.home.initial))

    monkeypatch.setattr(CampaignApp, "run", cancel)
    args = ["--catalog", str(selected), "tui"]
    result = invoke(command, [*args, "quickstart"] if explicit else args)
    assert_clean_result(result, stdout="")
    assert observed == [(selected, "quickstart" if explicit else "trajectory_demo")]
    assert not outputs._migration_enabled


def test_catalog_override_survives_editor_exit_and_runner_handoff(monkeypatch, tmp_path):
    pytest.importorskip("textual")
    from pyrite import materials
    from pyrite.campaign.configuration_editor import ConfigurationEditor
    from pyrite.cli.tui.app import CampaignApp
    from pyrite.cli.tui.runner import RunPlan
    from pyrite.runs import scan

    _terminal(monkeypatch)
    caller = materials.CATALOG
    selected = copy_full_catalog(tmp_path / "selected catalog")
    profile = selected / "profiles/lab_example.toml"
    profile.write_text((selected / "profiles/quickstart.toml").read_text())
    fallback = str(tmp_path / "ignored")
    monkeypatch.setenv("PYRITE_CATALOG", fallback)
    calls = []

    def confirm(app):
        editor = ConfigurationEditor(app.home.draft, app.home.initial)
        return RunPlan.prepare(editor, workers="0", material="hopg")

    def capture(args):
        assert os.environ["PYRITE_CATALOG"] == str(selected)
        assert "lab_example" in materials.CATALOG.profile_names
        calls.append((args.catalog_profile, args.material, args.workers))

    monkeypatch.setattr(CampaignApp, "run", confirm)
    monkeypatch.setattr(scan, "run", capture)
    result = invoke(command, ["--catalog", str(selected), "tui", "lab_example"])
    assert result.exit_code == 0, result.output
    assert calls == [("lab_example", "hopg", 0)]
    assert os.environ["PYRITE_CATALOG"] == fallback
    assert materials.CATALOG is caller


def test_unrecognized_profile_fails_before_startup(monkeypatch):
    pytest.importorskip("textual")
    _terminal(monkeypatch)
    result = invoke(command, ["tui", "missing_one"])
    assert result.exit_code == 2
    assert "missing_one" in result.stderr and "pyrite profile list" in result.stderr


@pytest.mark.parametrize("mode", ["never", "always"])
def test_scoped_color_and_catalog_policy_on_failed_exit(monkeypatch, mode):
    pytest.importorskip("textual")
    from pyrite.cli import main
    from pyrite.cli.tui.app import CampaignApp

    _terminal(monkeypatch)
    monkeypatch.setattr(config, "_catalog_migration_enabled", True)
    monkeypatch.setenv("NO_COLOR", "old-value")

    def teardown_error(app):
        assert app.no_color is (mode == "never")
        assert os.environ["NO_COLOR"] == "old-value"
        assert not config._catalog_migration_enabled
        app.exit(return_code=1)
        return SimpleNamespace(launch=lambda: pytest.fail("launched after a failed exit"))

    monkeypatch.setattr(CampaignApp, "run", teardown_error)
    with pytest.raises(SystemExit) as stopped:
        main(["--color", mode, "tui"])
    assert stopped.value.code == 1
    assert config._catalog_migration_enabled
    assert os.environ["NO_COLOR"] == "old-value"


@pytest.mark.parametrize("interrupt", [True, False])
def test_launcher_returns_interrupt_or_run_status(monkeypatch, interrupt):
    pytest.importorskip("textual")
    from pyrite.cli import main
    from pyrite.cli.tui.app import CampaignApp

    _terminal(monkeypatch)

    def finish(_app):
        if interrupt:
            raise KeyboardInterrupt
        return SimpleNamespace(launch=lambda: 75)

    monkeypatch.setattr(CampaignApp, "run", finish)
    with pytest.raises(SystemExit) as stopped:
        main(["tui", "quickstart"])
    assert stopped.value.code == (130 if interrupt else 75)
