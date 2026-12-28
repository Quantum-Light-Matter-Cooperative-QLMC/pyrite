import importlib

import pytest

from pyrite import cli


def test_root_help_does_not_import_lazy_commands(monkeypatch, capsys):
    def unexpected_import(name):
        raise AssertionError(f"root help imported {name}")

    monkeypatch.setattr(importlib, "import_module", unexpected_import)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("Usage: pyrite ")
    assert "run" in captured.out
    assert "scan" not in captured.out
    assert captured.err == ""


def test_root_version_preserves_public_text(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert captured.out == f"PyRITE {cli.__version__}\n"
    assert captured.err == ""


def test_root_unknown_command_is_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["not-a-command"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "No such command 'not-a-command'" in captured.err
    assert "Traceback" not in captured.err


def test_root_help_prefers_grouped_checkpoint_commands(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])

    assert exc.value.code == 0
    lines = capsys.readouterr().out.split("Commands:\n", 1)[1].splitlines()
    command_lines = {
        line.split()[0]
        for line in lines
        # Wrapped descriptions continue at a deeper indent.
        if line.startswith("  ")
        and not line.startswith("   ")
        and line.strip()
        and not line.lstrip().startswith("-")
    }
    assert "checkpoint" in command_lines
    assert {"app", "material"}.issubset(command_lines)
    assert command_lines.isdisjoint(
        {
            "slim",
            "rebrem",
            "reline",
            "archive",
            "restore",
            "archives",
            "union",
            "prune",
            "check",
            "check-config",
        }
    )
    assert command_lines == {
        "run",
        "tui",
        "app",
        "checkpoint",
        "config",
        "remote",
        "profile",
        "physics",
        "numerics",
        "material",
        "beam",
        "detector",
        "filter",
        "grating",
        "curve",
        "target",
        # Added by #161: generated cross-section tables and the external code
        # trees they come from.
        "tables",
        # Added by #397: saved trajectory captures.
        "trajectories",
        # Added by #910: compiled-kernel (JIT) caches.
        "cache",
        "doctor",
    }
