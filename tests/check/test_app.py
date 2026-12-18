"""Tests for pyrite.check: marimo launch args + the --export figure batch."""

import subprocess
import sys
from pathlib import Path

import pytest

from pyrite.apps import check
from pyrite.cli import command as pyrite_cli
from pyrite.cli.commands import app_validation as check_cli
from pyrite.console.dashboard import format_job_status
from tests.helpers.cli import invoke


def test_validation_default_azimuth_roundtrip(tmp_path):
    settings = tmp_path / "validation_defaults.json"
    settings.write_text('{"tmd_exploratory_azimuth_deg": 0.0}\n', encoding="utf-8")

    check.save_default_azimuth(35.0, settings)

    assert check.load_default_azimuth(settings) == 35.0


@pytest.mark.parametrize("value", [-0.1, 180.1])
def test_validation_default_azimuth_rejects_out_of_range(value, tmp_path):
    with pytest.raises(ValueError, match="between 0 and 180"):
        check.save_default_azimuth(value, tmp_path / "validation_defaults.json")


def test_remote_probe_reports_missing_transport(monkeypatch):
    monkeypatch.setattr(
        check.shutil, "which", lambda command: None if command == "ssh" else command
    )

    available, reason = check.probe_remote_zhai()

    assert not available
    assert "ssh" in reason


def test_remote_probe_checks_configured_host(monkeypatch):
    monkeypatch.setattr(check.shutil, "which", lambda command: command)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(check.subprocess, "run", fake_run)

    assert check.probe_remote_zhai() == (True, "remote GPU available")
    assert calls[0][0][-1] == "true"
    assert "BatchMode=yes" in calls[0][0]


# Real launcher stdout from issue #40's log (`pyrite remote job attach`/`status`/`logs`
# hints trimmed to what the id extraction actually needs).
_ZHAI_JOB_BANNER = (
    "\nJOB 20260816-084051-40a80198 · SUBMITTED\n"
    "  SLURM     1665\n"
    "  Host      remote-host\n"
    "  Workload  Zhai reproduction\n"
    "  Monitor   pyrite remote job attach 20260816-084051-40a80198\n"
    "  Status    pyrite remote job status 20260816-084051-40a80198 -vv\n"
    "  Logs      pyrite remote job logs 20260816-084051-40a80198 --follow\n"
    "  Pull      pyrite remote pull --preset zhai  (after completion)\n"
)


def test_start_remote_zhai_returns_detached_job_id(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0, stdout=_ZHAI_JOB_BANNER, stderr="")

    monkeypatch.setattr(check.subprocess, "run", fake_run)

    jobid = check.start_remote_zhai(ne=11, ne_brem=3, ne_supp=5, tmd_azimuth=35.0, refresh=True)

    assert jobid == "20260816-084051-40a80198"
    # The canonical launch
    # path is `app validation reproduce --remote --detach`.
    assert captured["command"][3:] == [
        "app",
        "validation",
        "reproduce",
        "--remote",
        "--detach",
        "--ne",
        "11",
        "--brem-histories",
        "3",
        "--ne-supp",
        "5",
        "--tmd-azimuth",
        "35.0",
        "--refresh",
    ]


def test_start_remote_zhai_raises_when_banner_is_unparseable(monkeypatch):
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "no job here\n", ""),
    )

    with pytest.raises(RuntimeError, match="did not report a job id"):
        check.start_remote_zhai(ne=11, ne_brem=3, ne_supp=5, tmd_azimuth=35.0)


@pytest.mark.parametrize(
    ("persisted", "expected"),
    [
        ("running zhai reproduction since 2026-07-11", "running"),
        ("done 2026-07-11T12:34:56", "done"),
        ("FAILED (exit 1) 2026-07-11T12:34:56", "failed"),
    ],
)
def test_remote_zhai_status_parses_job_state(monkeypatch, persisted, expected):
    captured = {}
    jobid = "20260711-123456-40a80198"
    # Render through the real status formatter so the parser cannot drift from it.
    report = format_job_status({"JOB": jobid, "STATE": persisted}, 0)

    def fake_run(command, **kwargs):
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0, report + "\n", "")

    monkeypatch.setattr(check.subprocess, "run", fake_run)

    state, output = check.remote_zhai_status(jobid)

    assert state == expected
    assert output == report.rstrip()
    assert captured["command"][3:] == ["remote", "job", "status", jobid]
    # The command must exist in the live CLI, not just match this test.
    result = invoke(pyrite_cli, [*captured["command"][3:], "--help"])
    assert result.exit_code == 0, result.output


def test_pull_remote_zhai_uses_live_remote_pull_path(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0, "pulled 1 cache\n", "")

    monkeypatch.setattr(check.subprocess, "run", fake_run)

    output = check.pull_remote_zhai()

    assert output == "pulled 1 cache"
    # `pyrite remote check --pull` is retired (commit fa3e0aa1); the live
    # path is `pyrite remote pull --preset zhai`.
    assert captured["command"][3:] == ["remote", "pull", "--preset", "zhai"]


def test_pull_remote_zhai_raises_on_failure(monkeypatch):
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 1, "", "no completed zhai cache found\n"
        ),
    )

    with pytest.raises(RuntimeError, match="no completed zhai cache found"):
        check.pull_remote_zhai()


def test_command_uses_run_by_default():
    cmd = check_cli._command()
    assert cmd[1:4] == ["-m", "marimo", "run"]
    assert check_cli.NOTEBOOK in cmd
    assert "--watch" not in cmd
    assert "--port" not in cmd


def test_command_edit_and_watch_flags():
    cmd = check_cli._command(edit=True, watch=True)
    assert "edit" in cmd and "run" not in cmd
    assert "--watch" in cmd


def test_command_tunnel_uses_fixed_marimo_port():
    command = check_cli._command(tunnel=True)
    assert command[3:7] == ["run", "--port", "2718", check_cli.NOTEBOOK]


def test_tunnel_launch_prints_forwarding_instructions_without_running_marimo(monkeypatch, capsys):
    launched = []
    monkeypatch.setattr(
        check_cli.subprocess, "run", lambda *args, **kwargs: launched.append((args, kwargs))
    )

    check_cli._launch(tunnel=True)

    output = capsys.readouterr().out
    assert "ssh -L 2718:127.0.0.1:2718 <your-pi-ssh-host>" in output
    assert "http://127.0.0.1:2718" in output
    assert len(launched) == 1


def test_default_launch_keeps_stdout_unchanged(monkeypatch, capsys):
    monkeypatch.setattr(check_cli.subprocess, "run", lambda *args, **kwargs: None)

    check_cli._launch()

    assert capsys.readouterr().out == ""


def test_tunnel_flag_forwards_to_validation_launch(monkeypatch):
    calls = []
    monkeypatch.setattr(check_cli, "_launch", lambda **kw: calls.append(kw))

    check_cli.main(["--tunnel"])

    assert calls == [{"edit": False, "watch": False, "tunnel": True}]


def test_export_cli_calls_export_all_figures_and_skips_marimo(monkeypatch, tmp_path):
    calls = []

    class _FakeAF:
        @staticmethod
        def export_all_figures(outdir, ne, ne_brem, ne_supp):
            calls.append((outdir, ne, ne_brem, ne_supp))
            return [Path(outdir) / "a.png"]

    monkeypatch.setitem(sys.modules, "pyrite.validation.anchor_figures", _FakeAF())
    monkeypatch.setattr(
        check_cli, "_launch", lambda **kw: pytest.fail("--export must not launch marimo")
    )

    check_cli.main(["--export", "--outdir", str(tmp_path), "--ne", "11"])

    assert calls == [(str(tmp_path), 11, 200, 200)]


def test_export_tunnel_cli_calls_export_all_figures_and_skips_marimo(monkeypatch, tmp_path):
    calls = []

    class _FakeAF:
        @staticmethod
        def export_all_figures(outdir, ne, ne_brem, ne_supp):
            calls.append((outdir, ne, ne_brem, ne_supp))
            return []

    monkeypatch.setitem(sys.modules, "pyrite.validation.anchor_figures", _FakeAF())
    monkeypatch.setattr(
        check_cli, "_launch", lambda **kw: pytest.fail("--export --tunnel must not launch marimo")
    )

    check_cli.main(["--export", "--tunnel", "--outdir", str(tmp_path), "--ne", "11"])

    assert calls == [(str(tmp_path), 11, 200, 200)]


def test_export_cache_miss_is_clean_cli_failure(monkeypatch, tmp_path):
    class _FakeAF:
        @staticmethod
        def export_all_figures(*_args, **_kwargs):
            raise FileNotFoundError(
                "Zhai cache missing; populate it with `pyrite app validation reproduce --remote`"
            )

    monkeypatch.setitem(sys.modules, "pyrite.validation.anchor_figures", _FakeAF())

    result = invoke(check_cli.command, ["--export", "--outdir", str(tmp_path)])

    assert result.exit_code == 1
    assert "Error: Zhai cache missing" in result.output
    assert "pyrite app validation reproduce --remote" in result.output
    assert result.exception is not None


def test_default_cli_launches_marimo_not_export(monkeypatch):
    calls = []
    monkeypatch.setattr(check_cli, "_launch", lambda **kw: calls.append(kw))

    check_cli.main([])

    assert calls == [{"edit": False, "watch": False}]


def test_acp_flag_starts_validation_with_bridge_lifecycle(monkeypatch):
    calls = []
    monkeypatch.setattr(check_cli, "_launch", lambda **kw: calls.append(kw))

    check_cli.main(["--acp"])

    assert calls == [{"edit": False, "watch": False, "acp": True}]


def test_launch_treats_keyboard_interrupt_as_normal_marimo_exit():
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pyrite.cli.commands import app_validation as check; "
                "check.subprocess.run = lambda *args, **kwargs: "
                "(_ for _ in ()).throw(KeyboardInterrupt()); "
                "check._launch()"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_validation_app_initializes_its_default_supplementary_study():
    repo_dir = Path(__file__).resolve().parents[2]

    completed = subprocess.run(
        [sys.executable, check_cli.NOTEBOOK],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_validation_app_centers_the_supplementary_figure():
    repo_dir = Path(__file__).resolve().parents[2]
    source = (repo_dir / check_cli.NOTEBOOK).read_text(encoding="utf-8")

    assert "mo.center(figure)" in source


def test_validation_app_never_falls_back_to_heavy_local_cache_population():
    source = Path(check_cli.NOTEBOOK).read_text(encoding="utf-8")

    assert "falls back locally" not in source.lower()
    assert "af.reproduce_all(" not in source
    assert source.count("cache_only=True") >= 2
    assert "Heavy cache preparation was not started locally" in source
    # The app still points at the preset rather than populating caches itself;
    # --remote is now optional for that command, so only the command is pinned.
    assert "pyrite app validation reproduce" in source


def test_validation_app_declares_evidence_tasks_and_authorities():
    source = (Path(__file__).resolve().parents[2] / check_cli.NOTEBOOK).read_text(encoding="utf-8")

    for task in ("Anchors", "Reproductions", "Supplementary", "Provenance"):
        assert f'"{task}"' in source
    for authority in ("Anchor", "Diagnostic", "Optional oracle", "Provenance"):
        assert authority in source

    task_navigation = source[source.rindex("mo.ui.tabs(") :]
    grouped_surfaces = {
        "Anchors": ("anchors_controls", "anchors_results"),
        "Reproductions": ("reproductions_controls", "reproductions_results"),
        "Supplementary": ("supplementary_controls", "supplementary_results", "remote_controls"),
        "Provenance": ("provenance_findings", "provenance_audit"),
    }
    task_offsets = {
        task: task_navigation.index(f'"{task}": mo.vstack(') for task in grouped_surfaces
    }
    ordered_tasks = list(grouped_surfaces)
    for index, task in enumerate(ordered_tasks):
        start = task_offsets[task]
        stop = task_offsets[ordered_tasks[index + 1]] if index + 1 < len(ordered_tasks) else None
        task_source = task_navigation[start:stop]
        for surface in grouped_surfaces[task]:
            assert surface in task_source


def test_validation_diagnostic_success_requires_interpretation():
    source = (Path(__file__).resolve().parents[2] / check_cli.NOTEBOOK).read_text(encoding="utf-8")

    assert 'authority == "Diagnostic"' in source
    assert 'state = "Completed—interpret"' in source
    assert 'state = "Passed"' in source
    assert 'marker = "✓"' not in source


def test_validation_oracle_distinguishes_missing_dependency_from_failed_comparison():
    source = (Path(__file__).resolve().parents[2] / check_cli.NOTEBOOK).read_text(encoding="utf-8")

    skip_branch = 'authority == "Optional oracle" and "result: skip"'
    assert skip_branch in source
    assert source.index(skip_branch) < source.index('report["returncode"] != 0')
    assert "default pixi environment" in source


def test_validation_force_cpu_pins_backend_env_for_child_checks():
    """Regression for issue #37: stubbing cupy alone is not enough on a
    GPU-equipped dev box whose environment pins PYRITE_MC_BACKEND to an
    accelerator (e.g. this repo's .envrc setting PYRITE_MC_BACKEND=cuda).
    _backend.select_backend honors an explicit (non-"auto") request instead of
    falling back, so the stubbed cupy import raises and every "Force CPU"
    child process crashes regardless of which anchor is selected. The
    subprocess env must pin PYRITE_MC_BACKEND=cpu the same way
    tests/conftest.py does."""
    source = (Path(__file__).resolve().parents[2] / check_cli.NOTEBOOK).read_text(encoding="utf-8")

    assert "import os" in source
    force_cpu_branch = source[source.index("if force_cpu:") :]
    assert 'env = dict(os.environ, PYRITE_MC_BACKEND="cpu")' in force_cpu_branch
    assert "env=env" in source[source.index("subprocess.run(") :]


def test_repository_default_save_names_mutated_setting_and_file():
    source = (Path(__file__).resolve().parents[2] / check_cli.NOTEBOOK).read_text(encoding="utf-8")

    assert "Save user default" in source
    assert "tmd_exploratory_azimuth_deg" in source
    assert "user state directory" in source
