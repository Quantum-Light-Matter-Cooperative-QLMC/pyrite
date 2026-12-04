"""End-to-end capture, report, compare and CLI contracts with fake Nsight tools (#1624)."""

import json
import shutil

import pytest
from click.testing import CliRunner

from pyrite.cli.commands import gpu_capture as cli
from pyrite.perf.gpu_capture import capture, report
from tests.performance._gpu_capture_fakes import WORKLOAD, install_fake_tools


@pytest.fixture
def workload(tmp_path):
    path = tmp_path / "work.py"
    path.write_text(WORKLOAD)
    return path


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    return install_fake_tools(tmp_path / "fakebin", monkeypatch)


def _config(script, **overrides):
    values = {
        "benchmark_id": "probe",
        "workload": (str(script),),
        "nsys": True,
        "ncu": True,
        "kernel_regex": "^brems_",
    }
    values.update(overrides)
    return capture.CaptureConfig(**values)


def test_capture_runs_both_passes_and_keeps_native_reports(fakes, workload, tmp_path):
    run = tmp_path / "run"

    result = capture.run_capture(_config(workload, env=(("PYRITE_X", "1"),)), run)

    assert result["schema"] == report.SCHEMA
    assert result["verification"] == {"ok": True, "reasons": []}
    assert (run / "nsys" / "capture.nsys-rep").is_file()
    assert (run / "nsys" / "capture.sqlite").is_file()
    assert (run / "nsys" / "kernels.csv").is_file()
    assert (run / "ncu" / "capture.ncu-rep").is_file()
    assert (run / "ncu" / "raw.csv").is_file()
    manifest = json.loads((run / "manifest.json").read_text())
    nsys_pass = manifest["passes"]["nsys"]
    assert "--capture-range=cudaProfilerApi" in nsys_pass["argv"]
    assert nsys_pass["env_overrides"]["PYRITE_X"] == "1"
    assert manifest["software"]["tools"]["nsys"]["version"].startswith("2025.3.1")
    assert result["kernels"][0]["name"] == "brems_fused"
    assert result["phases"]["nvtx"][0]["gpu_busy_ns"] == 1000
    metrics = result["hardware_metrics"]["brems_fused"]["metrics"]
    duration = metrics["nvidia.ncu.gpu__time_duration.sum"]
    assert duration["value"] == pytest.approx(5060.0) and duration["unit"] == "nsecond"
    dram = metrics["nvidia.ncu.dram__bytes.sum"]
    assert dram["value"] is None and dram["reason"]
    assert result["dispatch"] == {"fused": 3, "fallback": 0}
    assert result["qualification"] == {"bitwise_equal": True}
    assert result["telemetry"]["reason"] == "telemetry disabled"
    assert result["build"] is None
    assert "not speedup evidence" in result["phases"]["note"]


@pytest.mark.parametrize("argv", [("work.py",), ("-m", "work")])
def test_capture_keeps_relative_workload_outputs(fakes, tmp_path, monkeypatch, argv):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "work.py").write_text(
        "import sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_text(Path.cwd().name)\n"
    )

    result = capture.run_capture(
        _config("work.py", workload=(*argv, "output.txt")), tmp_path / "run"
    )

    assert result["verification"]["ok"]
    for pass_name in ("nsys", "ncu"):
        output = tmp_path / "run" / "workload" / pass_name / "output.txt"
        assert output.read_text() == pass_name


def test_capture_fails_when_requested_kernel_never_ran(fakes, workload, tmp_path):
    result = capture.run_capture(_config(workload, kernel_regex="^absent$"), tmp_path / "run")

    assert not result["verification"]["ok"]
    assert any("absent" in reason for reason in result["verification"]["reasons"])


def test_counter_permission_failure_is_reported_not_zero(fakes, workload, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NCU_PERM", "1")

    result = capture.run_capture(_config(workload, nsys=False), tmp_path / "run")

    ncu_pass = result["passes"]["ncu"]
    assert ncu_pass["status"] == "failed"
    assert ncu_pass["reason"].startswith("ERR_NVGPUCTRPERM")
    assert result["hardware_metrics"] == {}
    assert not result["verification"]["ok"]


def test_closed_capture_window_and_missing_tool_are_explained(
    fakes, workload, tmp_path, monkeypatch
):
    monkeypatch.setenv("FAKE_NSYS_NO_REPORT", "1")
    (fakes / "ncu").unlink()
    monkeypatch.setattr("pyrite.perf.gpu_capture.tools._SEARCH_ROOTS", ())

    result = capture.run_capture(_config(workload), tmp_path / "run")

    reasons = " ".join(result["verification"]["reasons"])
    assert "cudaProfilerStart" in reasons
    assert "ncu not found" in reasons
    assert result["passes"]["ncu"]["status"] == "unavailable"


def test_crashing_workload_is_reported_with_its_exit_code(fakes, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NSYS_NO_REPORT", "1")
    crash = tmp_path / "crash.py"
    crash.write_text("raise SystemExit(3)\n")

    result = capture.run_capture(_config(crash), tmp_path / "run")

    assert "workload exited 3" in result["passes"]["nsys"]["reason"]
    assert result["passes"]["ncu"]["status"] == "failed"
    assert not result["verification"]["ok"]


def test_line_info_build_uses_separate_kernel_cache(fakes, workload, tmp_path):
    run = tmp_path / "run"

    result = capture.run_capture(_config(workload, ncu=False, line_info=True), run)

    env = json.loads((run / "manifest.json").read_text())["passes"]["nsys"]["env_overrides"]
    assert env["CUPY_CACHE_DIR"] == str(run / "kernel-cache")
    assert "--line-info" in result["workload"]["child"]
    assert result["build"]["options"] == ["--generate-line-info"]


def test_sass_build_reads_instruction_sass_back_through_ncu(fakes, workload, tmp_path):
    run = tmp_path / "run"

    capture.run_capture(_config(workload, line_info=True, sass=True), run)

    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["passes"]["ncu"]["artifacts"]["source_sass"] == "ncu/source-sass.csv"
    assert (run / "ncu" / "source-sass.csv").stat().st_size > 0
    assert manifest["build"]["binaries"]["reason"].startswith("profiling kernel cache")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"workload": ()}, "workload is required"),
        ({"nsys": False, "ncu": False}, "at least one"),
        ({"sass": True}, "requires --line-info"),
        ({"capture_range": "nvtx"}, "--nvtx-capture"),
        ({"launch_count": 0}, "launch count"),
    ],
)
def test_config_validation(workload, overrides, message):
    with pytest.raises(ValueError, match=message):
        _config(workload, **overrides).validate()


def test_report_rebuild_compare_and_schema_check(fakes, workload, tmp_path):
    base, cand = tmp_path / "base", tmp_path / "cand"
    capture.run_capture(_config(workload), base)
    shutil.copytree(base, cand)
    (cand / "report.json").unlink()

    rebuilt = report.write_report(cand)
    comparison = report.compare_reports(report.load_report(base), rebuilt)

    (kernel,) = [k for k in comparison["kernels"] if k["name"] == "brems_fused"]
    assert kernel["mean_ns_ratio"] == pytest.approx(1.0)
    assert any(m["metric"].startswith("nvidia.ncu.") for m in comparison["metrics"])
    (tmp_path / "bad.json").write_text(json.dumps({"schema": "other"}))
    with pytest.raises(report.ReportError, match=r"not a pyrite\.gpu-capture\.v1"):
        report.load_report(tmp_path / "bad.json")
    with pytest.raises(report.ReportError, match="no manifest"):
        report.build_report(tmp_path)


def test_cli_capture_json_and_exit_codes(fakes, workload, tmp_path):
    runner = CliRunner()
    run = tmp_path / "run"

    ok = runner.invoke(
        cli.capture_command,
        ["probe", "--ncu", "--kernel", "^brems_", "--output-dir", str(run), "-o", "json"]
        + ["--", str(workload)],
    )
    failed = runner.invoke(
        cli.capture_command,
        ["probe", "--kernel", "^absent$", "--output-dir", str(tmp_path / "r2"), "--"]
        + [str(workload)],
    )

    assert ok.exit_code == 0, ok.output
    envelope = json.loads(ok.stdout)
    assert envelope["schema"] == "pyrite.gpu-capture.report" and envelope["ok"]
    assert envelope["payload"]["schema"] == report.SCHEMA
    assert failed.exit_code == 1
    assert "verification: FAILED" in failed.stdout
    shown = runner.invoke(cli.report_command, [str(run / "report.json")])
    compared = runner.invoke(cli.compare_command, [str(run), str(run), "-o", "json"])
    assert shown.exit_code == 0 and "brems_fused" in shown.stdout
    assert json.loads(compared.stdout)["payload"]["schema"] == "pyrite.gpu-capture.v1.compare"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["probe"], "missing WORKLOAD"),
        (["probe", "--sass", "--", "w.py"], "requires --line-info"),
        (["probe", "--dry-run", "--", "w.py"], "--dry-run requires -R/--remote"),
        (["probe", "--time-limit", "5", "--", "w.py"], "--time-limit requires"),
        (["bad name", "--", "w.py"], "letters, digits"),
        (["probe", "--env", "NOEQUALS", "--", "w.py"], "KEY=VALUE"),
    ],
)
def test_cli_usage_errors_exit_2(args, message):
    result = CliRunner().invoke(cli.capture_command, args)

    assert result.exit_code == 2
    assert message in result.output


def test_doctor_json_envelope_and_failure_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr("pyrite.perf.gpu_capture.tools._SEARCH_ROOTS", ())

    result = CliRunner().invoke(cli.doctor_command, ["-o", "json"])

    assert result.exit_code == 1
    envelope = json.loads(result.stdout)
    assert envelope["schema"] == "pyrite.gpu-capture.doctor"
    assert not envelope["ok"]
    assert {error["check"] for error in envelope["errors"]} == {"tool:nsys", "tool:ncu"}


def test_doctor_succeeds_with_tools(fakes):
    result = CliRunner().invoke(cli.doctor_command, [])

    assert result.exit_code == 0, result.output
    assert "nsys version: 2025.3.1" in result.stdout


def test_capture_args_round_trip_through_the_parser(workload):
    options = {
        "nsys": True,
        "ncu": True,
        "capture_range": "cudaProfilerApi",
        "nvtx_capture": None,
        "kernel": "^brems_",
        "launch_skip": 1,
        "launch_count": 4,
        "nvtx_include": ("brems.fused_kernel/",),
        "section": (),
        "metric": ("dram__bytes.sum",),
        "osrt": False,
        "line_info": True,
        "sass": True,
        "telemetry": True,
        "telemetry_interval": 0.5,
        "timeout": 600.0,
        "env": (("PYRITE_X", "a b"),),
    }

    args = cli._capture_args(options, ("-m", "pkg.mod", "--n", "3"))
    context = cli.capture_command.make_context("capture", ["probe", *args])

    params = context.params
    assert params["workload"] == ("-m", "pkg.mod", "--n", "3")
    for key, value in options.items():
        assert params[key] == value, key
