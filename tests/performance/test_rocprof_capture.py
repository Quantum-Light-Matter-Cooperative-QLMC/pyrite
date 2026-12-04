"""CPU-only contracts for ROCm profiler output and dispatch verification."""

import gzip
from pathlib import Path

import pytest
from click.testing import CliRunner

from pyrite.cli.commands.gpu_capture import capture_command
from pyrite.perf.gpu_capture import capture, rocprof
from pyrite.perf.gpu_capture.telemetry import AmdSmi


def _native_trace(path):
    path.mkdir(exist_ok=True)
    (path / "100_marker_api_trace.csv").write_text(
        "Function,Start_Timestamp,End_Timestamp\ncapture.window,100,200\n"
    )
    (path / "100_kernel_trace.csv").write_text(
        "Kernel_Name,Dispatch_Id,Start_Timestamp,End_Timestamp\n"
        "fp64_band,1,10,20\nfp64_band,2,110,120\nfp64_band,3,130,140\n"
        "fp64_band,4,210,220\n"
    )


def test_timeline_verifies_actual_warmed_dispatch_count(tmp_path):
    _native_trace(tmp_path / "rocprofv3")
    entry = {"status": "ran", "returncode": 0}
    config = {"kernel_regex": "^fp64_band$", "launch_skip": 0, "launch_count": 2}
    result = rocprof.trace_report(tmp_path, entry, config)
    assert result["status"] == "ok" and result["verification"]["matching_launches"] == 2
    assert result["summary"]["kernels"][0]["total_ns"] == 20
    config["launch_count"] = 3
    assert "found 2 matching dispatches" in rocprof.trace_report(tmp_path, entry, config)["reason"]
    (tmp_path / "rocprofv3" / "100_marker_api_trace.csv").unlink()
    assert "no ROCTx capture.window" in rocprof.trace_report(tmp_path, entry, config)["reason"]


def test_counter_replay_is_limited_to_verified_warm_iterations(tmp_path):
    _native_trace(tmp_path / "rocprofv3")
    target = rocprof.counter_target(tmp_path / "rocprofv3", "^fp64_band$", 1, 1)
    assert target == {"kernel": "fp64_band", "dispatches": [3], "iterations": [3]}
    argv = rocprof.counter_command("rocprof-compute", tmp_path, ["python", "work.py"], target)
    assert "--no-roof" in argv
    assert argv[-5:] == ["--kernel-iteration-range", "3", "--", "python", "work.py"]
    csv = tmp_path / "pmc_perf.csv"
    csv.write_text("Kernel_Name,Dispatch_ID,SQ_WAVES\nfp64_band,3,16\n")
    (launch,) = rocprof.read_counters(tmp_path, target, ["SQ_WAVES", "unavailable"])
    assert launch["metrics"]["amd.rocprof-compute.SQ_WAVES"]["value"] == 16
    missing = launch["metrics"]["amd.rocprof-compute.unavailable"]
    assert missing["value"] is None and missing["reason"]
    csv.write_text("Kernel_Name,Dispatch_ID,SQ_WAVES\nfp64_band,1,16\n")
    with pytest.raises(ValueError, match="differ from the warmed trace"):
        rocprof.read_counters(tmp_path, target, ["SQ_WAVES"])


def test_amd_capture_cli_builds_schema_v1_from_both_native_passes(tmp_path, monkeypatch):
    def execute(_driver, argv, _log, _env=None):
        if argv[0] == "rocprofv3":
            _native_trace(Path(argv[argv.index("--output-directory") + 1]))
        elif "--list-available-metrics" not in argv:
            path = Path(argv[argv.index("--output-directory") + 1])
            path.mkdir()
            with gzip.open(path / "results_pmc_perf_0.csv.gz", "wt", encoding="utf-8") as sink:
                sink.write("Kernel_Name,Dispatch_ID,SQ_WAVES\nfp64_band,2,16\nfp64_band,3,20\n")
        return {"argv": argv, "returncode": 0, "seconds": 0, "reason": None}

    monkeypatch.setattr(capture, "find_tool", lambda name: name)
    monkeypatch.setattr(capture, "tool_versions", lambda _vendor: {})
    monkeypatch.setattr(capture._Capture, "execute", execute)
    result = CliRunner().invoke(
        capture_command,
        [
            "probe",
            "--vendor",
            "amd",
            "--rocprof-compute",
            "--kernel",
            "^fp64_band$",
            "--launch-count",
            "2",
            "--metric",
            "SQ_WAVES",
            "--output-dir",
            str(tmp_path),
            "--",
            "probe.py",
        ],
    )
    assert result.exit_code == 0, result.output
    from pyrite.perf.gpu_capture.report import load_report

    report = load_report(tmp_path)
    assert report["vendor"] == "amd" and report["verification"]["ok"]
    metric = report["hardware_metrics"]["fp64_band"]["metrics"]["amd.rocprof-compute.SQ_WAVES"]
    assert metric["value"] == 18 and metric["launches"] == 2


def test_amd_smi_missing_fields_are_not_sampled_as_zero(monkeypatch):
    device = AmdSmi()
    monkeypatch.setattr(
        device,
        "_query",
        lambda *_: (
            [
                {
                    "gfx": {"value": 0, "unit": "%"},
                    "gfx_clk": {"value": 2000, "unit": "MHz"},
                }
            ],
            None,
        ),
    )
    sample = device.sample()
    assert sample["gpu_util_pct"] == 0 and sample["sm_clock_mhz"] == 2000
    assert sample["power_w"] is None and "power_w" in sample["reason"]


def test_amd_capture_requires_kernel_and_uses_vendor_specific_options():
    with pytest.raises(ValueError, match="requires --kernel"):
        capture.CaptureConfig("case", ("check.py",), vendor="amd").validate()
    with pytest.raises(ValueError, match="omit Nsight"):
        capture.CaptureConfig(
            "case", ("check.py",), vendor="amd", kernel_regex="kernel", ncu=True
        ).validate()
    capture.CaptureConfig(
        "case", ("check.py",), vendor="amd", kernel_regex="kernel", rocprof_compute=True
    ).validate()
