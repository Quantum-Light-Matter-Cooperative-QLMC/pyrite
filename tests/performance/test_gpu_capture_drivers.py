"""CPU-only tests of the nsys/ncu drivers and their output parsers (#1624)."""

import json
import sqlite3
import sys
import types

import pytest

from pyrite.perf.gpu_capture import binaries, launch, ncu, nsys, telemetry, tools
from tests.performance._gpu_capture_fakes import QUERY_METRICS, RAW_CSV, TRACE_SQL


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "capture.sqlite"
    db = sqlite3.connect(path)
    db.executescript(TRACE_SQL)
    db.commit()
    db.close()
    return path


def test_nsys_command_records_only_the_profiler_api_window():
    argv = nsys.nsys_command("nsys", "out/capture", ["python", "w.py"])

    assert "--capture-range=cudaProfilerApi" in argv
    assert "--capture-range-end=stop" in argv
    assert "--trace=cuda,nvtx" in argv
    assert argv[-2:] == ["python", "w.py"]


def test_nsys_command_nvtx_range_and_whole_process():
    nvtx = nsys.nsys_command("nsys", "o", ["p"], capture_range="nvtx", nvtx_capture="brems.x")
    whole = nsys.nsys_command("nsys", "o", ["p"], capture_range="none", osrt=True)

    assert "--nvtx-capture=brems.x" in nvtx
    assert not any(arg.startswith("--capture-range") for arg in whole)
    assert "--trace=cuda,nvtx,osrt" in whole
    with pytest.raises(ValueError, match="NVTX range name"):
        nsys.nsys_command("nsys", "o", ["p"], capture_range="nvtx")


def test_sqlite_summary_attributes_gpu_busy_to_nvtx_ranges(trace):
    summary = nsys.summarize_sqlite(trace, "^brems_")

    fused = summary["kernels"][0]
    assert fused["name"] == "brems_fused"
    assert fused["launches"] == 2
    assert fused["total_ns"] == 600 + 500
    assert fused["geometry"]["grid"] == [64, 1, 1]
    assert fused["geometry"]["registers_per_thread"] == 96
    (rng,) = summary["nvtx"]
    assert rng["name"] == "brems.fused_kernel"
    assert rng["kernel_launches"] == 2
    # Union of [1000, 1600] and [1500, 2000]: overlap is not double counted.
    assert rng["gpu_busy_ns"] == 1000
    assert summary["memcpy"]["d2h"] == {"count": 1, "bytes": 4096, "total_ns": 100}
    assert summary["synchronization"]["stream"]["count"] == 1
    assert summary["cuda_api"][0]["name"] in {"cudaLaunchKernel", "cudaMemcpy"}
    assert summary["verification"]["ok"]
    assert summary["verification"]["launches"] == 2


def test_nsys_device_gaps_merge_overlaps_and_include_copy_and_memset(trace):
    import sqlite3

    with sqlite3.connect(trace) as db:
        db.executescript("""
            ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD deviceId INT DEFAULT 0;
            ALTER TABLE CUPTI_ACTIVITY_KIND_MEMCPY ADD deviceId INT DEFAULT 0;
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (start INT, end INT, deviceId INT);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (1900, 2200, 0), (1200, 2400, 1);
        """)
    windows = nsys.summarize_sqlite(trace)["device_activity_windows"]["devices"]
    assert windows == [
        {"device_id": 0, "window_ns": 4100, "activity_ns": 1350, "gap_ns": 2750},
        {"device_id": 1, "window_ns": 1200, "activity_ns": 1200, "gap_ns": 0},
    ]


def test_sqlite_summary_fails_verification_for_absent_kernel(trace):
    summary = nsys.summarize_sqlite(trace, "^missing_kernel$")

    assert not summary["verification"]["ok"]
    assert "missing_kernel" in summary["verification"]["reason"]


def test_sqlite_summary_reports_missing_tables_with_reason(tmp_path):
    path = tmp_path / "empty.sqlite"
    sqlite3.connect(path).execute("CREATE TABLE StringIds (id INTEGER, value TEXT)")

    summary = nsys.summarize_sqlite(path)

    assert summary["kernels"] == {
        "value": None,
        "reason": "trace has no CUPTI_ACTIVITY_KIND_KERNEL table",
    }
    assert summary["gpu_busy_ns"] is None
    assert not summary["verification"]["ok"]


def test_csv_views_are_written(trace, tmp_path):
    written = nsys.write_csvs(nsys.summarize_sqlite(trace), tmp_path)

    assert sorted(p.name for p in written) == ["kernels.csv", "nvtx.csv"]
    assert "brems_fused" in (tmp_path / "kernels.csv").read_text()


def test_query_metrics_parse_and_selection_withholds_unknown_metrics():
    available = ncu.parse_query_metrics(QUERY_METRICS)

    assert "sm__pipe_fp64_cycles_active" in available
    selected, withheld = ncu.select_metrics(available)
    assert "gpu__time_duration.sum" in selected
    assert "dram__bytes.sum" in withheld
    assert "query-metrics" in withheld["dram__bytes.sum"]
    assert ncu.select_metrics(None) == ([], {})


def test_ncu_command_bounds_launches_and_filters():
    argv = ncu.ncu_command(
        "ncu",
        "out/capture",
        ["python", "w.py"],
        metrics=["gpu__time_duration.sum"],
        kernel_regex="^brems_",
        launch_skip=2,
        launch_count=5,
        nvtx_include=("brems.fused_kernel/",),
    )

    joined = " ".join(argv)
    assert "--profile-from-start off" in joined
    assert "--kernel-name regex:^brems_" in joined
    assert "--launch-skip 2 --launch-count 5" in joined
    assert "--nvtx --nvtx-include brems.fused_kernel/" in joined
    assert "--section SpeedOfLight" in joined
    assert "--metrics gpu__time_duration.sum" in joined
    assert argv[-2:] == ["python", "w.py"]
    with pytest.raises(ValueError, match="launch count"):
        ncu.ncu_command("ncu", "o", ["p"], metrics=[], launch_count=0)


def test_raw_csv_parse_keeps_units_and_thousands():
    launches = ncu.parse_raw_csv("==PROF== noise\n" + RAW_CSV)

    assert len(launches) == 2
    first = launches[0]
    assert first["kernel"] == "brems_fused"
    assert first["grid"] == "(64, 1, 1)"
    assert first["metrics"]["gpu__time_duration.sum"] == {"value": 5120, "unit": "nsecond"}
    assert first["metrics"]["smsp__sass_thread_inst_executed_op_dfma_pred_on.sum"]["value"] == (
        1048576
    )


def test_unavailable_metrics_are_null_with_reason_never_zero():
    launch = ncu.parse_raw_csv(RAW_CSV)[1]
    _, withheld = ncu.select_metrics(ncu.parse_query_metrics(QUERY_METRICS))

    normalized = ncu.normalize_launch(launch, withheld, None)

    metrics = normalized["metrics"]
    assert metrics["nvidia.ncu.gpu__time_duration.sum"]["value"] == 5000
    dram = metrics["nvidia.ncu.dram__bytes.sum"]
    assert dram["value"] is None and "query-metrics" in dram["reason"]
    empty = normalized["section_metrics"][
        "nvidia.ncu.sm__throughput.avg.pct_of_peak_sustained_elapsed"
    ]
    assert empty["value"] is None and empty["reason"] == "empty in ncu output"
    assert all(m["value"] != 0 or m["reason"] is None for m in metrics.values())


def test_permission_failure_is_classified_and_fails_verification():
    reason = tools.classify_ncu_failure("==ERROR== ERR_NVGPUCTRPERM - no permission")

    assert reason.startswith("ERR_NVGPUCTRPERM")
    verification = ncu.verify_launches([], "^brems_", reason)
    assert not verification["ok"] and verification["reason"] == reason
    assert tools.classify_ncu_failure("==WARNING== No kernels were profiled.").startswith(
        "ncu profiled no kernels"
    )
    assert tools.classify_ncu_failure("all good") is None


def test_find_tool_searches_cuda_roots_when_not_on_path(tmp_path, monkeypatch):
    bin_dir = tmp_path / "cuda" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "ncu").write_text("#!/bin/sh\necho 'Version 2025.2.1.0'\n")
    (bin_dir / "ncu").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "cuda"))

    assert tools.find_tool("ncu") == str(bin_dir / "ncu")
    record = tools.tool_record(tools.ToolSpec("ncu", "counters", required=True))
    assert record["ok"] and record["version"] == "2025.2.1.0"


def test_find_tool_prefers_the_active_environment(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    own = tmp_path / "bin" / "cuobjdump"
    own.write_text("#!/bin/sh\n")
    own.chmod(0o755)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))

    assert tools.find_tool("cuobjdump") == str(own)


def test_tool_older_than_nvrtc_gets_a_mismatch_hint(monkeypatch):
    monkeypatch.setattr(binaries, "tool_version", lambda _path: "13.2")

    hint = binaries._mismatch_hint("/usr/local/cuda/bin/cuobjdump", "13.5")

    assert "CUDA 13.2" in hint and "NVRTC 13.5" in hint
    assert binaries._mismatch_hint("/x/cuobjdump", "13.2") == ""
    assert binaries._mismatch_hint(None, "13.5") == ""


def test_doctor_reports_missing_tools_as_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(tools, "_SEARCH_ROOTS", ("{cuda_home}/bin",))

    result = tools.doctor(probe=True)

    assert not result["ok"]
    assert result["vendor"] == "nvidia"
    checks = {c["check"]: c for c in result["checks"]}
    assert not checks["tool:nsys"]["ok"] and "not found" in checks["tool:nsys"]["detail"]
    assert not checks["ncu:counter-permission"]["ok"]


def test_line_info_is_appended_once_and_hook_wraps_cupy_compile(monkeypatch):
    assert launch.with_line_info(("-DX",)) == ("-DX", "--generate-line-info")
    assert launch.with_line_info(("--generate-line-info",)) == ("--generate-line-info",)
    seen = []
    compiler = types.ModuleType("cupy.cuda.compiler")
    compiler._compile_with_cache_cuda = lambda source, options, *a, **k: seen.append(options)
    cuda = types.ModuleType("cupy.cuda")
    cuda.compiler = compiler
    cupy = types.ModuleType("cupy")
    cupy.cuda = cuda
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(sys.modules, "cupy.cuda", cuda)
    monkeypatch.setitem(sys.modules, "cupy.cuda.compiler", compiler)
    record = []

    assert launch.install_line_info_hook(record)
    compiler._compile_with_cache_cuda("src", ("-DPYRITE_RECIPROCAL",))

    assert seen == [("-DPYRITE_RECIPROCAL", "--generate-line-info")]
    assert record == ["-DPYRITE_RECIPROCAL --generate-line-info"]


def test_launcher_runs_script_and_module_as_main(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    script = tmp_path / "work.py"
    script.write_text(
        "import json, sys\n"
        f"json.dump({{'argv': sys.argv[1:], 'name': __name__}}, open({str(out)!r}, 'w'))\n"
    )
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "path", list(sys.path))

    launch.main(["--", str(script), "a", "b"])

    assert json.loads(out.read_text()) == {"argv": ["a", "b"], "name": "__main__"}
    with pytest.raises(SystemExit, match="no workload"):
        launch.run_workload([])


def test_cubin_payload_strips_cupy_cache_prefix_and_extract_reports_missing_tools(
    tmp_path, monkeypatch
):
    elf = b"\x7fELF" + b"\0" * 8 + b"pyrite_capture_probe"
    assert binaries.cubin_payload(b"0" * 32 + elf) == elf
    assert binaries.cubin_payload(b"not a cubin") is None
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "abc.cubin").write_bytes(b"0" * 32 + elf)
    (cache / "abc.cubin.cu").write_text("// source")
    (cache / "other.cubin").write_bytes(b"0" * 32 + b"\x7fELF other")
    monkeypatch.setattr(binaries, "find_tool", lambda name: None)

    index = binaries.extract(cache, tmp_path / "bin", "^pyrite_capture_probe$")

    (entry,) = index["entries"]
    assert entry["cubin"] == "abc.cubin" and entry["source"] == "abc.cubin.cu"
    assert entry["sass"] is None and entry["reasons"]["sass"] == "cuobjdump not found"
    assert (tmp_path / "bin" / "abc.cubin").read_bytes() == elf
    assert binaries.extract(tmp_path / "nope", tmp_path / "b")["reason"].startswith(
        "profiling kernel cache"
    )


def test_nvml_absence_yields_reasons_and_sampler_summary(tmp_path, monkeypatch):
    def missing(_name):
        raise OSError("libnvidia-ml.so.1: cannot open shared object file")

    monkeypatch.setattr(telemetry.ctypes, "CDLL", missing)
    nvml = telemetry.Nvml()
    assert nvml.metadata()["reason"].startswith("NVML unavailable")
    path = tmp_path / "telemetry.ndjson"

    with telemetry.Sampler(path, interval=0.01, nvml=nvml) as sampler:
        pass

    assert sampler.samples >= 1
    summary = telemetry.summarize_samples(path)
    assert summary["samples"] >= 1 and summary["fields"] == {}
    assert summary["reason"].startswith("NVML unavailable")
    assert telemetry.summarize_samples(tmp_path / "none")["reason"] == "telemetry disabled"
    with pytest.raises(ValueError, match="interval"):
        telemetry.Sampler(path, interval=0)


def test_window_summary_keeps_in_window_samples_and_integrates_power(tmp_path):
    path = tmp_path / "telemetry.ndjson"
    rows = [
        {"t": 9.0, "gpu_util_pct": 0, "power_w": 50.0},
        {"t": 10.5, "gpu_util_pct": 80, "power_w": 200.0},
        {"t": 11.5, "gpu_util_pct": 100, "power_w": 300.0},
        {"t": 13.0, "gpu_util_pct": 0, "power_w": 50.0},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    window = telemetry.summarize_window(path, 10.0, 12.0)

    assert window["samples"] == 2 and window["duration_s"] == 2.0
    assert window["fields"]["gpu_util_pct"] == {"min": 80.0, "mean": 90.0, "max": 100.0}
    # 0.5 s held at 200 W, 1 s trapezoid 200->300 W, 0.5 s held at 300 W.
    assert window["energy_j"] == pytest.approx(100.0 + 250.0 + 150.0)
    assert window["reason"] is None
    empty = telemetry.summarize_window(path, 11.6, 12.9)
    assert empty["samples"] == 0 and empty["energy_j"] is None
    assert empty["reason"] == "no samples in window"
    assert telemetry.summarize_window(tmp_path / "none", 0, 1)["reason"] == "telemetry disabled"
    with pytest.raises(ValueError, match="window"):
        telemetry.summarize_window(path, 2.0, 1.0)


def test_nvml_selects_device_by_pci_bus_id(monkeypatch):
    calls = []

    class Lib:
        def nvmlInit_v2(self):
            return 0

        def nvmlDeviceGetHandleByPciBusId_v2(self, bus, _handle):
            calls.append(bus)
            return 0 if bus == b"0000:41:00.0" else 1

        def nvmlDeviceGetHandleByIndex_v2(self, *_args):
            raise AssertionError("index lookup must not run when a bus id is given")

    monkeypatch.setattr(telemetry.ctypes, "CDLL", lambda _name: Lib())
    assert telemetry.Nvml(pci_bus_id="0000:41:00.0").lib is not None
    missing = telemetry.Nvml(pci_bus_id="0000:01:00.0")
    assert missing.lib is None and "0000:01:00.0" in missing.reason
    assert calls == [b"0000:41:00.0", b"0000:01:00.0"]


def test_code_identity_of_a_nested_deployment_uses_its_sync_stamp(tmp_path):
    """A pinned deployment inside the base checkout's repo must not report that HEAD (#1637)."""
    import subprocess

    from pyrite.perf.gpu_capture.capture import code_identity

    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [*git, "-C", str(tmp_path), "commit", "-q", "--allow-empty", "-m", "base"], check=True
    )
    deployment = tmp_path / "deployments" / "0772c57dfea2"
    deployment.mkdir(parents=True)
    (deployment / ".pyrite-sync").write_text(
        "code_digest: abc\ncode_revision: 0772c57dfea2ea46\ncode_dirty: False\n"
    )

    nested = code_identity(deployment)
    base = code_identity(tmp_path)

    assert nested == {
        "revision": "0772c57dfea2ea46",
        "dirty": False,
        "digest": "abc",
        "source": "pyrite-sync",
    }
    assert base["source"] == "git" and base["revision"] != nested["revision"]
