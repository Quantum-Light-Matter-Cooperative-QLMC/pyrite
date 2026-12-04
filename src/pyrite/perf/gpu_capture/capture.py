"""Run one workload under Nsight Systems and/or Nsight Compute.

Each requested tool gets its own pass (ncu replays kernels, so it cannot
share a process with nsys). Every pass runs the workload through
:mod:`.launch`, writes a log, and records its argv, environment overrides,
timing and exit status in ``manifest.json``. Native reports are kept;
``report.json`` is then derived by :func:`.report.write_report`.

Layout of a capture directory::

    manifest.json  report.json  telemetry.ndjson
    nsys/capture.nsys-rep  nsys/capture.sqlite  nsys/{kernels,nvtx}.csv
    ncu/capture.ncu-rep  ncu/raw.csv  ncu/query-metrics.txt
    logs/{nsys,ncu,export,import}.log  workload-{nsys,ncu}.json
    kernel-cache/ binaries/            (``line_info`` builds only)
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from . import ncu as ncu_driver
from . import nsys as nsys_driver
from .launch import BUILD_LOG_ENV, WORKLOAD_DIR_ENV
from .report import RECORD_ENV, write_report
from .tools import find_tool, tool_versions


@dataclass(frozen=True)
class CaptureConfig:
    """Options of one capture; serialized into the manifest."""

    benchmark_id: str
    workload: tuple[str, ...]
    nsys: bool = True
    ncu: bool = False
    capture_range: str = "cudaProfilerApi"
    nvtx_capture: str | None = None
    kernel_regex: str | None = None
    launch_skip: int = 0
    launch_count: int = 10
    nvtx_include: tuple[str, ...] = ()
    sections: tuple[str, ...] = ncu_driver.SECTIONS
    extra_metrics: tuple[str, ...] = ()
    osrt: bool = False
    line_info: bool = False
    sass: bool = False
    telemetry: bool = False
    telemetry_interval: float = 1.0
    timeout_seconds: float = 3600.0
    env: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    python: str | None = None
    vendor: str = "nvidia"
    rocprof_compute: bool = False

    def validate(self) -> None:
        """Refuse inconsistent options before anything runs."""
        if not self.workload:
            raise ValueError("a workload is required (-- -m MODULE ... or -- SCRIPT.py ...)")
        if self.launch_count < 1 or self.launch_skip < 0:
            raise ValueError("launch count must be >= 1 and launch skip >= 0")
        if not (self.telemetry_interval > 0 and self.timeout_seconds > 0):
            raise ValueError("telemetry interval and timeout must be greater than zero")
        if self.vendor == "amd":
            self._validate_amd()
            return
        if self.vendor != "nvidia":
            raise ValueError("capture vendor must be nvidia or amd")
        if self.rocprof_compute:
            raise ValueError("--rocprof-compute requires --vendor amd")
        if not (self.nsys or self.ncu):
            raise ValueError("enable at least one of nsys or ncu")
        if self.capture_range not in nsys_driver.CAPTURE_RANGES:
            raise ValueError(
                f"capture range must be one of {', '.join(nsys_driver.CAPTURE_RANGES)}"
            )
        if (self.capture_range == "nvtx") != (self.nvtx_capture is not None):
            raise ValueError("--nvtx-capture is required with, and only with, capture range nvtx")
        if self.ncu and self.capture_range == "nvtx" and not self.nvtx_include:
            raise ValueError("ncu has no nvtx capture range; bound it with --nvtx-include")
        if self.sass and not self.line_info:
            raise ValueError("--sass extracts the profiling build; it requires --line-info")

    def _validate_amd(self) -> None:
        if (
            not self.nsys
            or self.ncu
            or self.nvtx_include
            or self.nvtx_capture
            or self.osrt
            or self.line_info
            or self.sass
            or self.capture_range != "cudaProfilerApi"
            or self.sections != ncu_driver.SECTIONS
        ):
            raise ValueError("--vendor amd uses the ROCTx window; omit Nsight and CUDA options")
        if not self.kernel_regex:
            raise ValueError(
                "--vendor amd requires --kernel to verify dispatches in the ROCTx window"
            )
        try:
            re.compile(self.kernel_regex)
        except re.error as exc:
            raise ValueError(f"invalid --kernel regex: {exc}") from exc
        if self.extra_metrics and not self.rocprof_compute:
            raise ValueError("AMD --metric requires --rocprof-compute")


def _utc() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def code_identity(root: Path | None = None) -> dict:
    """Git revision of the working tree, else the remote sync stamp, else nulls.

    Git counts only when ROOT is its own work-tree top level: a pinned remote
    deployment lives inside the base checkout's repository, whose HEAD is not
    the deployed code, so it falls through to its ``.pyrite-sync`` stamp.
    """
    root = Path(root or Path.cwd())
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        own_tree = top.returncode == 0 and Path(top.stdout.strip()).resolve() == root.resolve()
        if sha.returncode == 0 and own_tree:
            return {
                "revision": sha.stdout.strip(),
                "dirty": bool(dirty.stdout.strip()),
                "source": "git",
            }
    except OSError:
        pass
    stamp = root / ".pyrite-sync"
    if stamp.is_file():
        fields = dict(
            line.split(": ", 1) for line in stamp.read_text().splitlines() if ": " in line
        )
        return {
            "revision": fields.get("code_revision"),
            "dirty": fields.get("code_dirty") == "True",
            "digest": fields.get("code_digest"),
            "source": "pyrite-sync",
        }
    return {"revision": None, "dirty": None, "source": None, "reason": "no git or sync stamp"}


class _Capture:
    def __init__(self, config: CaptureConfig, run_dir: Path):
        self.config = config
        self.run_dir = Path(run_dir).absolute()
        self.python = config.python or sys.executable
        self.manifest: dict = {}

    def child(self) -> list[str]:
        launch = [self.python, "-m", "pyrite.perf.gpu_capture.launch"]
        if self.config.line_info:
            launch.append("--line-info")
        return [*launch, "--", *self.config.workload]

    def env(self, pass_name: str) -> tuple[dict, dict]:
        overrides = dict(self.config.env)
        if self.config.vendor == "amd":
            overrides.setdefault("PYRITE_MC_BACKEND", "rocm")
        workload_dir = self.run_dir / "workload" / pass_name
        workload_dir.mkdir(parents=True, exist_ok=True)
        overrides[WORKLOAD_DIR_ENV] = str(workload_dir)
        overrides[RECORD_ENV] = str(self.run_dir / f"workload-{pass_name}.json")
        if self.config.line_info:
            overrides["CUPY_CACHE_DIR"] = str(self.run_dir / "kernel-cache")
            overrides["CUPY_CACHE_SAVE_CUDA_SOURCE"] = "1"
            overrides[BUILD_LOG_ENV] = str(self.run_dir / f"build-{pass_name}.json")
        return {**os.environ, **overrides}, overrides

    def execute(self, argv: list[str], log: Path, env: dict | None = None) -> dict:
        start = time.monotonic()
        with log.open("w", encoding="utf-8") as handle:
            try:
                result = subprocess.run(
                    argv,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=self.config.timeout_seconds,
                    check=False,
                )
                returncode, reason = result.returncode, None
            except subprocess.TimeoutExpired:
                returncode, reason = None, f"timed out after {self.config.timeout_seconds:g} s"
            except OSError as exc:
                returncode, reason = None, f"could not start: {exc}"
        return {
            "argv": argv,
            "returncode": returncode,
            "seconds": time.monotonic() - start,
            "reason": reason,
        }

    def _missing(self, tool: str) -> dict:
        return {
            "status": "unavailable",
            "reason": f"{tool} not found on PATH or in profiler install roots",
            "artifacts": {},
        }

    def _profiled(self, pass_name: str, argv: list[str]) -> dict:
        env, overrides = self.env(pass_name)
        log = self.run_dir / "logs" / f"{pass_name}.log"
        if self.config.telemetry:
            from .telemetry import AmdSmi, Sampler

            device = AmdSmi() if self.config.vendor == "amd" else None
            with Sampler(self.run_dir / "telemetry.ndjson", self.config.telemetry_interval, device):
                run = self.execute(argv, log, env)
        else:
            run = self.execute(argv, log, env)
        return {
            "status": "ran" if run["returncode"] is not None else "failed",
            "env_overrides": overrides,
            **run,
        }

    def rocprofv3_pass(self) -> dict:
        from .rocprof import trace_command

        executable = find_tool("rocprofv3")
        if executable is None:
            return self._missing("rocprofv3")
        native = self.run_dir / "rocprofv3"
        native.mkdir(exist_ok=True)
        if any(native.iterdir()):
            return {"status": "failed", "reason": "rocprofv3 output directory is not empty"}
        entry = self._profiled("rocprofv3", trace_command(executable, native, self.child()))
        entry["artifacts"] = {
            "log": "logs/rocprofv3.log",
            "native": [str(path.relative_to(self.run_dir)) for path in sorted(native.iterdir())],
        }
        return entry

    def rocprof_compute_pass(self, trace: dict) -> dict:
        from .rocprof import counter_command, counter_target, trace_report

        tool = find_tool("rocprof-compute")
        if tool is None:
            return self._missing("rocprof-compute")
        if trace_report(self.run_dir, trace, asdict(self.config))["status"] != "ok":
            return {"status": "failed", "reason": "counter replay requires a verified ROCm trace"}
        assert self.config.kernel_regex is not None
        try:
            target = counter_target(
                self.run_dir / "rocprofv3",
                self.config.kernel_regex,
                self.config.launch_skip,
                self.config.launch_count,
            )
        except (OSError, TypeError, ValueError) as exc:
            return {"status": "failed", "reason": str(exc)}
        native = self.run_dir / "rocprof-compute"
        if native.exists():
            return {"status": "failed", "reason": "rocprof-compute output directory already exists"}
        query = self.execute(
            [tool, "profile", "--list-available-metrics"], self.run_dir / "logs" / "amd-metrics.log"
        )
        entry = self._profiled(
            "rocprof-compute", counter_command(tool, native, self.child(), target)
        )
        entry.update(
            target=target,
            metric_query=query,
            artifacts={
                "log": "logs/rocprof-compute.log",
                "metric_catalog": "logs/amd-metrics.log",
                "native": [
                    str(path.relative_to(self.run_dir))
                    for path in sorted(native.rglob("*"))
                    if path.is_file()
                ],
            },
        )
        return entry

    def nsys_pass(self) -> dict:
        nsys = find_tool("nsys")
        if nsys is None:
            return self._missing("nsys")
        base = self.run_dir / "nsys" / "capture"
        argv = nsys_driver.nsys_command(
            nsys,
            base,
            self.child(),
            capture_range=self.config.capture_range,
            nvtx_capture=self.config.nvtx_capture,
            osrt=self.config.osrt,
        )
        entry = self._profiled("nsys", argv)
        artifacts = {"log": "logs/nsys.log"}
        report = base.with_suffix(".nsys-rep")
        if report.is_file():
            artifacts["report"] = "nsys/capture.nsys-rep"
            sqlite = base.with_suffix(".sqlite")
            export = self.execute(
                nsys_driver.export_sqlite_command(nsys, report, sqlite),
                self.run_dir / "logs" / "export.log",
            )
            entry["export"] = export
            if export["returncode"] == 0 and sqlite.is_file():
                artifacts["sqlite"] = "nsys/capture.sqlite"
        elif entry["returncode"] not in (0, None):
            entry["reason"] = (
                f"workload exited {entry['returncode']} and nsys wrote no report "
                "(see logs/nsys.log)"
            )
        elif entry["status"] == "ran":
            entry["reason"] = (
                "nsys wrote no report: the capture range never opened "
                "(workload did not call cudaProfilerStart?)"
            )
        entry["artifacts"] = artifacts
        return entry

    def ncu_pass(self) -> dict:
        ncu = find_tool("ncu")
        if ncu is None:
            return self._missing("ncu")
        available, query_reason = ncu_driver.query_metrics(ncu)
        catalog = dict(ncu_driver.METRIC_CATALOG)
        catalog.update({metric: metric for metric in self.config.extra_metrics})
        metrics, withheld = ncu_driver.select_metrics(available, catalog)
        base = self.run_dir / "ncu" / "capture"
        argv = ncu_driver.ncu_command(
            ncu,
            base,
            self.child(),
            metrics=metrics,
            sections=self.config.sections,
            kernel_regex=self.config.kernel_regex,
            launch_skip=self.config.launch_skip,
            launch_count=self.config.launch_count,
            nvtx_include=self.config.nvtx_include,
            capture_range=self.config.capture_range,
        )
        entry = self._profiled("ncu", argv)
        entry.update(
            {
                "requested_metrics": metrics,
                "withheld_metrics": withheld,
                "catalog_metrics": sorted(set(catalog.values())),
                "metric_query_reason": query_reason,
            }
        )
        artifacts = {"log": "logs/ncu.log"}
        report = base.with_suffix(".ncu-rep")
        if report.is_file():
            artifacts["report"] = "ncu/capture.ncu-rep"
            raw = self.run_dir / "ncu" / "raw.csv"
            with raw.open("w", encoding="utf-8") as handle:
                imported = subprocess.run(
                    ncu_driver.import_csv_command(ncu, report),
                    stdout=handle,
                    stderr=subprocess.PIPE,
                    text=True,
                    check=False,
                )
            entry["import_returncode"] = imported.returncode
            if imported.returncode == 0:
                artifacts["csv"] = "ncu/raw.csv"
            if self.config.sass:
                artifacts.update(self._source_sass(ncu, report, entry))
        entry["artifacts"] = artifacts
        return entry

    def _source_sass(self, ncu: str, report: Path, entry: dict) -> dict:
        """Per-instruction SASS of the profiled kernels, read back by ncu itself."""
        path = self.run_dir / "ncu" / "source-sass.csv"
        with path.open("w", encoding="utf-8") as handle:
            result = subprocess.run(
                ncu_driver.import_source_command(ncu, report),
                stdout=handle,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
        entry["source_import_returncode"] = result.returncode
        return {"source_sass": "ncu/source-sass.csv"} if result.returncode == 0 else {}

    def build(self) -> dict | None:
        if not self.config.line_info:
            return None
        logs = {}
        for pass_name in ("nsys", "ncu"):
            path = self.run_dir / f"build-{pass_name}.json"
            if path.is_file():
                logs[pass_name] = json.loads(path.read_text(encoding="utf-8"))
        build = {
            "options": ["--generate-line-info"],
            "cache_dir": "kernel-cache",
            "passes": logs,
            "reason": None if logs else "workload wrote no build log (CuPy hook not reached)",
        }
        if self.config.sass:
            from .binaries import extract

            nvrtc = next((log.get("nvrtc_version") for log in logs.values()), None)
            build["binaries"] = extract(
                self.run_dir / "kernel-cache",
                self.run_dir / "binaries",
                self.config.kernel_regex,
                nvrtc_version=nvrtc,
            )
        return build

    def run(self) -> dict:
        amd = self.config.vendor == "amd"
        for sub in ("logs",) if amd else ("logs", "nsys", "ncu"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        from .telemetry import AmdSmi, Nvml, software_metadata

        device = AmdSmi() if amd else Nvml()

        self.manifest = {
            "benchmark_id": self.config.benchmark_id,
            "vendor": self.config.vendor,
            "started": _utc(),
            "host": {"name": platform.node(), "platform": platform.platform()},
            "code": code_identity(),
            "hardware": device.metadata(),
            "software": {
                "python": platform.python_version(),
                **(software_metadata("amd") if amd else software_metadata()),
                "tools": {
                    name: {"path": r["path"], "version": r["version"], "reason": r["reason"]}
                    for name, r in tool_versions(self.config.vendor).items()
                },
            },
            "config": {k: v for k, v in asdict(self.config).items() if k != "workload"},
            "workload": {"argv": list(self.config.workload), "child": self.child()},
            "workload_records": (
                ["workload-rocprofv3.json"] if amd else ["workload-nsys.json", "workload-ncu.json"]
            ),
            "passes": {},
        }
        passes = self.manifest["passes"]
        if amd:
            passes["rocprofv3"] = self.rocprofv3_pass()
            if self.config.rocprof_compute:
                passes["rocprof-compute"] = self.rocprof_compute_pass(passes["rocprofv3"])
        else:
            passes["nsys"] = self.nsys_pass() if self.config.nsys else {"status": "skipped"}
            passes["ncu"] = self.ncu_pass() if self.config.ncu else {"status": "skipped"}
        self.manifest["build"] = self.build()
        self.manifest["finished"] = _utc()
        path = self.run_dir / "manifest.json"
        path.write_text(json.dumps(self.manifest, indent=2, default=str) + "\n", encoding="utf-8")
        return write_report(self.run_dir)


def run_capture(config: CaptureConfig, run_dir: Path) -> dict:
    """Run every requested pass into ``run_dir`` and return its report."""
    config.validate()
    return _Capture(config, run_dir).run()
