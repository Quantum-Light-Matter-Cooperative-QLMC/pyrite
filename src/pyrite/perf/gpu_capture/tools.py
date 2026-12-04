"""Profiler tool discovery, versions and the ``doctor`` capability report.

Tools are found on ``PATH`` first, then in the standard CUDA and Nsight
install roots, because batch nodes often keep ``/usr/local/cuda/bin`` off
``PATH``. Every check returns a record with ``ok`` and a ``reason``; a missing
tool or a refused counter permission is reported, never treated as success.
Backends are keyed by vendor so ROCm tools (#1626) register a sibling entry.
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass

PERMISSION_MARKER = "ERR_NVGPUCTRPERM"
_SEARCH_ROOTS = (
    "{cuda_home}/bin",
    "/usr/local/cuda/bin",
    "/opt/nvidia/nsight-systems/*/bin",
    "/opt/nvidia/nsight-compute/*",
    "/usr/local/cuda/nsight-systems-*/bin",
    "/usr/local/cuda/nsight-compute-*",
)
_VERSION_RE = re.compile(r"(\d{4}\.\d+(?:\.\d+)*|\d+\.\d+(?:\.\d+)*)")


@dataclass(frozen=True)
class ToolSpec:
    """One external executable a backend may use."""

    name: str
    role: str
    version_args: tuple[str, ...] = ("--version",)
    required: bool = False


NVIDIA_TOOLS = (
    ToolSpec("nsys", "Nsight Systems timeline", required=True),
    ToolSpec("ncu", "Nsight Compute hardware counters", required=True),
    ToolSpec("cuobjdump", "SASS/PTX extraction"),
    ToolSpec("nvdisasm", "SASS line-info disassembly"),
    ToolSpec("nvidia-smi", "driver and device metadata", ("--version",)),
)
AMD_TOOLS = (
    ToolSpec("rocprofv3", "ROCprofiler SDK timeline", required=True),
    ToolSpec("rocprof-compute", "ROCm Compute Profiler hardware counters", required=True),
    ToolSpec("amd-smi", "AMD device metadata and telemetry", ("version",)),
)
BACKENDS = {"nvidia": NVIDIA_TOOLS, "amd": AMD_TOOLS}


def _candidates(name: str) -> list[str]:
    if any(spec.name == name for spec in AMD_TOOLS):
        rocm = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH") or "/opt/rocm"
        return [os.path.join(rocm, "bin", name)]
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    out = []
    for pattern in _SEARCH_ROOTS:
        root = pattern.format(cuda_home=cuda_home)
        out += sorted(glob.glob(os.path.join(root, name)), reverse=True)
    return out


def find_tool(name: str) -> str | None:
    """Absolute path of ``name``: the active environment, PATH, then install roots.

    The environment's own binary wins so ``cuobjdump``/``nvdisasm`` match the
    environment's NVRTC (an older system toolkit cannot read newer cubins).
    """
    import sys

    own = os.path.join(sys.prefix, "bin", name)
    if os.path.isfile(own) and os.access(own, os.X_OK):
        return own
    found = shutil.which(name)
    if found:
        return found
    for candidate in _candidates(name):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _run(argv: list[str], timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)


def tool_version(path: str, args: tuple[str, ...] = ("--version",)) -> str | None:
    """First version-looking token the tool prints, or None."""
    try:
        result = _run([path, *args], timeout=30.0)
    except (OSError, subprocess.SubprocessError):
        return None
    match = _VERSION_RE.search(result.stdout + result.stderr)
    return match.group(1) if match else None


def is_wsl() -> bool:
    """True under WSL, where Nsight Compute counters and nsys CUDA traces are limited."""
    release = platform.uname().release.lower()
    return "microsoft" in release or "wsl" in release


def tool_record(spec: ToolSpec) -> dict:
    """Discovery record of one tool: path, version and why it is unusable."""
    path = find_tool(spec.name)
    if path is None:
        return {
            "name": spec.name,
            "role": spec.role,
            "required": spec.required,
            "ok": False,
            "path": None,
            "version": None,
            "reason": f"{spec.name} not found on PATH or in profiler install roots",
        }
    version = tool_version(path, spec.version_args)
    return {
        "name": spec.name,
        "role": spec.role,
        "required": spec.required,
        "ok": True,
        "path": path,
        "version": version,
        "reason": None if version else "version not reported",
    }


def tool_versions(vendor: str = "nvidia") -> dict[str, dict]:
    """Discovery records of every tool of ``vendor``'s backend."""
    return {spec.name: tool_record(spec) for spec in BACKENDS[vendor]}


def classify_ncu_failure(text: str) -> str | None:
    """Reason an ncu run collected no counters, from its output; None if none seen."""
    if PERMISSION_MARKER in text:
        return (
            f"{PERMISSION_MARKER}: no permission to access GPU performance counters "
            "(set NVreg_RestrictProfilingToAdminUsers=0 or run with admin rights)"
        )
    lowered = text.lower()
    if "no kernels were profiled" in lowered:
        return "ncu profiled no kernels (filter, capture range or launch-skip excluded all)"
    if "failed to find metric" in lowered:
        return "ncu rejected a metric name unsupported on this device"
    if "unknown option" in lowered or "unrecognised option" in lowered:
        return "ncu rejected an option unsupported by this ncu version"
    if "wsl" in lowered and "not supported" in lowered:
        return "ncu reports this operation unsupported under WSL"
    return None


def probe_counters(ncu: str, python: str, timeout: float = 300.0) -> dict:
    """Run ncu on the bundled probe kernel to test counter permission end to end."""
    argv = [
        ncu,
        "--target-processes",
        "all",
        "--profile-from-start",
        "off",
        "--launch-count",
        "1",
        "--metrics",
        "gpu__time_duration.sum",
        "--csv",
        python,
        "-m",
        "pyrite.perf.gpu_capture.probe",
        "--repetitions",
        "1",
    ]
    try:
        result = _run(argv, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "argv": argv, "reason": f"ncu probe did not run: {exc}"}
    text = result.stdout + result.stderr
    reason = classify_ncu_failure(text)
    if reason is None and "gpu__time_duration.sum" not in text:
        reason = f"ncu probe exited {result.returncode} without counter rows"
    return {
        "ok": reason is None and result.returncode == 0,
        "argv": argv,
        "returncode": result.returncode,
        "reason": reason,
    }


def doctor(*, vendor: str = "nvidia", probe: bool = False, python: str | None = None) -> dict:
    """Capability report: tools, platform limits and (optionally) a live counter probe."""
    tools = tool_versions(vendor)
    checks = []
    for record in tools.values():
        checks.append(
            {
                "check": f"tool:{record['name']}",
                "ok": record["ok"],
                "required": record["required"],
                "detail": record["path"] or record["reason"],
            }
        )
    if vendor == "amd":
        checks.extend(_amd_checks(tools, probe, python))
        return _doctor_result(vendor, tools, checks)
    wsl = is_wsl()
    checks.append(
        {
            "check": "platform:wsl",
            "ok": not wsl,
            "required": False,
            "detail": (
                "WSL2: ncu hardware counters and some nsys CUDA traces are unsupported"
                if wsl
                else "native Linux"
            ),
        }
    )
    if probe:
        ncu = tools.get("ncu", {}).get("path")
        if ncu is None:
            result = {"ok": False, "reason": "ncu not found; counter probe skipped"}
        else:
            import sys

            result = probe_counters(ncu, python or sys.executable)
        checks.append(
            {
                "check": "ncu:counter-permission",
                "ok": result["ok"],
                "required": True,
                "detail": result.get("reason") or "counters readable",
            }
        )
    return _doctor_result(vendor, tools, checks)


def _doctor_result(vendor, tools, checks) -> dict:
    return {
        "vendor": vendor,
        "host": platform.node(),
        "ok": all(check["ok"] for check in checks if check["required"]),
        "tools": tools,
        "checks": checks,
    }


def _amd_checks(tools: dict, probe: bool, python: str | None) -> list[dict]:
    from ..._roctx import load_markers, stubbed_components
    from .telemetry import software_metadata

    markers, reason = load_markers()
    stubs = stubbed_components()
    versions = software_metadata("amd")
    checks = [
        dict(
            check="roctx:sdk",
            ok=markers is not None,
            required=True,
            detail=reason or "ROCprofiler SDK marker library available",
        ),
        dict(
            check="rocm:legacy-shim",
            ok=not stubs,
            required=False,
            detail=f"legacy no-op components: {', '.join(stubs)}" if stubs else "no shim reported",
        ),
        dict(
            check="rocm:hip-runtime",
            ok=versions["hip_runtime"] is not None,
            required=True,
            detail=versions["reason"] or f"HIP {versions['hip_runtime']}, CuPy {versions['cupy']}",
        ),
    ]
    if probe:
        ready = all(record["ok"] for record in tools.values() if record["required"]) and all(
            check["ok"] for check in checks if check["required"]
        )
        reason = (
            _probe_amd_counters(python)
            if ready
            else "required tool, runtime or marker support missing"
        )
        checks.append(
            dict(
                check="rocprof-compute:counter-permission",
                ok=reason is None,
                required=True,
                detail=reason or "verified SQ_WAVES for one warmed probe dispatch",
            )
        )
    return checks


def _probe_amd_counters(python: str | None) -> str | None:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .capture import CaptureConfig, run_capture
    from .probe import KERNEL

    config = CaptureConfig(
        benchmark_id="doctor",
        workload=("-m", "pyrite.perf.gpu_capture.probe", "--size", "1024", "--repetitions", "1"),
        vendor="amd",
        rocprof_compute=True,
        launch_count=1,
        kernel_regex=f"^{KERNEL}$",
        extra_metrics=("SQ_WAVES",),
        timeout_seconds=60,
        python=python,
    )
    with TemporaryDirectory(prefix="pyrite-amd-probe-") as directory:
        report = run_capture(config, Path(directory))
        if not report["verification"]["ok"]:
            reasons = report["verification"]["reasons"]
            log = Path(directory) / "logs" / "rocprof-compute.log"
            if log.is_file():
                denied = [
                    line.strip()
                    for line in log.read_text(errors="replace").splitlines()
                    if "permission" in line.lower() or "denied" in line.lower()
                ]
                reasons.extend(denied[:2])
            return "; ".join(reasons)
        metric = report["hardware_metrics"][KERNEL]["metrics"]["amd.rocprof-compute.SQ_WAVES"]
        return metric["reason"] if metric["value"] is None else None
