"""Device metadata and an opt-in coarse NVML telemetry sampler.

NVML is reached through ``ctypes`` on the driver's ``libnvidia-ml.so.1``, so
there is no Python dependency; without the library every field is ``null``
with a reason. The sampler runs in the driver process (no CUDA context) on a
background thread at a coarse interval and is off unless requested.
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
import threading
import time
from pathlib import Path

_TEMPERATURE_GPU = 0
_CLOCK_SM = 1
_CLOCK_MEM = 2


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _Memory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class Nvml:
    """Minimal NVML handle on one device; ``lib`` is None when unavailable.

    NVML enumerates physical devices and ignores ``CUDA_VISIBLE_DEVICES``, so
    pass the CUDA device's ``pci_bus_id`` to sample the card a process uses.
    """

    def __init__(self, index: int = 0, pci_bus_id: str | None = None):
        self.lib = None
        self.handle = ctypes.c_void_p()
        self.reason: str | None = None
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
        except OSError as exc:
            self.reason = f"NVML unavailable: {exc}"
            return
        if lib.nvmlInit_v2() != 0:
            self.reason = "nvmlInit failed"
            return
        if pci_bus_id is not None:
            if (
                lib.nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id.encode(), ctypes.byref(self.handle))
                != 0
            ):
                self.reason = f"NVML has no device at PCI bus {pci_bus_id}"
                return
        elif lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)) != 0:
            self.reason = f"NVML has no device {index}"
            return
        self.lib = lib

    def _uint(self, function: str, *args) -> int | None:
        value = ctypes.c_uint()
        if getattr(self.lib, function)(self.handle, *args, ctypes.byref(value)) != 0:
            return None
        return int(value.value)

    def _text(self, function: str, *, device: bool = True) -> str | None:
        buffer = ctypes.create_string_buffer(96)
        args = (self.handle, buffer, 96) if device else (buffer, 96)
        if getattr(self.lib, function)(*args) != 0:
            return None
        return buffer.value.decode(errors="replace")

    def sample(self) -> dict:
        """One coarse device sample; null fields when NVML cannot read them."""
        if self.lib is None:
            return {"reason": self.reason}
        util = _Utilization()
        memory = _Memory()
        util_ok = self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util)) == 0
        memory_ok = self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(memory)) == 0
        power = self._uint("nvmlDeviceGetPowerUsage")
        return {
            "gpu_util_pct": util.gpu if util_ok else None,
            "memory_util_pct": util.memory if util_ok else None,
            "vram_used_mib": memory.used / 2**20 if memory_ok else None,
            "vram_total_mib": memory.total / 2**20 if memory_ok else None,
            "power_w": power / 1000.0 if power is not None else None,
            "temperature_c": self._uint("nvmlDeviceGetTemperature", _TEMPERATURE_GPU),
            "sm_clock_mhz": self._uint("nvmlDeviceGetClockInfo", _CLOCK_SM),
            "memory_clock_mhz": self._uint("nvmlDeviceGetClockInfo", _CLOCK_MEM),
        }

    def metadata(self) -> dict:
        """Static device identity: name, driver, CUDA driver version, clocks."""
        if self.lib is None:
            return {"reason": self.reason}
        cuda = ctypes.c_int()
        cuda_ok = self.lib.nvmlSystemGetCudaDriverVersion_v2(ctypes.byref(cuda)) == 0
        return {
            "name": self._text("nvmlDeviceGetName"),
            "driver_version": self._text("nvmlSystemGetDriverVersion", device=False),
            "cuda_driver_version": (
                f"{cuda.value // 1000}.{cuda.value % 1000 // 10}" if cuda_ok else None
            ),
            "max_sm_clock_mhz": self._uint("nvmlDeviceGetMaxClockInfo", _CLOCK_SM),
            "max_memory_clock_mhz": self._uint("nvmlDeviceGetMaxClockInfo", _CLOCK_MEM),
        }


_AMD_FIELDS = {
    "gpu_util_pct": ("gfx", "%"),
    "memory_util_pct": ("mem", "%"),
    "vram_used_mib": ("vram_used", "MB"),
    "vram_total_mib": ("vram_total", "MB"),
    "power_w": ("power_usage", "W"),
    "temperature_c": ("hotspot_temperature", "C"),
    "sm_clock_mhz": ("gfx_clk", "MHz"),
    "memory_clock_mhz": ("mem_clock", "MHz"),
}


class AmdSmi:
    """Read optional AMD SMI metadata and coarse telemetry without a HIP context."""

    def __init__(self):
        from .tools import find_tool

        self.tool = find_tool("amd-smi")

    def _query(self, *args):
        if self.tool is None:
            return None, "amd-smi not found"
        try:
            result = subprocess.run(
                [self.tool, *args, "--json"], capture_output=True, text=True, timeout=5, check=False
            )
            if result.returncode:
                return None, result.stderr.strip() or f"amd-smi exited {result.returncode}"
            return json.loads(result.stdout), None
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            return None, f"amd-smi: {exc}"

    def metadata(self) -> dict:
        devices, reason = self._query("list")
        return {"devices": devices, "reason": reason}

    def sample(self) -> dict:
        rows, reason = self._query(
            "monitor", "--power-usage", "--temperature", "--gfx", "--mem", "--vram-usage"
        )
        if reason:
            return {"reason": reason}
        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            return {"reason": "amd-smi telemetry needs exactly one visible device"}
        row = rows[0]
        sample = {}
        for field, (key, unit) in _AMD_FIELDS.items():
            entry = row.get(key)
            value = (
                entry.get("value")
                if isinstance(entry, dict) and entry.get("unit") == unit
                else None
            )
            sample[field] = (
                value
                if isinstance(value, int | float)
                and not isinstance(value, bool)
                and math.isfinite(value)
                else None
            )
        missing = [key for key, value in sample.items() if value is None]
        return {
            **sample,
            "reason": f"AMD SMI did not report {', '.join(missing)}" if missing else None,
        }


def software_metadata(vendor: str = "nvidia") -> dict:
    """CuPy and active runtime versions when CuPy imports; nulls otherwise."""
    field = "hip_runtime" if vendor == "amd" else "cuda_runtime"
    try:
        import cupy
    except ImportError as exc:
        return {"cupy": None, field: None, "reason": f"CuPy unavailable: {exc}"}
    try:
        if vendor == "amd" and not cupy.cuda.runtime.is_hip:
            return {"cupy": cupy.__version__, field: None, "reason": "CuPy was built for CUDA"}
        runtime = cupy.cuda.runtime.runtimeGetVersion()
        runtime_text = (
            f"{runtime // 10_000_000}.{runtime // 100_000 % 100}.{runtime % 100_000}"
            if vendor == "amd"
            else f"{runtime // 1000}.{runtime % 1000 // 10}"
        )
    except Exception as exc:  # noqa: BLE001 - no device or driver: record why
        return {"cupy": cupy.__version__, field: None, "reason": str(exc)}
    return {"cupy": cupy.__version__, field: runtime_text, "reason": None}


class Sampler:
    """Background NVML sampler appending NDJSON rows every ``interval`` seconds."""

    def __init__(self, path: Path, interval: float = 1.0, nvml: Nvml | AmdSmi | None = None):
        if interval <= 0:
            raise ValueError("telemetry interval must be greater than zero")
        self.path = Path(path)
        self.interval = interval
        self.nvml = nvml or Nvml()
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-telemetry", daemon=True)

    def _run(self) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            while True:
                row = {"t": time.time(), **self.nvml.sample()}
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                self.samples += 1
                if self._stop.wait(self.interval):
                    return

    def __enter__(self) -> Sampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5 * self.interval + 1)


def _read_samples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _field_stats(rows: list[dict]) -> dict:
    fields: dict[str, list[float]] = {}
    for row in rows:
        for key, value in row.items():
            if key != "t" and isinstance(value, int | float) and not isinstance(value, bool):
                fields.setdefault(key, []).append(float(value))
    return {
        key: {"min": min(values), "mean": sum(values) / len(values), "max": max(values)}
        for key, values in fields.items()
    }


def _reason(rows: list[dict]) -> str | None:
    reasons = {row["reason"] for row in rows if row.get("reason")}
    return "; ".join(sorted(reasons)) or None


def summarize_samples(path: Path) -> dict:
    """Min/mean/max of each numeric telemetry field, or a reason when empty."""
    if not path.is_file():
        return {"samples": 0, "reason": "telemetry disabled"}
    rows = _read_samples(path)
    return {
        "samples": len(rows),
        "fields": _field_stats(rows),
        "reason": _reason(rows) or (None if rows else "no samples recorded"),
    }


def summarize_window(path: Path, start: float, stop: float) -> dict:
    """Summarize samples whose wall-clock ``t`` lies in ``[start, stop]``.

    ``energy_j`` integrates ``power_w`` over the window: trapezoids between
    in-window samples, with the first and last values held to the window
    edges. It is ``None`` when the window holds no power reading. Samples are
    coarse (driver-averaged utilization, sub-interval spikes missed), so the
    window statistics describe sustained device use, not kernel occupancy.
    """
    if stop < start:
        raise ValueError("telemetry window stops before it starts")
    if not path.is_file():
        return {"samples": 0, "duration_s": stop - start, "reason": "telemetry disabled"}
    rows = [row for row in _read_samples(path) if start <= row["t"] <= stop]
    power = [
        (row["t"], float(row["power_w"]))
        for row in rows
        if isinstance(row.get("power_w"), int | float) and not isinstance(row["power_w"], bool)
    ]
    energy = None
    if power:
        energy = power[0][1] * (power[0][0] - start) + power[-1][1] * (stop - power[-1][0])
        for (t0, p0), (t1, p1) in zip(power, power[1:], strict=False):
            energy += 0.5 * (p0 + p1) * (t1 - t0)
    return {
        "samples": len(rows),
        "duration_s": stop - start,
        "fields": _field_stats(rows),
        "energy_j": energy,
        "reason": _reason(rows) or (None if rows else "no samples in window"),
    }
