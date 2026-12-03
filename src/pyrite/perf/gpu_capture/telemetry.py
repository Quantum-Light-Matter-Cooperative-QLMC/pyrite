"""Device metadata and an opt-in coarse NVML telemetry sampler.

NVML is reached through ``ctypes`` on the driver's ``libnvidia-ml.so.1``, so
there is no Python dependency; without the library every field is ``null``
with a reason. The sampler runs in the driver process (no CUDA context) on a
background thread at a coarse interval and is off unless requested.
"""

from __future__ import annotations

import ctypes
import json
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
    """Minimal NVML handle on one device; ``lib`` is None when unavailable."""

    def __init__(self, index: int = 0):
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
        if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)) != 0:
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


def software_metadata() -> dict:
    """CuPy and CUDA runtime versions when CuPy imports; nulls otherwise."""
    try:
        import cupy
    except ImportError as exc:
        return {"cupy": None, "cuda_runtime": None, "reason": f"CuPy unavailable: {exc}"}
    try:
        runtime = cupy.cuda.runtime.runtimeGetVersion()
        runtime_text = f"{runtime // 1000}.{runtime % 1000 // 10}"
    except Exception as exc:  # noqa: BLE001 - no device or driver: record why
        return {"cupy": cupy.__version__, "cuda_runtime": None, "reason": str(exc)}
    return {"cupy": cupy.__version__, "cuda_runtime": runtime_text, "reason": None}


class Sampler:
    """Background NVML sampler appending NDJSON rows every ``interval`` seconds."""

    def __init__(self, path: Path, interval: float = 1.0, nvml: Nvml | None = None):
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


def summarize_samples(path: Path) -> dict:
    """Min/mean/max of each numeric telemetry field, or a reason when empty."""
    if not path.is_file():
        return {"samples": 0, "reason": "telemetry disabled"}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    fields: dict[str, list[float]] = {}
    reasons = {row["reason"] for row in rows if row.get("reason")}
    for row in rows:
        for key, value in row.items():
            if key != "t" and isinstance(value, int | float):
                fields.setdefault(key, []).append(float(value))
    stats = {
        key: {"min": min(values), "mean": sum(values) / len(values), "max": max(values)}
        for key, values in fields.items()
    }
    return {
        "samples": len(rows),
        "fields": stats,
        "reason": "; ".join(sorted(reasons)) or (None if rows else "no samples recorded"),
    }
