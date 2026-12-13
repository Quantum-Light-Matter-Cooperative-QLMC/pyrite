"""Sampled device-wide VRAM peak for pilot resource forecasts; no CUDA required."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

HARNESS = Path(__file__).resolve().parents[2] / "checks/geant4_performance/pyrite_bench.py"
NS = runpy.run_path(str(HARNESS))


def test_sampler_keeps_highest_used_and_labels_upper_bound():
    free = iter([900, 400, 700] + [800] * 10_000)
    runtime = SimpleNamespace(memGetInfo=lambda: (next(free), 1000))
    cp = SimpleNamespace(cuda=SimpleNamespace(runtime=runtime))
    sampler = NS["DevicePeakSampler"](cp, interval_s=0.001)
    sampler.sample()
    sampler.sample()
    record = sampler.finish()
    assert record["peak_device_used_bytes"] == 600
    assert record["samples"] >= 4
    assert "upper bound" in record["method"]
    assert not sampler.thread.is_alive()


def test_gpu_telemetry_summarizes_named_windows_on_the_used_device(tmp_path, monkeypatch):
    from pyrite.perf.gpu_capture import telemetry

    seen = {}

    class FakeNvml:
        def __init__(self, index=0, pci_bus_id=None):
            seen["bus"] = pci_bus_id

        def sample(self):
            return {"gpu_util_pct": 90, "power_w": 250.0}

        def metadata(self):
            return {"name": "fake"}

    monkeypatch.setattr(telemetry, "Nvml", FakeNvml)
    device = SimpleNamespace(pci_bus_id="0000:41:00.0")
    cp = SimpleNamespace(
        cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=False), Device=lambda: device)
    )
    gpu = NS["GpuTelemetry"](cp, tmp_path / "out" / "run.gpu.ndjson", 0.005)
    with gpu.window("warm_request"):
        import time

        time.sleep(0.05)
    record = gpu.finish()

    assert seen["bus"] == "0000:41:00.0"
    assert record["path"] == "run.gpu.ndjson" and record["device"] == {"name": "fake"}
    assert record["device_selection"] == "NVML PCI bus 0000:41:00.0"
    warm = record["windows"]["warm_request"]
    assert warm["samples"] >= 1
    assert warm["fields"]["gpu_util_pct"]["mean"] == 90.0
    assert warm["energy_j"] == pytest.approx(250.0 * warm["duration_s"])
    assert not gpu.sampler._thread.is_alive()
