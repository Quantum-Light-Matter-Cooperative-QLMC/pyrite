"""Fresh CLI and worker-entry startup probe contracts."""

import subprocess

import pytest

from pyrite.devtools import startup_probes


def test_cli_probes_preserve_output_and_capture_separate_traces(monkeypatch, tmp_path):
    calls = []

    def child(command, **kwargs):
        calls.append((command, kwargs))
        stderr = b"import time: example\n" if "importtime" in command else b""
        return subprocess.CompletedProcess(command, 0, b"stable\n", stderr)

    monkeypatch.setattr(startup_probes.subprocess, "run", child)
    monkeypatch.setenv("PYTHON_LAZY_IMPORTS", "all")
    traces = tmp_path / "traces"
    report = startup_probes.benchmark_probes("cli", repeats=2, trace_dir=traces)
    assert report["schema"] == "pyrite.startup-probes.v1"
    assert len(report["probes"]) == 11
    assert len(calls) == 44  # one warmup, two samples, one separate trace per command
    assert all("PYTHON_LAZY_IMPORTS" not in kwargs["env"] for _, kwargs in calls)
    assert all(kwargs["check"] for _, kwargs in calls)
    assert all(len(probe["samples_s"]) == 2 for probe in report["probes"].values())
    assert len(list(traces.glob("*.importtime"))) == 11


def test_worker_probe_environment_is_cpu_single_threaded(monkeypatch):
    def child(command, **kwargs):
        env = kwargs["env"]
        assert env["PYRITE_MC_BACKEND"] == "cpu"
        assert env["OPENBLAS_NUM_THREADS"] == "1"
        assert env["MKL_NUM_THREADS"] == "1"
        assert env["OMP_NUM_THREADS"] == "1"
        assert env["NUMEXPR_NUM_THREADS"] == "1"
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(startup_probes.subprocess, "run", child)
    report = startup_probes.benchmark_probes("worker-startup", repeats=1)
    assert set(report["probes"]) == set(startup_probes._WORKER_COMMANDS)


def test_probe_rejects_output_drift(monkeypatch):
    outputs = iter((b"first", b"second"))

    def child(command, **_kwargs):
        return subprocess.CompletedProcess(command, 0, next(outputs), b"")

    monkeypatch.setattr(startup_probes.subprocess, "run", child)
    with pytest.raises(RuntimeError, match="output changed"):
        startup_probes.benchmark_probes("cli", repeats=1)
