"""Ferrite diagnostics through the installed CLI entry point."""

from types import SimpleNamespace

import pytest

from pyrite import _native_cpu
from pyrite.cli import command
from tests.helpers.cli import assert_clean_result, invoke


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setenv("PYRITE_MC_BACKEND", "cpu")
    monkeypatch.setattr(
        "pyrite._backend.BACKEND", SimpleNamespace(name="cpu", fallback_reason=None)
    )
    monkeypatch.delenv("PYRITE_FERRITE_BIN_MEAN", raising=False)
    monkeypatch.delenv("PYRITE_FERRITE_RNG", raising=False)
    monkeypatch.delenv("PYRITE_FERRITE_CXR", raising=False)
    monkeypatch.delenv("PYRITE_FERRITE_CXR_RAYON", raising=False)


@pytest.mark.parametrize(
    ("kind", "reason"),
    [
        ("missing", "No module named"),
        ("broken", "missing shared library"),
        ("bad ABI", "found 2"),
        ("stale", "wheel or capability unavailable"),
    ],
)
def test_doctor_reports_optional_fallback(monkeypatch, kind, reason):
    def load(name):
        if kind == "missing":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        if kind == "broken":
            raise OSError("missing shared library")
        return SimpleNamespace(abi_version=lambda: 2 if kind == "bad ABI" else 1)

    monkeypatch.setattr(_native_cpu, "import_module", load)
    result = invoke(command, ["doctor"])
    assert_clean_result(result)
    assert "Selected backend: cpu" in result.stdout
    assert reason in result.stdout
    assert "using NumPy/Numba" in result.stdout


@pytest.mark.parametrize(
    ("rng", "expected"),
    [
        (None, "Philox (default prefer): eligible"),
        ("0", "Philox (PYRITE_FERRITE_RNG='0'): disabled"),
    ],
)
def test_doctor_reports_available_kernels_and_override(monkeypatch, rng, expected):
    native = SimpleNamespace(
        abi_version=lambda: 1,
        philox_flight=object,
        NumpyGenerator=SimpleNamespace(philox=object),
        spectrum_near_far_bins_parallel=object,
    )
    monkeypatch.setattr(_native_cpu, "import_module", lambda _name: native)
    if rng is not None:
        monkeypatch.setenv("PYRITE_FERRITE_RNG", rng)
    result = invoke(command, ["doctor"])
    assert_clean_result(result)
    assert expected in result.stdout
    assert "CXR interpolation (default off): disabled" in result.stdout
    assert "CXR near/far bin means (default prefer): eligible" in result.stdout
    assert "executes no kernels" in result.stdout


def test_doctor_fails_when_forced_kernel_is_unavailable(monkeypatch):
    monkeypatch.setenv("PYRITE_FERRITE_CXR", "1")
    monkeypatch.setattr(
        _native_cpu, "import_module", lambda _name: SimpleNamespace(abi_version=lambda: 1)
    )
    result = invoke(command, ["doctor"])
    assert result.exit_code == 1
    assert "wheel with CXR kernels" in result.stdout
    assert "forced Ferrite route is unavailable" in result.stderr


def test_doctor_help_does_not_probe_ferrite(monkeypatch):
    monkeypatch.setattr(_native_cpu, "import_module", lambda name: pytest.fail(name))
    result = invoke(command, ["doctor", "--help"])
    assert_clean_result(result)
    assert "Report backend and Ferrite kernel availability" in result.stdout


def test_doctor_fails_when_forced_parallel_gather_is_unavailable(monkeypatch):
    monkeypatch.setenv("PYRITE_FERRITE_CXR", "1")
    monkeypatch.setenv("PYRITE_FERRITE_CXR_RAYON", "1")
    native = SimpleNamespace(abi_version=lambda: 1, line_bracket=object, line_gather=object)
    monkeypatch.setattr(_native_cpu, "import_module", lambda _name: native)
    result = invoke(command, ["doctor"])
    assert result.exit_code == 1
    assert "requires a Ferrite wheel with parallel CXR gather" in result.stdout
    assert "forced Ferrite route is unavailable" in result.stderr


@pytest.mark.parametrize(
    ("override", "expected", "exit_code"),
    [
        (None, "(default prefer): using Numba", 0),
        ("0", "(PYRITE_FERRITE_BIN_MEAN='0'): disabled", 0),
        ("1", "requires a wheel with spectrum_near_far_bins_parallel", 1),
    ],
)
def test_doctor_serial_only_bin_means(monkeypatch, override, expected, exit_code):
    native = SimpleNamespace(abi_version=lambda: 1, spectrum_near_far_bins=object)
    monkeypatch.setattr(_native_cpu, "import_module", lambda _name: native)
    if override is not None:
        monkeypatch.setenv("PYRITE_FERRITE_BIN_MEAN", override)
    result = invoke(command, ["doctor"])
    assert result.exit_code == exit_code
    assert expected in next(
        line for line in result.stdout.splitlines() if line.startswith("CXR near/far bin means")
    )
