"""Scoped CuPy dispatch for tests that stage device arrays in a CPU session."""

import pytest

from pyrite import _backend
from tests.helpers.backend import cupy_device_backend


@pytest.fixture
def cupy_dispatch(monkeypatch):
    if cupy_device_backend() is None:
        pytest.skip("CUDA/ROCm device required")
    backend = _backend.select_cupy_backend()
    monkeypatch.setattr(_backend, "BACKEND", backend)
    monkeypatch.setattr(_backend, "_GPU", True)
    monkeypatch.setattr(_backend, "xp", backend.xp)
    return backend.xp
