"""CUDA geometry fusion versus the existing array reference."""

import numpy as np
import pytest

from pyrite._backend import BACKEND, xp
from pyrite.montecarlo.spectrum.cxr._fiber_history import (
    apply_history_tilt,
    polarization_rows,
    roll_vectors,
    tilt_terms,
)
from pyrite.montecarlo.spectrum.cxr._history_geometry_gpu import (
    fused_history_geometry,
    history_geometry_route,
    history_gpu_available,
)


@pytest.mark.parametrize("mode", ["roll", "quadrature", "joint"])
@pytest.mark.parametrize("direction", [[0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])
def test_fused_history_geometry_matches_reference(mode, direction):
    if not history_gpu_available():
        pytest.skip("CUDA geometry experiment")
    phi = xp.linspace(0.0, 1.0, 97, dtype=np.float64)
    c, s = xp.cos(phi), xp.sin(phi)
    n = xp.asarray(direction, dtype=np.float64)
    g = np.array([1.0, -2.0, 3.0])
    matrix = None
    terms = None
    if mode == "quadrature":
        a = 0.13
        matrix = xp.asarray(
            [[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]]
        )
    if mode == "joint":
        tilts = xp.stack((phi * 0.01, phi * -0.02), axis=1)
        terms = tilt_terms(tilts, xp=xp)
    gh = roll_vectors(g, c, s, xp=xp, mosaic=matrix)
    if terms is not None:
        gh = apply_history_tilt(gh, terms, xp=xp)
    expected = (gh, *polarization_rows(n, gh, xp=xp))
    actual = fused_history_geometry(g, c, s, n, mosaic=matrix, terms=terms)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(xp.asnumpy(got), xp.asnumpy(want), rtol=2e-13, atol=2e-13)


def test_fused_geometry_degenerate_fallback():
    if not history_gpu_available():
        pytest.skip("CUDA geometry experiment")
    n = xp.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    c, s = xp.ones(1, dtype=np.float64), xp.zeros(1, dtype=np.float64)
    g = np.array([0.0, 1.0, 0.0])
    gh = roll_vectors(g, c, s, xp=xp)
    expected = (gh, *polarization_rows(n, gh, xp=xp))
    actual = fused_history_geometry(g, c, s, n)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(xp.asnumpy(got), xp.asnumpy(want))


def test_history_geometry_switch_is_backend_qualified(monkeypatch):
    monkeypatch.delenv("PYRITE_HISTORY_GPU_STAGE", raising=False)
    monkeypatch.setenv("PYRITE_FUSED_HISTORY_GEOMETRY", "0")
    assert history_geometry_route() == "reference"
    monkeypatch.setenv("PYRITE_FUSED_HISTORY_GEOMETRY", "1")
    expected = f"{BACKEND.name}-fused-v1" if history_gpu_available() else "reference"
    assert history_geometry_route() == expected
