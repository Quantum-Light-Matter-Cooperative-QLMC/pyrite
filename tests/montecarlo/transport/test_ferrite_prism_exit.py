"""Qualify the optional CPU wheel against the current vector prism geometry."""

from importlib import import_module
from importlib.machinery import ExtensionFileLoader

import numpy as np
import pytest

from pyrite.montecarlo.geometry import (
    X_MAX,
    X_MIN,
    Y_MAX,
    Y_MIN,
    Z_MAX,
    Z_MIN,
    _first_prism_exit_numba,
    first_prism_exit,
)

FINITE = (-2.0, 2.0, True, 4.0, 4.0)
OPEN = (-2.0, 2.0, False, 0.0, 0.0)


@pytest.fixture(scope="module")
def native_prism_exit():
    native = pytest.importorskip("_pyrite_ferrite")
    kernel = native.first_prism_exit
    extension = import_module(kernel.__module__)
    assert isinstance(extension.__spec__.loader, ExtensionFileLoader)
    return kernel


def _assert_exact(actual, expected):
    distance, face = actual
    assert distance.dtype == np.dtype(np.float64)
    assert face.dtype == np.dtype(np.int8)
    np.testing.assert_array_equal(distance.view(np.uint64), expected[0].view(np.uint64))
    np.testing.assert_array_equal(face, expected[1])


def test_finite_prism_faces_ties_and_signed_distances(native_prism_exit):
    # Cube centered at the origin. All candidates below are exactly representable.
    cases = [
        ((0, 0, 0), (-1, 0, 0), 2.0, X_MIN),
        ((0, 0, 0), (1, 0, 0), 2.0, X_MAX),
        ((0, 0, 0), (0, -1, 0), 2.0, Y_MIN),
        ((0, 0, 0), (0, 1, 0), 2.0, Y_MAX),
        ((0, 0, 0), (0, 0, -1), 2.0, Z_MIN),
        ((0, 0, 0), (0, 0, 1), 2.0, Z_MAX),
        ((0, 0, 0), (1, -1, 1), 2.0, X_MAX),  # X/Y/Z tie
        ((0, 0, 0), (0, 1, -1), 2.0, Y_MAX),  # Y/Z tie
        ((0, 0, 0), (-1, 0, 1), 2.0, X_MIN),  # X/Z tie
        ((-2, 0, 0), (-1, 0, 0), -0.0, X_MIN),
        ((2, 0, 0), (1, 0, 0), 0.0, X_MAX),
        ((3, 0, 0), (1, 0, 0.5), -1.0, X_MAX),
        ((3, 0, 0), (-1, 0, 0), 5.0, X_MIN),
        ((3, 0, 0), (-0.0, 0, 1), 2.0, Z_MAX),
        ((3, 0, 0), (0, -0.0, 0), np.inf, X_MIN),
    ]
    origins, directions, distances, faces = zip(*cases, strict=True)
    r = np.asarray(origins, dtype=np.float64)
    d = np.asarray(directions, dtype=np.float64)
    expected = (np.asarray(distances), np.asarray(faces, dtype=np.int8))
    _assert_exact(_first_prism_exit_numba(r, d, *FINITE), expected)
    _assert_exact(native_prism_exit(r, d, *FINITE), expected)


def test_open_prism_ignores_transverse_faces(native_prism_exit):
    r = np.array([[9.0, 8.0, 0.0], [9.0, 8.0, 3.0], [9.0, 8.0, -2.0], [9.0, 8.0, 0.0]])
    d = np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [1.0, 1.0, -0.0]])
    expected = (np.array([4.0, -1.0, -0.0, np.inf]), np.array([Z_MAX, Z_MAX, Z_MIN, Z_MIN]))
    _assert_exact(_first_prism_exit_numba(r, d, *OPEN), expected)
    _assert_exact(native_prism_exit(r, d, *OPEN), expected)


@pytest.mark.parametrize("rows", [0, 1, 16384])
@pytest.mark.parametrize("shared_direction", [False, True])
def test_prism_exit_matches_current_cpu_caller(native_prism_exit, rows, shared_direction):
    rng = np.random.default_rng(1748)
    r = rng.uniform(-3.0, 3.0, size=(rows, 3))
    d = rng.normal(size=3 if shared_direction else (rows, 3))
    if shared_direction:
        d /= np.linalg.norm(d)
    else:
        d /= np.linalg.norm(d, axis=1, keepdims=True)
    expected = first_prism_exit(r, d, z_min_ang=-2.0, z_max_ang=2.0, width_ang=4.0, height_ang=4.0)
    packed_d = np.ascontiguousarray(np.broadcast_to(d, r.shape))
    _assert_exact(native_prism_exit(r, packed_d, *FINITE), expected)


def test_prism_exit_rejects_incompatible_input(native_prism_exit):
    r = np.zeros((2, 3))
    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        native_prism_exit(r, np.zeros((2, 4)), *FINITE)
    with pytest.raises(ValueError, match="same number of rows"):
        native_prism_exit(r, r[:1], *FINITE)
    with pytest.raises(ValueError, match="C-contiguous"):
        native_prism_exit(r, np.asfortranarray(r), *FINITE)
    with pytest.raises(TypeError):
        native_prism_exit(r, r.astype(np.float32), *FINITE)
