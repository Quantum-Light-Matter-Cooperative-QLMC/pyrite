"""Qualify the archived Ferrite Hermitian solver through the installed wheel."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import bloch


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_BLOCH_SITE")
    if site is None:
        pytest.importorskip("_pyrite_ferrite")
    module = load_native_cpu(force=True)
    compiled = import_module(module.quantum_hermitian_eigh.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site is not None:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return module


@pytest.fixture(scope="module")
def silicon_bloch():
    profile = planar_profile("silicon", (1, 1, 0), 293.15)
    gamma, _ = bloch.longitudinal_kinematics(40e6)
    states = bloch.transverse_states(profile, gamma, k_inv_ang=1.3089, n_plane_waves=64)
    matrix = bloch._hamiltonian(profile, gamma, states.k_inv_ang, states.orders)
    return matrix, states


def _assert_eigenpairs(native, matrix):
    n = matrix.shape[0]
    values, vectors = native.quantum_hermitian_eigh(matrix)
    values_only = native.quantum_hermitian_eigvalsh(matrix)
    expected, reference = np.linalg.eigh(matrix, UPLO="L")
    expected_only = np.linalg.eigvalsh(matrix, UPLO="L")
    assert values.shape == values_only.shape == (n,)
    assert values.dtype == values_only.dtype == np.float64
    assert vectors.shape == (n, n)
    assert vectors.dtype == np.complex128
    assert np.all(np.diff(values) >= 0)
    assert np.all(np.diff(values_only) >= 0)

    lower = np.tril(matrix, k=-1)
    operator = lower + lower.conj().T + np.diag(matrix.diagonal().real)
    # Backward errors from a dense solve and the Rayleigh products scale
    # with dimension, machine precision and the operator's magnitude.
    tol = 32 * n * np.finfo(np.float64).eps
    scale = np.linalg.norm(operator, ord=np.inf)
    np.testing.assert_allclose(values, expected, rtol=0, atol=tol * scale)
    np.testing.assert_allclose(values_only, expected_only, rtol=0, atol=tol * scale)
    np.testing.assert_allclose(values, values_only, rtol=0, atol=tol * scale)
    assert np.max(np.linalg.norm(operator @ vectors - vectors * values, axis=0)) <= tol * scale
    assert np.linalg.norm(vectors.conj().T @ vectors - np.eye(n), ord=np.inf) <= tol
    return vectors, reference, tol


@pytest.mark.parametrize(("lower", "upper"), [(1, 0), (1, 1), (1, 3), (3 + 4j, -7 + 2j)])
def test_eigensolves_ignore_finite_upper_entries_and_imaginary_diagonal(native, lower, upper):
    matrix = np.array([[5j, upper], [lower, -3j]], dtype=np.complex128)
    _assert_eigenpairs(native, matrix)


def test_eigensolves_preserve_degenerate_subspace(native):
    direction = np.array([1.0, 1j, -1.0, -1j]) / 2
    operator = -2 * np.eye(4) + 5 * np.outer(direction, direction.conj())
    matrix = np.tril(operator) + np.triu(np.full((4, 4), 19 - 7j), k=1) + 3j * np.eye(4)
    vectors, reference, tol = _assert_eigenpairs(native, matrix)
    # The threefold eigenvalue -2 has a gap of 5 to the remaining state.
    # Compare projectors, which are invariant under rotations in that subspace.
    expected = reference[:, :3]
    actual = vectors[:, :3]
    projector_error = actual @ actual.conj().T - expected @ expected.conj().T
    scale = np.linalg.norm(operator, ord=np.inf)
    assert np.linalg.norm(projector_error, ord=2) <= 2 * tol * scale / 5


def test_current_bloch_caller_supplies_full_hermitian_matrix(silicon_bloch):
    matrix, states = silicon_bloch
    assert matrix.shape == (129, 129)
    np.testing.assert_array_equal(matrix, matrix.conj().T)
    np.testing.assert_array_equal(states.energies_eV, np.linalg.eigh(matrix, UPLO="L")[0])


def test_native_eigensolves_match_current_bloch_caller(native, silicon_bloch):
    matrix, _ = silicon_bloch
    _assert_eigenpairs(native, matrix)


def test_empty_eigensolves(native):
    matrix = np.empty((0, 0), dtype=np.complex128)
    values, vectors = native.quantum_hermitian_eigh(matrix)
    assert values.shape == native.quantum_hermitian_eigvalsh(matrix).shape == (0,)
    assert vectors.shape == (0, 0)


@pytest.mark.parametrize("name", ["quantum_hermitian_eigh", "quantum_hermitian_eigvalsh"])
def test_eigensolves_validate_input(native, name):
    solve = getattr(native, name)
    with pytest.raises(ValueError, match="square"):
        solve(np.zeros((2, 3), dtype=np.complex128))
    with pytest.raises(ValueError, match="C-contiguous"):
        solve(np.zeros((2, 2), dtype=np.complex128, order="F"))
    with pytest.raises(ValueError, match="finite"):
        solve(np.array([[0, np.nan], [1, 0]], dtype=np.complex128))
