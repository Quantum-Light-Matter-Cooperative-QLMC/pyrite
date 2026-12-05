"""Bounded parity for the native planar Bloch basis and complex exponential."""

from dataclasses import replace
from unittest.mock import Mock

import numba
import numpy as np
import pytest
from scipy.linalg import expm

from pyrite import _native
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBAR2_2M_EV_ANG2
from pyrite.montecarlo.channeling import DensityMatrixSolver, electronic_kernel, tds_kernel
from pyrite.montecarlo.channeling.bloch import _hamiltonian, transverse_states

ENERGY_EV = 17e6
GAMMA = 1.0 + ENERGY_EV / 510_998.95
# macOS arm64 maxima. Hamiltonians agreed exactly. Resolved energies and
# unresolved doublet centers differed by at most 8 ULP at the spectral radius.
# Individual unresolved levels reached 29 ULP where LAPACK collapsed a
# splitting and its eigenvector residual was ~30 ULP. Eigenvectors are
# compared only in a well-conditioned gauge or as a joint projector.
# Relative Frobenius maxima: orthogonality 6.97e-15, residual 1.90e-15,
# projectors 4.92e-12, aligned vectors 3.48e-12, expm 4.66e-14, half steps 1.09e-15.
HAM_RTOL = 5e-16
EIGENVALUE_ULPS = 12
UNRESOLVED_ULPS = 32
ORTHOGONALITY_RTOL = 1e-14
PROJECTOR_RTOL = 5e-11
PHASE_RTOL = 5e-11
EXPM_RTOL = 5e-13
PROPAGATOR_RTOL = 1e-13


@pytest.fixture(scope="module")
def profile():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
        return planar_profile("silicon", (1, -1, 0), 293.15)


def _solver(profile):
    grid = {"n_cells": 4, "max_order": 8}
    kernel = tds_kernel(profile, ENERGY_EV, **grid) + electronic_kernel(profile, ENERGY_EV, **grid)
    return DensityMatrixSolver(profile, ENERGY_EV, kernel, margin_eV=5.0)


def _error(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype
    norm = np.linalg.norm(want)
    absolute = np.linalg.norm(got - want)
    return float(absolute / norm if norm else absolute)


def _assert_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _bloch_args(profile, orders, kappa):
    return (
        orders,
        np.ascontiguousarray(profile.potential_eV, dtype=np.complex128),
        profile.g_inv_ang,
        HBAR2_2M_EV_ANG2 / GAMMA,
        kappa,
    )


@pytest.mark.parametrize(("order", "flat"), [(8, False), (16, False), (64, False), (16, True)])
def test_bloch_basis(monkeypatch, profile, order, flat):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    if flat:
        # Free transverse motion has genuinely degenerate ±k wave pairs at
        # both symmetry points. Only the joint eigenspace has a unique projector.
        profile = replace(profile, potential_eV=np.zeros_like(profile.potential_eV))
    orders = np.arange(-order, order + 1, dtype=np.int64)
    kappa = profile.g_inv_ang * np.array([0.0, 0.13, 0.5, 0.81])
    h = np.stack([_hamiltonian(profile, GAMMA, k, orders) for k in kappa])
    energies, vectors = np.linalg.eigh(h)
    args = _bloch_args(profile, orders, kappa)
    actual, basis = _native.quantum_bloch_basis(*args, threads=1)
    parallel = _native.quantum_bloch_basis(*args, threads=4)
    _assert_bits(actual, parallel[0])
    _assert_bits(basis, parallel[1])

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    native_h = np.stack([_hamiltonian(profile, GAMMA, k, orders) for k in kappa])
    h_error = _error(native_h, h)
    print(f"Hamiltonian relative L2 error: {h_error:.3e}")
    assert h_error <= HAM_RTOL

    worst = dict(
        ulps=0.0, unresolved=0.0, residual=0.0, orthogonality=0.0, projectors=0.0, phase=0.0
    )
    degenerate = []
    for r, matrix in enumerate(h):
        w, v = energies[r], vectors[r]
        actual_v = basis[r]
        radius = np.max(np.abs(w))
        ulp = np.spacing(radius)
        assert np.all(np.diff(actual[r]) >= 0.0)
        identity = np.eye(len(w), dtype=np.complex128)
        worst["orthogonality"] = max(
            worst["orthogonality"], _error(actual_v.conj().T @ actual_v, identity)
        )
        # Group gaps that are too small for a stable single-vector comparison.
        groups = np.split(np.arange(len(w)), np.flatnonzero(np.diff(w) > 1e-5 * radius) + 1)
        if any(len(group) > 1 for group in groups):
            degenerate.append(r)
        for group in groups:
            a, b = actual_v[:, group], v[:, group]
            worst["projectors"] = max(worst["projectors"], _error(a @ a.conj().T, b @ b.conj().T))
            if len(group) == 1:
                phase = np.vdot(b, a)
                worst["phase"] = max(worst["phase"], _error(a * (phase.conj() / abs(phase)), b))
        # LAPACK collapses some doublets at the symmetry points to roundoff.
        # Compare those centers tightly and allow their split to move within
        # the residual of the LAPACK eigenvectors. Test resolved levels singly.
        resolved = np.split(np.arange(len(w)), np.flatnonzero(np.diff(w) > 4 * ulp) + 1)
        for group in resolved:
            delta = (actual[r, group] - w[group]) / ulp
            worst["ulps"] = max(worst["ulps"], abs(delta.mean()))
            if len(group) > 1:
                worst["unresolved"] = max(worst["unresolved"], np.max(np.abs(delta)))
        residual = np.linalg.norm(matrix @ actual_v - actual_v * actual[r])
        worst["residual"] = max(worst["residual"], residual / np.linalg.norm(matrix))
    print("Bloch", worst)
    assert worst["ulps"] <= EIGENVALUE_ULPS
    assert worst["unresolved"] <= UNRESOLVED_ULPS
    assert worst["residual"] <= ORTHOGONALITY_RTOL
    assert worst["orthogonality"] <= ORTHOGONALITY_RTOL
    assert worst["projectors"] <= PROJECTOR_RTOL
    assert worst["phase"] <= PHASE_RTOL
    if flat:
        assert {0, 2}.issubset(degenerate)

    state = transverse_states(profile, GAMMA, kappa[2], n_plane_waves=order)
    _assert_bits(state.energies_eV, actual[2])
    _assert_bits(state.coefficients, basis[2])


def _matrix(case, n):
    rng = np.random.default_rng(29381 + n)
    if case == "zero":
        return np.zeros((n, n), dtype=np.complex128)
    if case == "nilpotent":
        return np.diag(np.full(n - 1, 20.0 + 2j), 1)
    if case == "ill-conditioned":
        # Nearly defective Jordan block with nonzero entries below the diagonal.
        a = np.eye(n, dtype=np.complex128) * (-3 + 2j)
        a += np.diag(np.full(n - 1, 6.0 + 1j), 1) + np.diag(np.full(n - 1, 1e-12j), -1)
        return a
    raw = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(n)
    if case == "normal":
        return 2j * (raw + raw.conj().T)
    if case == "large":
        return 100j * (raw + raw.conj().T)
    return raw


@pytest.mark.parametrize(
    "case", ["random", "ill-conditioned", "nilpotent", "normal", "zero", "large"]
)
@pytest.mark.parametrize("n", [1, 2, 7, 32, 65, 129])
def test_expm(case, n):
    a = np.ascontiguousarray(_matrix(case, n))
    expected = expm(a)
    actual = _native.quantum_expm(a)
    error = _error(actual, expected)
    print(f"expm {case} n={n}: {error:.3e}")
    assert error <= EXPM_RTOL


@pytest.mark.parametrize("scale", [0.005, 0.05, 0.5, 1.5, 4.0, 40.0])
def test_expm_pade_order_ranges(scale):
    # The rotation generator has norm(A^p)^(1/p) = scale for every p.
    # These points exercise m = 3, 5, 7, 9, 13 and scaled m = 13.
    matrix = np.array([[0.0, -scale], [scale, 0.0]], dtype=np.complex128)
    error = _error(_native.quantum_expm(matrix), expm(matrix))
    print(f"expm Padé scale {scale}: {error:.3e}")
    assert error <= EXPM_RTOL


def test_expm_large_norm_estimator():
    # Sparse rotation blocks are analytically tractable and cross the
    # n >= 400 threshold for estimating the norms of A^8 and A^10.
    n, scale = 400, 9.25
    matrix = np.zeros((n, n), dtype=np.complex128)
    i = np.arange(0, n, 2)
    matrix[i, i + 1], matrix[i + 1, i] = -scale, scale
    error = _error(_native.quantum_expm(matrix), expm(matrix))
    print(f"expm n=400: {error:.3e}")
    assert error <= EXPM_RTOL


def test_expm_triangular_with_tiny_diagonal_gap():
    matrix = np.array([[-10.0, 6.0 + 1j], [0.0, -10.0 + 1e-210j]])
    error = _error(_native.quantum_expm(matrix), expm(matrix))
    print(f"expm triangular tiny gap: {error:.3e}")
    assert error <= EXPM_RTOL


@pytest.mark.parametrize("dz", [0.0, 15.625, 100.0, 250.0, 5000.0])
def test_propagators(monkeypatch, profile, dz):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    solver = _solver(profile)
    assert np.any(solver.basis.subspace) and not solver.basis.subspace.all()
    solver._scale = 1.02
    expected = solver._propagators(dz, solver.hbar_v0)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = solver._propagators(dz, solver.hbar_v0)
    basis = solver.basis
    args = (
        basis.energies,
        basis.vectors,
        basis.subspace,
        solver._loss_toeplitz,
        dz,
        solver.hbar_v0,
        solver._scale,
    )
    serial = _native.quantum_density_propagators(*args, threads=1)
    parallel = _native.quantum_density_propagators(*args, threads=4)
    _assert_bits(actual, parallel)
    _assert_bits(serial, parallel)
    keep = basis.subspace[:, :, None] & basis.subspace[:, None, :]
    assert np.all(actual[~keep] == 0.0)
    error = _error(actual, expected)
    print(f"propagators dz={dz}: {error:.3e}")
    assert error <= PROPAGATOR_RTOL


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_selectors(monkeypatch, profile, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    spies = {}
    for name in ("quantum_bloch_hamiltonian", "quantum_bloch_basis", "quantum_density_propagators"):
        spies[name] = Mock(wraps=getattr(_native, name))
        monkeypatch.setattr(_native, name, spies[name])
    solver = _solver(profile)
    _hamiltonian(profile, GAMMA, solver.kappa[0], solver.orders)
    transverse_states(profile, GAMMA, n_plane_waves=8)
    solver._propagators(15.625, solver.hbar_v0)
    if backend == "rust":
        assert spies["quantum_bloch_basis"].call_count == 2
        spies["quantum_bloch_hamiltonian"].assert_called_once()
        spies["quantum_density_propagators"].assert_called_once()
        for name in ("quantum_bloch_basis", "quantum_density_propagators"):
            assert spies[name].call_args.kwargs == {"threads": numba.get_num_threads()}
    else:
        for spy in spies.values():
            spy.assert_not_called()


@pytest.mark.parametrize(
    "a",
    [
        np.ones((2, 3), dtype=np.complex128),
        np.ones((3, 3), dtype=np.float64),
        np.asfortranarray(np.ones((4, 4), dtype=np.complex128)),
        np.full((2, 2), np.nan, dtype=np.complex128),
    ],
)
def test_invalid_expm(a):
    with pytest.raises(ValueError, match="matrix"):
        _native.quantum_expm(a)
