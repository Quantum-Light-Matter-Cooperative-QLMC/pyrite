"""Bounded parity for the native general Hermitian eigensolver and axial routing."""

from unittest.mock import Mock

import numba
import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.channeling.axial import axial_profile
from pyrite.materials.crystal import HBAR2_2M_EV_ANG2
from pyrite.montecarlo.channeling import longitudinal_kinematics
from pyrite.montecarlo.channeling.axial_bloch import _axial_energies, axial_states
from pyrite.montecarlo.channeling.axial_emission import axial_line_catalog

ENERGY_EV = 3.5e6  # si-fibre/A production case
#: Production axial window (AxialFibreNumerics.max_order = 9): n = 19^2 = 361.
PRODUCTION_ORDER = 9
PRODUCTION_N = (2 * PRODUCTION_ORDER + 1) ** 2
#: Production axial catalog window (axial_line_catalog default): n = 25^2 = 625.
CATALOG_ORDER = 12
CATALOG_N = (2 * CATALOG_ORDER + 1) ** 2

# Bounded parity, not bit-exact: eigenvalues within a few ULP of the spectral
# radius, eigenvectors up to phase, degenerate subspaces by their projectors.
# Measured maxima on this platform: eigenvalues 20 ULP and unresolved doublets
# 16 ULP (n=361 axial; 31 ULP at n=841 in the scratch benchmark), projectors
# 1.3e-10, aligned vectors 8.8e-11, wavefunction densities 6.4e-10. The bounds
# below carry margin over those.
EIGENVALUE_ULPS = 40
UNRESOLVED_ULPS = 48
ORTHOGONALITY_RTOL = 1e-14
PROJECTOR_RTOL = 1e-9
PHASE_RTOL = 5e-10
DENSITY_RTOL = 5e-9
# The values-only solve skips the Rayleigh-quotient refinement, so its
# eigenvalues carry more roundoff than hermitian_eigh's: measured maxima on
# this platform are 650 ULP (random n=625) and 523 ULP (axial n=625) of the
# spectral radius. The bound below carries margin over those.
EIGVALSH_ULPS = 1024


def _error(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype
    norm = np.linalg.norm(want)
    absolute = np.linalg.norm(got - want)
    return float(absolute / norm if norm else absolute)


def _assert_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _random_hermitian(n, seed):
    rng = np.random.default_rng(seed)
    a = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(n)
    return np.ascontiguousarray(a + a.conj().T)


def _axial_hamiltonian(profile, gamma, k_inv_ang, max_order):
    """The NumPy Hamiltonian `axial_states` builds, for the reference solve."""
    if isinstance(max_order, int):
        mx = my = max_order
    else:
        mx, my = (int(v) for v in max_order)
    om, on = np.meshgrid(np.arange(-mx, mx + 1), np.arange(-my, my + 1), indexing="ij")
    orders = np.stack([om.ravel(), on.ravel()], 1)
    gx, gy = profile.g_inv_ang
    kx = k_inv_ang[0] + orders[:, 0] * gx
    ky = k_inv_ang[1] + orders[:, 1] * gy
    pm, pn = profile.max_order
    dm = orders[:, None, 0] - orders[None, :, 0]
    dn = orders[:, None, 1] - orders[None, :, 1]
    inside = (np.abs(dm) <= pm) & (np.abs(dn) <= pn)
    u = np.where(
        inside, profile.potential_eV[np.clip(dm + pm, 0, 2 * pm), np.clip(dn + pn, 0, 2 * pn)], 0.0
    )
    return u + np.diag(HBAR2_2M_EV_ANG2 / gamma * (kx**2 + ky**2))


def _compare_eigh(matrix, energies, vectors):
    """Bounded-parity comparison of one native solve against `np.linalg.eigh`."""
    w, v = np.linalg.eigh(matrix)
    n = len(w)
    radius = np.max(np.abs(w))
    ulp = np.spacing(radius)
    assert np.all(np.diff(energies) >= 0.0)
    identity = np.eye(n, dtype=np.complex128)
    orthogonality = _error(vectors.conj().T @ vectors, identity)
    residual = np.linalg.norm(matrix @ vectors - vectors * energies) / np.linalg.norm(matrix)
    # Group gaps that are too small for a stable single-vector comparison.
    groups = np.split(np.arange(n), np.flatnonzero(np.diff(w) > 1e-5 * radius) + 1)
    projectors = 0.0
    phase = 0.0
    for group in groups:
        a, b = vectors[:, group], v[:, group]
        projectors = max(projectors, _error(a @ a.conj().T, b @ b.conj().T))
        if len(group) == 1:
            overlap = np.vdot(b, a)
            phase = max(phase, _error(a * (overlap.conj() / abs(overlap)), b))
    # LAPACK collapses some doublets at symmetry points to roundoff; compare
    # resolved level groups by their mean and unresolved ones singly.
    resolved = np.split(np.arange(n), np.flatnonzero(np.diff(w) > 4 * ulp) + 1)
    ulps = 0.0
    unresolved = 0.0
    for group in resolved:
        delta = (energies[group] - w[group]) / ulp
        ulps = max(ulps, abs(delta.mean()))
        if len(group) > 1:
            unresolved = max(unresolved, np.max(np.abs(delta)))
    return dict(
        ulps=ulps,
        unresolved=unresolved,
        orthogonality=orthogonality,
        residual=residual,
        projectors=projectors,
        phase=phase,
    )


@pytest.mark.parametrize("n", [1, 2, 7, 32, 65, 129, 192, 193, 289, 361])
def test_random_hermitian(n):
    h = _random_hermitian(n, 9172 + n)
    serial = _native.quantum_hermitian_eigh(h, threads=1)
    parallel = _native.quantum_hermitian_eigh(h, threads=4)
    _assert_bits(serial[0], parallel[0])
    _assert_bits(serial[1], parallel[1])
    worst = _compare_eigh(h, *serial)
    print(f"random n={n}: {worst}")
    assert worst["ulps"] <= EIGENVALUE_ULPS
    assert worst["unresolved"] <= UNRESOLVED_ULPS
    assert worst["orthogonality"] <= ORTHOGONALITY_RTOL
    assert worst["residual"] <= ORTHOGONALITY_RTOL
    assert worst["projectors"] <= PROJECTOR_RTOL
    assert worst["phase"] <= PHASE_RTOL


@pytest.fixture(scope="module")
def profile():
    return axial_profile("silicon", (0, 0, 1))


@pytest.mark.parametrize(
    ("max_order", "k_frac"),
    [(8, (0.0, 0.0)), (9, (0.0, 0.0)), (9, (0.13, 0.5)), (10, (0.31, 0.81))],
)
def test_axial_production_sizes(profile, max_order, k_frac):
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    gx, gy = profile.g_inv_ang
    k = (k_frac[0] * gx, k_frac[1] * gy)
    h = np.ascontiguousarray(_axial_hamiltonian(profile, gamma, k, max_order))
    assert h.shape == ((2 * max_order + 1) ** 2,) * 2
    serial = _native.quantum_hermitian_eigh(h, threads=1)
    parallel = _native.quantum_hermitian_eigh(h, threads=4)
    _assert_bits(serial[0], parallel[0])
    _assert_bits(serial[1], parallel[1])
    worst = _compare_eigh(h, *serial)
    print(f"axial m={max_order} k={k_frac}: {worst}")
    assert worst["ulps"] <= EIGENVALUE_ULPS
    assert worst["unresolved"] <= UNRESOLVED_ULPS
    assert worst["orthogonality"] <= ORTHOGONALITY_RTOL
    assert worst["residual"] <= ORTHOGONALITY_RTOL
    assert worst["projectors"] <= PROJECTOR_RTOL
    assert worst["phase"] <= PHASE_RTOL


def test_degenerate_flat_potential_k0(profile):
    # Zero potential at k = 0: kinetic-only bands with exact (m, n) ->
    # (-m, -n) degeneracies; only the joint projector is unique.
    from dataclasses import replace

    flat = replace(profile, potential_eV=np.zeros_like(profile.potential_eV))
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    h = np.ascontiguousarray(_axial_hamiltonian(flat, gamma, (0.0, 0.0), PRODUCTION_ORDER))
    assert h.shape == (PRODUCTION_N, PRODUCTION_N)
    energies, vectors = _native.quantum_hermitian_eigh(h)
    w, v = np.linalg.eigh(h)
    radius = np.max(np.abs(w))
    groups = np.split(np.arange(PRODUCTION_N), np.flatnonzero(np.diff(w) > 1e-5 * radius) + 1)
    assert any(len(group) > 1 for group in groups)
    worst = 0.0
    for group in groups:
        a, b = vectors[:, group], v[:, group]
        worst = max(worst, _error(a @ a.conj().T, b @ b.conj().T))
    ulp = np.spacing(radius)
    ulps = float(np.max(np.abs(energies - w)) / ulp)
    print(f"flat k=0: projectors={worst:.3e} ulps={ulps:.1f}")
    assert worst <= PROJECTOR_RTOL
    assert ulps <= EIGENVALUE_ULPS


@pytest.mark.parametrize("k_frac", [(0.0, 0.0), (0.13, 0.5)])
def test_axial_states_both_backends(monkeypatch, profile, k_frac):
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    gx, gy = profile.g_inv_ang
    k = (k_frac[0] * gx, k_frac[1] * gy)
    h = _axial_hamiltonian(profile, gamma, k, PRODUCTION_ORDER)
    w, v = np.linalg.eigh(h)
    radius = np.max(np.abs(w))
    ulp = np.spacing(radius)
    results = {}
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        results[backend] = axial_states(profile, gamma, k, max_order=PRODUCTION_ORDER)
    reference, native = results["numba"], results["rust"]
    assert reference.energies_eV.shape == (PRODUCTION_N,)
    delta = (native.energies_eV - w) / ulp
    print(f"axial_states k={k_frac}: max|dE|/ulp={np.max(np.abs(delta)):.1f}")
    assert np.max(np.abs(delta)) <= EIGENVALUE_ULPS
    # Projectors of every nearly degenerate group agree across backends.
    groups = np.split(np.arange(PRODUCTION_N), np.flatnonzero(np.diff(w) > 1e-5 * radius) + 1)
    projectors = 0.0
    for group in groups:
        a = native.coefficients[:, group]
        b = reference.coefficients[:, group]
        projectors = max(projectors, _error(a @ a.conj().T, b @ b.conj().T))
    print(f"axial_states k={k_frac}: projectors={projectors:.3e}")
    assert projectors <= PROJECTOR_RTOL
    # Wavefunction densities of nondegenerate states agree to DENSITY_RTOL.
    x = np.linspace(0.0, profile.period_ang[0], 24, endpoint=False)
    y = np.linspace(0.0, profile.period_ang[1], 24, endpoint=False)
    density = 0.0
    for state in range(PRODUCTION_N):
        below = w[state] - w[state - 1] if state > 0 else np.inf
        above = w[state + 1] - w[state] if state + 1 < PRODUCTION_N else np.inf
        if min(below, above) <= 1e-6 * radius:
            continue  # degenerate: only the subspace has a unique density sum
        d_ref = np.abs(reference.wavefunction(x, y, state)) ** 2
        d_got = np.abs(native.wavefunction(x, y, state)) ** 2
        density = max(density, _error(d_got, d_ref))
    print(f"axial_states k={k_frac}: density={density:.3e}")
    assert density <= DENSITY_RTOL


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_selector(monkeypatch, profile, backend):
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    spy = Mock(wraps=_native.quantum_hermitian_eigh)
    monkeypatch.setattr(_native, "quantum_hermitian_eigh", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    axial_states(profile, gamma, max_order=PRODUCTION_ORDER)
    if backend == "rust":
        spy.assert_called_once()
        assert spy.call_args.kwargs == {"threads": numba.get_num_threads()}
        matrix = spy.call_args.args[0]
        assert matrix.shape == (PRODUCTION_N, PRODUCTION_N)
        assert matrix.dtype == np.complex128 and matrix.flags.c_contiguous
    else:
        spy.assert_not_called()


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, 3), dtype=np.complex128),
        np.ones((3, 3), dtype=np.float64),
        np.asfortranarray(np.ones((4, 4), dtype=np.complex128)),
        np.full((2, 2), np.nan, dtype=np.complex128),
        np.full((2, 2), np.inf, dtype=np.complex128),
        np.ones(4, dtype=np.complex128),
    ],
)
def test_invalid_matrix(bad):
    with pytest.raises(ValueError, match="matrix"):
        _native.quantum_hermitian_eigh(bad)


def test_invalid_threads():
    with pytest.raises(ValueError, match="threads"):
        _native.quantum_hermitian_eigh(np.eye(2, dtype=np.complex128), threads=-1)


def _assert_eigvalsh_bits(h):
    """Ascending, ULP-bounded against `np.linalg.eigh`, thread-count invariant."""
    serial = _native.quantum_hermitian_eigvalsh(h, threads=1)
    parallel = _native.quantum_hermitian_eigvalsh(h, threads=4)
    _assert_bits(serial, parallel)
    w = np.linalg.eigh(h)[0]
    radius = np.max(np.abs(w))
    ulp = np.spacing(radius)
    assert serial.shape == w.shape and serial.dtype == np.float64
    assert np.all(np.diff(serial) >= 0.0)
    worst = float(np.max(np.abs(serial - w)) / ulp)
    print(f"eigvalsh n={len(w)}: max|dE|/ulp={worst:.1f}")
    assert worst <= EIGVALSH_ULPS
    return worst


@pytest.mark.parametrize("n", [1, 2, 7, 32, 65, 129, 192, 193, 289, 361, 625])
def test_random_hermitian_eigvalsh(n):
    h = _random_hermitian(n, 9172 + n)
    _assert_eigvalsh_bits(h)


@pytest.mark.parametrize(
    ("max_order", "k_frac"),
    [
        (8, (0.0, 0.0)),
        (9, (0.13, 0.5)),
        (CATALOG_ORDER, (0.0, 0.0)),
        (CATALOG_ORDER, (0.5, 0.0)),
        (CATALOG_ORDER, (0.5, 0.5)),
    ],
)
def test_axial_eigvalsh_production_sizes(profile, max_order, k_frac):
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    gx, gy = profile.g_inv_ang
    k = (k_frac[0] * gx, k_frac[1] * gy)
    h = np.ascontiguousarray(_axial_hamiltonian(profile, gamma, k, max_order))
    assert h.shape == ((2 * max_order + 1) ** 2,) * 2
    _assert_eigvalsh_bits(h)


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_axial_energies_routing(monkeypatch, profile, backend):
    """`_axial_energies` under numba is bit-identical to `axial_states(...).energies_eV`."""
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    gx, gy = profile.g_inv_ang
    k = (0.5 * gx, 0.5 * gy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    energies = _axial_energies(profile, gamma, k, max_order=PRODUCTION_ORDER)
    reference = axial_states(profile, gamma, k, max_order=PRODUCTION_ORDER).energies_eV
    if backend == "numba":
        _assert_bits(energies, reference)
    else:
        assert energies.shape == reference.shape and energies.dtype == reference.dtype
        radius = np.max(np.abs(reference))
        worst = float(np.max(np.abs(energies - reference)) / np.spacing(radius))
        print(f"_axial_energies rust vs axial_states: max|dE|/ulp={worst:.1f}")
        assert worst <= EIGVALSH_ULPS


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_selector_eigvalsh(monkeypatch, profile, backend):
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    spy = Mock(wraps=_native.quantum_hermitian_eigvalsh)
    monkeypatch.setattr(_native, "quantum_hermitian_eigvalsh", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    _axial_energies(profile, gamma, (0.0, 0.0), max_order=PRODUCTION_ORDER)
    if backend == "rust":
        spy.assert_called_once()
        assert spy.call_args.kwargs == {"threads": numba.get_num_threads()}
        matrix = spy.call_args.args[0]
        assert matrix.shape == (PRODUCTION_N, PRODUCTION_N)
        assert matrix.dtype == np.complex128 and matrix.flags.c_contiguous
    else:
        spy.assert_not_called()


def test_axial_line_catalog_both_backends(monkeypatch, profile):
    """The catalog's levels and lines agree across backends, energies bounded."""
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    gx, gy = profile.g_inv_ang
    radius = max(
        np.max(np.abs(np.linalg.eigvalsh(_axial_hamiltonian(profile, gamma, k, CATALOG_ORDER))))
        for k in [(0.0, 0.0), (0.5 * gx, 0.0), (0.5 * gx, 0.5 * gy)]
    )
    ulp = np.spacing(radius)
    catalogs = {}
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        catalogs[backend] = axial_line_catalog(profile, ENERGY_EV, max_order=CATALOG_ORDER)
    reference, native = catalogs["numba"], catalogs["rust"]
    assert native.states.energies_eV.shape == (CATALOG_N,)
    assert len(native.levels) == len(reference.levels)
    for got, want in zip(native.levels, reference.levels, strict=True):
        assert got.states == want.states
        assert abs(got.energy_eV - want.energy_eV) <= EIGVALSH_ULPS * ulp
        assert abs(got.bandwidth_eV - want.bandwidth_eV) <= 2 * EIGVALSH_ULPS * ulp
    assert len(native.lines) == len(reference.lines)
    for got, want in zip(native.lines, reference.lines, strict=True):
        assert (got.initial, got.final, got.string_class) == (
            want.initial,
            want.final,
            want.string_class,
        )
        assert abs(got.delta_eV - want.delta_eV) <= EIGVALSH_ULPS * ulp


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, 3), dtype=np.complex128),
        np.ones((3, 3), dtype=np.float64),
        np.asfortranarray(np.ones((4, 4), dtype=np.complex128)),
        np.full((2, 2), np.nan, dtype=np.complex128),
        np.full((2, 2), np.inf, dtype=np.complex128),
        np.ones(4, dtype=np.complex128),
    ],
)
def test_invalid_matrix_eigvalsh(bad):
    with pytest.raises(ValueError, match="matrix"):
        _native.quantum_hermitian_eigvalsh(bad)


def test_invalid_threads_eigvalsh():
    with pytest.raises(ValueError, match="threads"):
        _native.quantum_hermitian_eigvalsh(np.eye(2, dtype=np.complex128), threads=-1)
