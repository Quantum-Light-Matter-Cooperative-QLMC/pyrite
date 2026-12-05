"""Bounded parity for the native batched eigensolve and axial orbital synthesis.

The axial line catalog's three Hermitian solves (``k = 0`` with eigenvectors,
the two band-edge values-only problems) run concurrently in one batched
native call, and the level orbitals are synthesized natively; this family is
BOUNDED parity, not bit-exact: the batched results are bit-identical to the
single-matrix native calls, and the catalog and orbitals agree with the
``numba`` reference within the bounds documented below (eigenvalue bounds as
in ``test_native_hermitian_eigh.py``, dipoles as phase-invariant ``|d|^2``
sums, orbital densities summed over each level's states).
"""

from unittest.mock import Mock

import numba
import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.channeling.axial import axial_profile
from pyrite.materials.crystal import HBAR2_2M_EV_ANG2
from pyrite.montecarlo.channeling import longitudinal_kinematics
from pyrite.montecarlo.channeling.axial_emission import axial_line_catalog
from pyrite.montecarlo.channeling.realspace import RealSpaceGrid

ENERGY_EV = 5e6  # si-fibre/A production case: 2 bound levels (one degenerate), 1 line
#: Production axial catalog window (axial_line_catalog default): n = 25^2 = 625.
CATALOG_ORDER = 12
CATALOG_N = (2 * CATALOG_ORDER + 1) ** 2

# Bounds carried over from test_native_hermitian_eigh.py: eigenvalues within
# EIGVALSH_ULPS of the spectral radius (the values-only solve skips the
# Rayleigh-quotient refinement), orbital level densities within DENSITY_RTOL.
# Measured maxima on this platform for the catalog at max_order=12, 5 MeV:
# level energies 1.3 ULP, line |d|^2 sums 3.2e-14, summed orbital densities
# 1.4e-14; the bounds below carry margin over those.
EIGVALSH_ULPS = 1024
DENSITY_RTOL = 5e-9
DIPOLE_RTOL = 1e-8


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


@pytest.fixture(scope="module")
def profile():
    return axial_profile("silicon", (0, 0, 1))


def _batch_and_singles(h, flags):
    """The batched solve of ``h`` and the matching single-matrix native calls."""
    energies, vectors = _native.quantum_hermitian_eigh_batch(
        np.ascontiguousarray(h), np.asarray(flags, dtype=bool), threads=4
    )
    singles = []
    for i, flag in enumerate(flags):
        if flag:
            singles.append((_native.quantum_hermitian_eigh(h[i], threads=1), True))
        else:
            singles.append(((_native.quantum_hermitian_eigvalsh(h[i], threads=1), None), False))
    return (energies, vectors), singles


@pytest.mark.parametrize("n", [1, 2, 8, 40, 65])
def test_batch_bit_identical_to_single_calls_random(n):
    h = np.stack([_random_hermitian(n, 9172 + n + 100 * i) for i in range(4)])
    flags = [True, False, True, False]
    (energies, vectors), singles = _batch_and_singles(h, flags)
    for i, (want, flag) in enumerate(singles):
        _assert_bits(energies[i], want[0])
        if flag:
            _assert_bits(vectors[i], want[1])
        else:
            assert np.all(vectors[i] == 0.0)


def test_batch_bit_identical_to_single_calls_axial(profile):
    """Mixed vector flags on the production catalog Hamiltonians (k = 0 + edges)."""
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    gx, gy = profile.g_inv_ang
    ks = [(0.0, 0.0), (0.5 * gx, 0.0), (0.5 * gx, 0.5 * gy)]
    h = np.stack([_axial_hamiltonian(profile, gamma, k, CATALOG_ORDER) for k in ks])
    assert h.shape == (3, CATALOG_N, CATALOG_N)
    flags = [True, False, False]
    (energies, vectors), singles = _batch_and_singles(h, flags)
    for i, (want, flag) in enumerate(singles):
        _assert_bits(energies[i], want[0])
        if flag:
            _assert_bits(vectors[i], want[1])
        else:
            assert np.all(vectors[i] == 0.0)


@pytest.mark.parametrize("threads", [1, 2, 4, 8])
def test_batch_threads_invariant(profile, threads):
    """Bits must not depend on `threads`; `threads=1` touches no rayon pool."""
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    gx, gy = profile.g_inv_ang
    ks = [(0.0, 0.0), (0.5 * gx, 0.0), (0.5 * gx, 0.5 * gy)]
    h = np.ascontiguousarray([_axial_hamiltonian(profile, gamma, k, 9) for k in ks])
    flags = np.array([True, False, False])
    reference = _native.quantum_hermitian_eigh_batch(h, flags, threads=1)
    got = _native.quantum_hermitian_eigh_batch(h, flags, threads=threads)
    _assert_bits(got[0], reference[0])
    _assert_bits(got[1], reference[1])


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (np.ones((2, 3, 4), dtype=np.complex128), "matrices"),  # not square
        (np.ones((3, 4, 4), dtype=np.float64), "matrices"),  # wrong dtype
        (np.asfortranarray(np.ones((2, 4, 4), dtype=np.complex128)), "matrices"),  # not C-order
        (np.ones((4, 4), dtype=np.complex128), "matrices"),  # not 3-D
        (np.full((2, 3, 3), np.nan, dtype=np.complex128), "finite"),
    ],
)
def test_batch_invalid_matrices(bad, match):
    with pytest.raises(ValueError, match=match):
        _native.quantum_hermitian_eigh_batch(bad, np.ones(2, dtype=bool))


def test_batch_invalid_flags():
    h = np.stack([_random_hermitian(4, 1), _random_hermitian(4, 2)])
    with pytest.raises(ValueError, match="want_vectors"):
        _native.quantum_hermitian_eigh_batch(h, np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="want_vectors"):
        _native.quantum_hermitian_eigh_batch(h, np.ones(2, dtype=np.float64))


def test_batch_invalid_threads():
    h = np.stack([_random_hermitian(4, 1)])
    with pytest.raises(ValueError, match="threads"):
        _native.quantum_hermitian_eigh_batch(h, np.ones(1, dtype=bool), threads=-1)


def _catalog_pair(monkeypatch, profile):
    catalogs = {}
    for backend in ("numba", "rust"):
        monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
        catalogs[backend] = axial_line_catalog(profile, ENERGY_EV, max_order=CATALOG_ORDER)
    return catalogs["numba"], catalogs["rust"]


def test_catalog_both_backends(monkeypatch, profile):
    """Identical levels and line count; energies and dipoles within bounds."""
    reference, native = _catalog_pair(monkeypatch, profile)
    assert native.states.energies_eV.shape == (CATALOG_N,)
    radius = np.max(np.abs(native.states.energies_eV))
    ulp = np.spacing(radius)
    assert len(native.levels) == len(reference.levels)
    worst_energy = 0.0
    for got, want in zip(native.levels, reference.levels, strict=True):
        assert got.states == want.states
        worst_energy = max(
            worst_energy,
            abs(got.energy_eV - want.energy_eV) / ulp,
            abs(got.bandwidth_eV - want.bandwidth_eV) / ulp,
        )
    assert len(native.lines) == len(reference.lines)
    worst_delta = 0.0
    worst_dipole = 0.0
    for got, want in zip(native.lines, reference.lines, strict=True):
        assert (got.initial, got.final, got.string_class) == (
            want.initial,
            want.final,
            want.string_class,
        )
        worst_delta = max(worst_delta, abs(got.delta_eV - want.delta_eV) / ulp)
        # Phase-invariant dipole strength: |d|^2 summed over the line's states.
        d_got = float(np.sum(np.abs(got.dipole_ang) ** 2))
        d_want = float(np.sum(np.abs(want.dipole_ang) ** 2))
        worst_dipole = max(worst_dipole, abs(d_got - d_want) / d_want)
    print(
        f"catalog: levels={len(native.levels)} lines={len(native.lines)} "
        f"dE={worst_energy:.1f} ulp delta={worst_delta:.1f} ulp "
        f"|d|^2={worst_dipole:.3e}"
    )
    assert worst_energy <= EIGVALSH_ULPS
    assert worst_delta <= EIGVALSH_ULPS
    assert worst_dipole <= DIPOLE_RTOL


def test_orbitals_both_backends(monkeypatch, profile):
    """Per-level summed |psi|^2 agrees across backends within DENSITY_RTOL."""
    reference, native = _catalog_pair(monkeypatch, profile)
    grid = RealSpaceGrid(extent_ang=profile.period_ang, shape=(24, 24))
    ref_orb = reference.orbitals(grid, reference._string_ang)
    got_orb = native.orbitals(grid, native._string_ang)
    assert len(got_orb) == len(ref_orb)
    worst = 0.0
    for got, want in zip(got_orb, ref_orb, strict=True):
        assert got.shape == want.shape and got.dtype == np.complex128
        # Phases may differ with the eigenvectors; compare the level's summed density.
        d_got = np.sum(np.abs(got) ** 2, axis=0)
        d_want = np.sum(np.abs(want) ** 2, axis=0)
        norm = np.linalg.norm(d_want)
        worst = max(worst, float(np.linalg.norm(d_got - d_want) / norm))
    print(f"orbitals: levels={len(got_orb)} summed-density={worst:.3e}")
    assert worst <= DENSITY_RTOL


def test_orbitals_threads_invariant(profile):
    """The native orbital synthesis bits do not depend on `threads`."""
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    from pyrite.montecarlo.channeling.axial_bloch import axial_states

    states = axial_states(profile, gamma, max_order=6)
    nx = ny = 16
    x = np.linspace(-1.0, 1.0, nx)
    y = np.linspace(-1.0, 1.0, ny)
    inside = (np.abs(x)[:, None] <= 0.9) & (np.abs(y)[None, :] <= 0.9)
    gx, gy = profile.g_inv_ang
    kx = states.orders[:, 0] * gx
    ky = states.orders[:, 1] * gy
    offsets = np.array([0, 1, 3, 6], dtype=np.int64)
    args = (
        np.ascontiguousarray(x),
        np.ascontiguousarray(y),
        np.ascontiguousarray(inside),
        np.ascontiguousarray(kx),
        np.ascontiguousarray(ky),
        np.ascontiguousarray(states.coefficients),
        offsets,
        profile.area_ang2,
    )
    reference = _native.quantum_axial_orbitals(*args, threads=1)
    for threads in (2, 4, 7):
        got = _native.quantum_axial_orbitals(*args, threads=threads)
        assert len(got) == len(reference)
        for a, b in zip(got, reference, strict=True):
            _assert_bits(a, b)


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_selector_batch(monkeypatch, profile, backend):
    spy = Mock(wraps=_native.quantum_hermitian_eigh_batch)
    monkeypatch.setattr(_native, "quantum_hermitian_eigh_batch", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    axial_line_catalog(profile, ENERGY_EV, max_order=6)
    if backend == "rust":
        spy.assert_called_once()
        assert spy.call_args.kwargs == {"threads": numba.get_num_threads()}
        matrices, flags = spy.call_args.args
        assert matrices.shape == (3, (2 * 6 + 1) ** 2, (2 * 6 + 1) ** 2)
        assert matrices.dtype == np.complex128 and matrices.flags.c_contiguous
        assert flags.dtype == bool and flags.tolist() == [True, False, False]
    else:
        spy.assert_not_called()


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_selector_orbitals(monkeypatch, profile, backend):
    spy = Mock(wraps=_native.quantum_axial_orbitals)
    monkeypatch.setattr(_native, "quantum_axial_orbitals", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    catalog = axial_line_catalog(profile, ENERGY_EV, max_order=6)
    grid = RealSpaceGrid(extent_ang=profile.period_ang, shape=(8, 8))
    orbitals = catalog.orbitals(grid, catalog._string_ang)
    assert len(orbitals) == len(catalog.levels)
    if backend == "rust":
        spy.assert_called_once()
        assert spy.call_args.kwargs == {"threads": numba.get_num_threads()}
        x, y, inside, kx, ky, coefficients, offsets, area = spy.call_args.args
        assert x.dtype == np.float64 and inside.dtype == bool
        # Only the levels' columns cross the boundary, not the whole basis.
        assert coefficients.shape == ((2 * 6 + 1) ** 2, offsets[-1])
        assert offsets[0] == 0 and offsets[-1] == sum(len(level.states) for level in catalog.levels)
        assert area == profile.area_ang2
    else:
        spy.assert_not_called()


def test_orbitals_keep_the_reference_for_unordered_levels(monkeypatch, profile):
    """The native synthesis reads levels as consecutive state ranges from 0."""
    from pyrite.montecarlo.channeling._native_density import native_axial_orbitals
    from pyrite.montecarlo.channeling.axial_bloch import axial_states
    from pyrite.montecarlo.channeling.axial_emission import AxialLevel

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    states = axial_states(profile, gamma, max_order=4)
    x = np.linspace(-1.0, 1.0, 6)
    y = np.linspace(-1.0, 1.0, 5)
    inside = np.ones((6, 5), dtype=bool)
    ordered = (AxialLevel(0.0, (0, 1), 0.0), AxialLevel(1.0, (2,), 0.0))
    assert native_axial_orbitals(states, ordered, x, y, inside) is not None
    for levels in (
        (AxialLevel(0.0, (1, 2), 0.0),),
        (AxialLevel(0.0, (0,), 0.0), AxialLevel(1.0, (2,), 0.0)),
    ):
        assert native_axial_orbitals(states, levels, x, y, inside) is None


def _orbital_args(profile):
    gamma, _ = longitudinal_kinematics(ENERGY_EV)
    from pyrite.montecarlo.channeling.axial_bloch import axial_states

    states = axial_states(profile, gamma, max_order=4)
    x = np.linspace(-1.0, 1.0, 6)
    y = np.linspace(-1.0, 1.0, 5)
    inside = (np.abs(x)[:, None] <= 0.9) & (np.abs(y)[None, :] <= 0.9)
    gx, gy = profile.g_inv_ang
    args = (
        np.ascontiguousarray(x),
        np.ascontiguousarray(y),
        np.ascontiguousarray(inside),
        np.ascontiguousarray(states.orders[:, 0] * gx),
        np.ascontiguousarray(states.orders[:, 1] * gy),
        np.ascontiguousarray(states.coefficients),
        np.array([0, 2], dtype=np.int64),
        profile.area_ang2,
    )
    return args


@pytest.mark.parametrize(
    ("index", "bad", "match"),
    [
        (0, np.ones(6, dtype=np.int64), "x"),
        (0, np.ones(12)[::2], "x"),
        (2, np.ones((6, 5), dtype=np.int64), "inside"),
        (2, np.ones((5, 6), dtype=bool), "inside"),
        (3, np.ones(4), "kx"),  # ky has 81 entries: length mismatch
        (5, np.ones((100, 3), dtype=np.complex128), "coefficients"),
        (6, np.array([1, 2], dtype=np.int64), "offsets"),
        (6, np.array([0, 999], dtype=np.int64), "offsets"),
        (7, 0.0, "area"),
        (7, np.nan, "area"),
    ],
)
def test_orbitals_invalid(profile, index, bad, match):
    args = list(_orbital_args(profile))
    args[index] = bad
    with pytest.raises(ValueError, match=match):
        _native.quantum_axial_orbitals(*args)


def test_orbitals_invalid_threads(profile):
    args = _orbital_args(profile)
    with pytest.raises(ValueError, match="threads"):
        _native.quantum_axial_orbitals(*args, threads=-1)
