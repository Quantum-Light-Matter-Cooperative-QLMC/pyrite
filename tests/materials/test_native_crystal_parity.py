"""Compare Rust crystal numerics to the packaged Python catalog and NumPy kernels."""

import itertools
import platform
from collections import defaultdict

import numpy as np
import pytest

from pyrite import _native as native
from pyrite.materials import CATALOG, crystal
from pyrite.materials._structure_factors import (
    MeasuredReflection,
    MeasuredStructureFactors,
    bonding_corrections,
)
from tests.helpers.native_parity import assert_same_bits

_MAC_ARM64 = platform.system() == "Darwin" and platform.machine() == "arm64"
_REFLECTIONS = ((0, 0, 0), (0, 0, 1), (1, 1, 1), (2, 2, 2), (-2, 3, -1), (17, -13, 11))
_B_FACTORS = (0.0, 0.4632, 1.5)


def _components(value):
    values = np.atleast_1d(value)
    if np.iscomplexobj(values):
        return np.ascontiguousarray(values, dtype=np.complex128).view(np.float64)
    return values


@pytest.fixture
def compare():
    results = defaultdict(list)

    def check(label, actual, expected):
        results[label].append((_components(actual), _components(expected)))

    yield check
    for label, comparisons in results.items():
        actual, expected = (
            np.concatenate([np.asarray(v).ravel() for v in group])
            for group in zip(*comparisons, strict=True)
        )
        absolute = np.abs(actual - expected)
        nonzero = expected != 0.0
        relative = np.divide(absolute, np.abs(expected), where=nonzero, out=np.zeros_like(absolute))
        print(
            f"{label}: {np.count_nonzero(actual.view(np.uint64) != expected.view(np.uint64))}"
            f"/{len(expected)} differ; max relative {relative.max():.3g}; max abs {absolute.max():.3g}"
        )
        if _MAC_ARM64:
            assert_same_bits(actual, expected)
        else:
            rtol = 2e-15 if label in {"direct_lattice", "cross3", "reciprocal_basis"} else 2e-12
            atol = {
                "g_vector": 2e-15,
                "structure_factor": 2e-12,
                "chi_g": 2e-15,
                "bonding_corrections": 2e-12,
            }.get(label, 0.0)
            np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


@pytest.fixture(scope="module")
def crystals():
    return crystal.load_crystals()


def _lattice_args(lattice):
    lengths = tuple(lattice.get(axis, 0.0) for axis in ("a", "b", "c"))
    angles = tuple(lattice.get(axis, 90.0) for axis in ("alpha", "beta", "gamma"))
    return lattice["system"], lengths, angles


@pytest.mark.parametrize("system", ("cubic", "tetragonal", "orthorhombic", "hexagonal", "general"))
def test_lattice_branches(system, compare):
    lattice = dict(system=system, a=2.891, b=3.789, c=5.013, alpha=78.3, beta=92.5, gamma=109.7)
    _check_geometry(lattice, compare)


def _check_geometry(lattice, compare):
    args = _lattice_args(lattice)
    direct = crystal._direct_lattice_vectors(lattice)
    compare("direct_lattice", native.materials_direct_lattice_vectors(*args), direct)
    for u, v in zip(direct, (*direct[1:], direct[0]), strict=True):
        compare("cross3", native.materials_cross3(tuple(u), tuple(v)), crystal._cross3(u, v))
    compare(
        "reciprocal_basis",
        native.materials_reciprocal_basis(*args),
        crystal._reciprocal_basis(lattice),
    )
    for hkl in (*_REFLECTIONS, (1.25, -0.675, 2.875)):
        actual, actual_g = native.materials_reciprocal_g_vector(hkl, *args)
        expected, expected_g = crystal.reciprocal_g_vector(hkl, lattice)
        compare("g_vector", actual, expected)
        compare("g_norm", actual_g, expected_g)
        if expected_g:
            d_ang = 2.0 * np.pi / expected_g
            compare("g_mag", native.materials_g_mag(d_ang), crystal.g_mag(d_ang))
        for b in _B_FACTORS:
            compare(
                "debye_waller",
                native.materials_debye_waller(expected_g, b),
                crystal.debye_waller(expected_g, b),
            )


def test_catalog_geometry(crystals, compare):
    assert crystals
    for info in crystals.values():
        _check_geometry(info["lattice"], compare)


def test_general_lattice_radicand():
    lattice = dict(system="general", a=1.0, b=1.0, c=1.0, alpha=0.0, beta=0.0, gamma=90.0)
    expected = crystal._direct_lattice_vectors(lattice)[2][2]
    assert_same_bits(
        native.materials_direct_lattice_vectors(*_lattice_args(lattice))[2][2], expected
    )
    assert_same_bits(expected, 0.0)

    lattice["gamma"] = 0.0
    with np.errstate(invalid="ignore"):
        expected = crystal._direct_lattice_vectors(lattice)[2][2]
    assert np.isnan(expected)
    assert np.isnan(native.materials_direct_lattice_vectors(*_lattice_args(lattice))[2][2])


def test_small_angle_general_lattices(compare):
    """Cell angles under one radian: the sine of gamma must be libm's ``sin``,
    as NumPy's ufunc calls it, not Darwin's merged ``sincos``, whose sine
    rounds differently for about 1.4 % of arguments in ``[0, 1)``."""
    rng = np.random.default_rng(20251)
    cells = 0
    while cells < 300:
        a, b, c = rng.uniform(2.0, 20.0, 3)
        alpha, beta, gamma = rng.uniform(20.0, 57.0, 3)
        ca, cb, cg = np.cos(np.radians((alpha, beta, gamma)))
        # Real cells only: a positive volume factor, so no axis degenerates.
        if 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg < 1.0e-3:
            continue
        lattice = dict(system="general", a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma)
        _check_geometry(lattice, compare)
        cells += 1


def test_structure_factor_phases_below_one_radian(crystals, compare, monkeypatch):
    """One atom per amplitude at phases ``2 pi x`` in ``[0, 1)``, where Darwin's
    merged ``sincos`` rounds the sine differently from the separate libm calls
    of NumPy's complex ``exp`` for about 1.4 % of arguments; with one atom the
    sine's last bit reaches the amplitude instead of vanishing in a sum."""
    info = crystals["silicon"]
    hkl = (1, 0, 0)
    _, g = crystal.reciprocal_g_vector(hkl, info["lattice"])
    energy = 2500.0
    factors = _factors([("Si", (0.0, 0.0, 0.0))], g, energy, False)
    monkeypatch.setattr(crystal, "_basis_F", lambda *_: factors)
    entry = crystal.CRYSTALS["silicon"]
    for x in np.random.default_rng(2026).uniform(0.0, 0.5 / np.pi, 3000):
        monkeypatch.setitem(entry, "basis", [("Si", (x, 0.0, 0.0))])
        expected, _ = crystal.structure_factor(
            "silicon", hkl, energy, 0.4632, False, bonding_charge=False
        )
        positions = np.array([[x, 0.0, 0.0]])
        compare(
            "structure_factor",
            native.materials_structure_factor(hkl, positions, factors, g, 0.4632),
            expected,
        )


def test_beta_from_ee(compare):
    # The 10425.9 eV case distinguishes libm pow from multiplication on macOS arm64.
    for energy_ev in (
        0.0,
        0.01,
        123.456,
        1.0e3,
        10425.900101825098,
        3.0e4,
        510998.95,
        2.0e5,
        1.0e8,
    ):
        compare(
            "beta_from_ee",
            native.materials_beta_from_Ee(energy_ev),
            crystal.beta_from_Ee(energy_ev),
        )


def test_debye_waller_scalar_power(compare):
    # Squaring by multiplication changes the rounded exponential on macOS arm64.
    g = np.float64(12.287697100769332)
    compare("debye_waller", native.materials_debye_waller(g, 1.0), crystal.debye_waller(g, 1.0))


def _factors(basis, g, energy_ev, use_henke):
    return np.asarray(crystal._basis_F(basis, g, energy_ev, use_henke), dtype=np.complex128)


def test_catalog_structure_factors_and_chi_g(crystals, compare, monkeypatch):
    energy = 2500.0
    for name, info in crystals.items():
        basis = info["basis"]
        positions = np.array([r for _, r in basis], dtype=np.float64)
        for hkl in _REFLECTIONS:
            _, g = crystal.reciprocal_g_vector(hkl, info["lattice"])
            use_henke = hkl == (1, 1, 1)
            factors = _factors(basis, g, energy, use_henke)
            correction = crystal.bonding_charge_correction(name, hkl)
            with monkeypatch.context() as patch:
                patch.setattr(crystal, "_basis_F", lambda *_, factors=factors: factors)
                for b in _B_FACTORS:
                    actual = native.materials_structure_factor(
                        hkl, positions, factors, g, b, correction
                    )
                    expected, _ = crystal.structure_factor(name, hkl, energy, b, use_henke)
                    compare("structure_factor", actual, expected)
                    actual_chi = native.materials_chi_g(actual, energy, info["V_cell"])
                    expected_chi = crystal.chi_g(name, hkl, energy, b, use_henke)
                    compare("chi_g", actual_chi, expected_chi)

                    if name in {"silicon", "diamond"} and hkl == (2, 2, 2):
                        actual = native.materials_structure_factor(hkl, positions, factors, g, b)
                        expected, _ = crystal.structure_factor(
                            name, hkl, energy, b, use_henke, bonding_charge=False
                        )
                        compare("structure_factor", actual, expected)
                        assert abs(actual) < 2e-12


@pytest.mark.parametrize("name", ("silicon", "diamond", "hopg"))
def test_array_energy(name, crystals, compare, monkeypatch):
    info = crystals[name]
    basis = info["basis"]
    positions = np.array([r for _, r in basis])
    energies = np.array([[502.1, 3443.3751379784744], [7891.1, 30000.0]])
    hkl = (1, 1, 1)
    _, g = crystal.reciprocal_g_vector(hkl, info["lattice"])
    use_henke = name == "diamond"
    if name == "hopg":
        python_factors = _factors(basis, g, float(energies.flat[0]), use_henke)
        factors = python_factors
    else:
        python_factors = _factors(basis, g, energies, use_henke)
        factors = np.moveaxis(python_factors, 0, -1).copy()
    monkeypatch.setattr(crystal, "_basis_F", lambda *_: python_factors)
    for b in _B_FACTORS:
        correction = crystal.bonding_charge_correction(name, hkl)
        actual = native.materials_structure_factor(hkl, positions, factors, g, b, correction)
        expected, _ = crystal.structure_factor(name, hkl, energies, b, use_henke)
        assert np.shape(actual) == np.shape(expected)
        compare("structure_factor", actual, expected)
        actual_chi = native.materials_chi_g(actual, energies, info["V_cell"])
        expected_chi = crystal.chi_g(name, hkl, energies, b, use_henke)
        assert actual_chi.shape == energies.shape
        compare("chi_g", actual_chi, expected_chi)


def _family(hkl):
    return {
        tuple(v * sign for v, sign in zip(perm, signs, strict=True))
        for perm in itertools.permutations(hkl)
        for signs in itertools.product((-1, 1), repeat=3)
    }


def test_catalog_bonding_corrections(crystals, compare):
    measured = 0
    for name, info in crystals.items():
        record = CATALOG.crystal(name).measured_structure_factors
        table = info["bonding_dF"]
        keys = np.asarray(list(table), dtype=np.int64).reshape(-1, 3)
        values = np.asarray(list(table.values()), dtype=np.complex128)
        for hkl in (*table, (2.5, 2, 2), (10, 0, 0)):
            compare(
                "bonding_charge_correction",
                native.materials_bonding_charge_correction(hkl, keys, values),
                crystal.bonding_charge_correction(name, hkl),
            )
        if record is None:
            continue
        measured += 1
        positions = np.array([r for _, r in info["basis"]])
        for reflection in record.reflections:
            for hkl in sorted(_family(reflection.hkl)):
                _, g = crystal.reciprocal_g_vector(hkl, info["lattice"])
                f0 = float(crystal.cromer_mann_f0(info["basis"][0][0], g))
                compare(
                    "bonding_corrections",
                    native.materials_bonding_corrections(
                        hkl, positions, g, f0, reflection.F, record.B_ang2, record.origin
                    ),
                    table[hkl],
                )
    assert measured == 2


@pytest.mark.parametrize("atoms", (1, 3, 4, 7, 8, 63, 64, 65, 131))
def test_bonding_pairwise_sum(atoms, compare):
    """An irregular basis exposes the rounding order in matrix-vector/phase reduction."""
    positions = np.random.default_rng(991).uniform(-0.7, 1.2, (atoms, 3))
    basis = [("Si", r) for r in positions]
    record = MeasuredStructureFactors(
        validation_id="bonding-charge-structure-factors",
        citation="Synthetic test",
        doi="",
        zotero_item=None,
        convention="dynamic-per-atom",
        B_ang2=0.55,
        temperature="",
        origin=(0.125, 0.125, 0.125),
        reflections=(MeasuredReflection((5, 3, 1), F=3.7, sigma=0.01),),
    )
    g, f0 = 2.7, 1.23
    expected = bonding_corrections(record, {}, basis, g_of=lambda _: g, f0_of=lambda *_: f0)
    for hkl, correction in expected.items():
        compare(
            "bonding_corrections",
            native.materials_bonding_corrections(
                hkl, positions, g, f0, record.reflections[0].F, record.B_ang2, record.origin
            ),
            correction,
        )


def test_boundary_checks():
    with pytest.raises(ValueError, match="unknown crystal system"):
        native.materials_direct_lattice_vectors("unknown", (1, 1, 1))
    with pytest.raises(ValueError, match="shape"):
        native.materials_structure_factor((1, 1, 1), np.zeros((3, 4)), np.ones(3, complex), 1, 0)
    with pytest.raises(ValueError, match="C-contiguous"):
        native.materials_structure_factor(
            (1, 1, 1), np.zeros((3, 6))[:, ::2], np.ones(3, complex), 1, 0
        )
    with pytest.raises(ValueError, match="atom count"):
        native.materials_structure_factor((1, 1, 1), np.zeros((3, 3)), np.ones(2, complex), 1, 0)
    with pytest.raises(ValueError, match="NaN"):
        native.materials_bonding_charge_correction(
            (np.nan, 0, 0), np.zeros((1, 3), np.int64), np.zeros(1, complex)
        )
    with pytest.raises(OverflowError, match="infinity"):
        native.materials_bonding_charge_correction(
            (np.inf, 0, 0), np.zeros((1, 3), np.int64), np.zeros(1, complex)
        )
    arrays = native.materials_structure_factor(
        (1, 1, 1), np.zeros((0, 3)), np.zeros((2, 0), complex), 1, 0
    )
    np.testing.assert_array_equal(arrays, np.zeros(2, complex))


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)
