"""Qualify Ferrite geometry at the NumPy reflection-selection boundary."""

import os
import sys
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.materials import crystal

CELLS = [
    dict(system="cubic", a=5.431),
    dict(system="hexagonal", a=3.288, c=12.90),
    dict(system="general", a=3.1, b=4.2, c=5.3, alpha=75.0, beta=109.0, gamma=112.0),
    dict(system="tetragonal", a=4.9, c=3.3),
    dict(system="orthorhombic", a=3.0, b=5.1, c=6.2),
]
TOL = 16 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_REFLECTION_SITE")
    if site is None:
        pytest.importorskip("_pyrite_ferrite")
    module = load_native_cpu(force=True)
    compiled = import_module(module.abi_version.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site is not None:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return module


def native_bases(native, lattice):
    return native.materials_lattice_bases(
        lattice["system"],
        tuple(lattice.get(key, 0.0) for key in ("a", "b", "c")),
        tuple(lattice.get(key, 0.0) for key in ("alpha", "beta", "gamma")),
    )


@pytest.mark.parametrize("lattice", CELLS, ids=[cell["system"] for cell in CELLS])
def test_direct_and_reciprocal_bases(native, lattice):
    direct, reciprocal = native_bases(native, lattice)
    assert direct.shape == reciprocal.shape == (3, 3)
    assert direct.dtype == reciprocal.dtype == np.float64
    np.testing.assert_allclose(direct, crystal._direct_lattice_vectors(lattice), rtol=TOL, atol=0)
    np.testing.assert_allclose(reciprocal, crystal._reciprocal_basis(lattice), rtol=TOL, atol=0)
    np.testing.assert_allclose(
        direct @ reciprocal.T, 2 * np.pi * np.eye(3), rtol=0, atol=2 * np.pi * TOL
    )
    np.testing.assert_allclose(
        np.linalg.norm(reciprocal, axis=1),
        [crystal.reciprocal_g_vector(hkl, lattice)[1] for hkl in np.eye(3)],
        rtol=TOL,
        atol=0,
    )


@pytest.mark.parametrize("lattice", CELLS[:3], ids=[cell["system"] for cell in CELLS[:3]])
@pytest.mark.parametrize("size", [0, 1, 2, 17, 1024, 32769])
def test_reflection_vectors_and_magnitudes(native, lattice, size):
    _, basis = native_bases(native, lattice)
    hkl = np.random.default_rng(1769).integers(-24, 25, size=(size, 3)).astype(float)
    signed_rows = np.array([[0.0, 0.0, 0.0], [-3.0, 0.0, 5.0], [3.0, 0.0, -5.0]])
    hkl[:3] = signed_rows[:size]
    expected_basis = crystal._reciprocal_basis(lattice)
    expected_vec, expected_mag = crystal._reflection_geometry(hkl, expected_basis)
    vectors, magnitudes = native.materials_reflection_geometry(hkl, basis)
    assert vectors.dtype == magnitudes.dtype == np.float64
    assert vectors.shape == (size, 3)
    assert magnitudes.shape == (size,)
    # Components may cancel. Bound error by the sum of absolute products.
    scale = np.abs(hkl) @ np.abs(expected_basis)
    assert np.all(np.abs(vectors - expected_vec) <= TOL * scale)
    np.testing.assert_allclose(magnitudes, expected_mag, rtol=TOL, atol=0)
    if size:
        np.testing.assert_array_equal(vectors[0], 0.0)
        assert magnitudes[0] == 0.0


@pytest.mark.parametrize(
    "lattice",
    [
        dict(system="orthorhombic", a=1.0, b=0.0, c=2.0),
        dict(system="general", a=3.1, b=4.2, c=5.3, alpha=10.0, beta=160.0, gamma=20.0),
    ],
)
def test_degenerate_cell_preserves_ieee_results(native, lattice):
    direct, reciprocal = native_bases(native, lattice)
    np.testing.assert_allclose(direct, crystal._direct_lattice_vectors(lattice), rtol=TOL, atol=0)
    hkl = np.array([[0.0, 0.0, 0.0], [-1.0, 1.0, 2.0]])
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = crystal._reciprocal_basis(lattice)
        expected_geometry = crystal._reflection_geometry(hkl, expected)
    np.testing.assert_array_equal(reciprocal, expected)
    for actual, want in zip(
        native.materials_reflection_geometry(hkl, reciprocal), expected_geometry, strict=True
    ):
        np.testing.assert_array_equal(actual, want)


def test_private_numpy_buffer_contract(native):
    geometry = native.materials_reflection_geometry
    with pytest.raises(ValueError, match="shape"):
        geometry(np.zeros((4, 2)), np.eye(3))
    with pytest.raises(ValueError, match="shape"):
        geometry(np.zeros((4, 3)), np.eye(4))
    with pytest.raises(ValueError, match="C-contiguous"):
        geometry(np.zeros((8, 3))[::2], np.eye(3))
    with pytest.raises(ValueError, match="C-contiguous"):
        geometry(np.zeros((4, 3)), np.eye(3).T)
    with pytest.raises(TypeError):
        geometry(np.zeros((4, 3), dtype=np.int64), np.eye(3))
    with pytest.raises(ValueError, match="unknown crystal system"):
        native.materials_lattice_bases("unknown", (1.0, 1.0, 1.0), (90.0, 90.0, 90.0))


@pytest.mark.parametrize(
    ("lattice", "fiber"), [(CELLS[0], False), (CELLS[1], True), (CELLS[2], False)]
)
def test_native_geometry_handoff_preserves_families_and_order(native, monkeypatch, lattice, fiber):
    # Keep the real structure factor, cutoff, family rounding and ranking.
    info = {"lattice": lattice, "basis": [("Si", np.array([0.0, 0.0, 0.0]))]}
    if fiber:
        info.update(texture="fiber", texture_axis_hkl=(1, -2, 3))
    monkeypatch.setattr(crystal, "_crystal_registry", lambda: {"fixture": info})
    cap = 8.12345
    families = crystal._reflection_families("fixture", 1000.0, 0.4, False, cap)
    ranked = crystal.dominant_reflections("fixture", B_ang2=0.4, g_max_invang=cap)
    assert families and ranked

    direct, basis = native_bases(native, lattice)
    monkeypatch.setattr(crystal, "_direct_lattice_vectors", lambda _: direct)
    monkeypatch.setattr(crystal, "_reciprocal_basis", lambda _: basis)
    monkeypatch.setattr(crystal, "_reflection_geometry", native.materials_reflection_geometry)
    assert list(crystal._reflection_families("fixture", 1000.0, 0.4, False, cap).items()) == list(
        families.items()
    )
    assert crystal.dominant_reflections("fixture", B_ang2=0.4, g_max_invang=cap) == ranked


def test_cutoff_on_both_sides_of_a_tie(native):
    lattice = CELLS[2]
    _, basis = native_bases(native, lattice)
    hkl = np.array([[-3.0, 1.0, 2.0], [3.0, -1.0, -2.0]])
    _, reference = crystal._reflection_geometry(hkl, crystal._reciprocal_basis(lattice))
    _, actual = native.materials_reflection_geometry(hkl, basis)
    cutoff = reference[0]
    margin = 2 * TOL * cutoff
    for magnitudes in (reference, actual):
        assert np.all(magnitudes > cutoff - margin)
        assert np.all(magnitudes <= cutoff + margin)
    # At the exact reference cutoff or a family-rounding half step, a few
    # ulps can change the comparison. Selection at a tie belongs to NumPy.


def test_default_selection_works_without_wheel(monkeypatch):
    monkeypatch.setitem(sys.modules, "_pyrite_ferrite", None)
    assert crystal.dominant_reflections("silicon", n_families=4, B_ang2=0.4)
