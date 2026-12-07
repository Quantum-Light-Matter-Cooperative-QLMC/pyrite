"""Qualify the private CPU Chantler path against its current provider."""

import os
import warnings
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest
import xraydb

from pyrite._backend import BACKEND
from pyrite._native_cpu import load_native_cpu
from pyrite.materials import _ferrite_chantler as chantler
from pyrite.materials import atomic, crystal


@pytest.fixture(autouse=True)
def clear_memos():
    clear_kernel = chantler._kernel.cache_clear

    def clear():
        clear_kernel()
        chantler._qualified_table.cache_clear()
        atomic._HENKE_MEMO.clear()

    clear()
    yield
    clear()


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_CHANTLER_SITE")
    if site is None:
        pytest.importorskip("_pyrite_ferrite")
    module = load_native_cpu(force=True)
    compiled = import_module(module.abi_version.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site is not None:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    assert callable(module.materials_chantler_f1f2)
    return module


def _assert_bytes(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert got.shape == want.shape
        assert got.dtype == want.dtype
        assert got.tobytes() == want.tobytes()


@pytest.mark.parametrize("element", ["Cu", "Mo", "S"])
def test_installed_kernel_matches_provider_knots_edges_and_clipping(native, element):
    if not chantler._supported_runtime():
        pytest.skip("unfused FITPACK and scalar libm are unqualified on this build")
    table = chantler._decoded_table(element)
    if not chantler._calibrates(element, table, native.materials_chantler_f1f2):
        pytest.skip("native kernel does not qualify against the loaded provider")
    nodes = table[0]
    edges = [
        edge.energy
        for edge in xraydb.xray_edges(element).values()
        if nodes[0] < edge.energy < nodes[-1]
    ]
    query = np.unique(
        np.r_[
            nodes[1:],
            edges,
            np.nextafter(edges, 0.0),
            np.nextafter(edges, np.inf),
            [1.1e6, np.inf],
        ]
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Chantler tables are unreliable")
        expected = (
            xraydb.f1_chantler(element, query.copy()),
            xraydb.f2_chantler(element, query.copy()),
        )
    before = query.tobytes(), tuple(array.tobytes() for array in table)
    _assert_bytes(native.materials_chantler_f1f2(query, *table), expected)
    assert before == (query.tobytes(), tuple(array.tobytes() for array in table))
    assert not any(array.flags.writeable for array in table)


def test_native_invalid_input_errors(native):
    kernel = native.materials_chantler_f1f2
    nodes = np.arange(1.0, 7.0)
    values = np.ones_like(nodes)
    with pytest.raises(ValueError, match="empty"):
        kernel(np.empty(0), nodes, values, values)
    with pytest.raises(ValueError, match="below"):
        kernel(np.array([0.5]), nodes, values, values)
    with pytest.raises(ValueError, match="finite"):
        kernel(np.array([np.nan]), nodes, values, values)
    with pytest.raises(ValueError, match="same length"):
        kernel(np.array([2.0]), nodes, values[:-1], values)
    duplicated = nodes.copy()
    duplicated[2] = duplicated[1]
    with pytest.raises(ValueError, match="strictly increasing"):
        kernel(np.array([2.0]), duplicated, values, values)


@pytest.mark.parametrize("compatible", [True, False])
def test_opt_in_without_compatible_wheel_uses_python(monkeypatch, compatible):
    before = atomic.henke_dispersion("Cu", [np.nan, 8979.0, np.inf])
    atomic._HENKE_MEMO.clear()
    monkeypatch.setenv("PYRITE_FERRITE_CHANTLER", "1")
    monkeypatch.setattr(chantler, "_supported_runtime", lambda: compatible)
    requests = []

    def missing(**kwargs):
        requests.append(kwargs)
        raise RuntimeError("no compatible wheel")

    monkeypatch.setattr(chantler, "load_native_cpu", missing)
    got = atomic._reflection_henke_dispersion("Cu", [np.nan, 8979.0, np.inf], np)
    _assert_bytes(got, before)
    assert requests == ([{"force": True}] if compatible and BACKEND.name == "cpu" else [])
    assert not any(array.flags.writeable for array in got)


def test_failed_rounding_probe_does_not_change_results(monkeypatch):
    monkeypatch.setenv("PYRITE_FERRITE_CHANTLER", "1")
    launches = []

    def incompatible(query, *_):
        launches.append(query.size)
        return np.zeros_like(query), np.zeros_like(query)

    monkeypatch.setattr(chantler, "_kernel", lambda: incompatible)
    energies = np.linspace(7500.0, 12000.0, 128)
    got = atomic._reflection_henke_dispersion("Cu", energies, np)
    _assert_bytes(got, (xraydb.f1_chantler("Cu", energies), xraydb.f2_chantler("Cu", energies)))
    assert len(launches) == int(BACKEND.name == "cpu")
    second = atomic._reflection_henke_dispersion("Cu", energies + 0.1, np)
    assert len(launches) == int(BACKEND.name == "cpu")
    assert second[0] is not got[0]


@pytest.fixture
def native_launches(native, monkeypatch):
    original = native.materials_chantler_f1f2
    launches = []

    def observe(query, *table):
        launches.append(query.size)
        return original(query, *table)

    monkeypatch.setattr(native, "materials_chantler_f1f2", observe)
    return launches


@pytest.mark.parametrize(
    ("material", "family", "limits"),
    [("cu", (1, 1, 1), (6500.0, 11800.0)), ("mos2", (0, 0, 2), (1700.0, 24000.0))],
)
def test_installed_reflection_tables_match_all_four_arrays(
    native_launches, monkeypatch, material, family, limits
):
    grid = np.linspace(*limits, 2048)
    hkls = [family, tuple(-axis for axis in family)]
    monkeypatch.delenv("PYRITE_FERRITE_CHANTLER", raising=False)
    before = crystal.reflection_coupling_tables(material, hkls, grid, use_henke=True)
    assert not native_launches
    atomic._HENKE_MEMO.clear()
    monkeypatch.setenv("PYRITE_FERRITE_CHANTLER", "1")
    after = crystal.reflection_coupling_tables(material, hkls, grid, use_henke=True)
    _assert_bytes(after, before)
    elements = {"cu": ("Cu",), "mos2": ("Mo", "S")}[material]
    kernel = chantler._kernel() if BACKEND.name == "cpu" else None
    expected = (
        sum(chantler._qualified_table(element, kernel) is not None for element in elements)
        if kernel is not None
        else 0
    )
    assert native_launches.count(grid.size) == expected
    calls = native_launches.copy()
    _assert_bytes(crystal.reflection_coupling_tables(material, hkls, grid, use_henke=True), before)
    assert native_launches == calls


@pytest.mark.skipif(BACKEND.name != "cpu", reason="CPU reflection opt-in")
@pytest.mark.parametrize("use_henke", [False, True])
def test_fixed_segment_cxr_matches_with_or_without_dispatch(
    native_launches, monkeypatch, use_henke
):
    from pyrite.montecarlo import mc_cxr_spectrum
    from tests.montecarlo.spectrum.test_layered_batched_route import (
        HKLS,
        MOS2,
        TILTED_N_HAT,
        _segments,
    )

    segments = _segments(count=64, seed=1831)
    grid = np.arange(500.0, 4000.0, 8.0)
    hkls = HKLS + [tuple(-axis for axis in hkl) for hkl in HKLS]

    def score():
        return mc_cxr_spectrum(
            segments,
            grid,
            crystal="mos2",
            hkl_list=hkls,
            n_hat=TILTED_N_HAT,
            composition=MOS2,
            B_ang2=0.8,
            use_henke=use_henke,
            components=True,
        )

    monkeypatch.delenv("PYRITE_FERRITE_CHANTLER", raising=False)
    want = score()
    assert any(np.any(a > 0) for a in want)
    assert not native_launches
    atomic._HENKE_MEMO.clear()
    monkeypatch.setenv("PYRITE_FERRITE_CHANTLER", "1")

    # Qualify Mo before scoring so the spy counts only spectrum dispatches.
    # With full Henke terms, refraction primes the memo before reflection setup.
    kernel = chantler._kernel() if not use_henke else None
    qualified = kernel is not None and chantler._qualified_table("Mo", kernel) is not None
    native_launches.clear()

    _assert_bytes(score(), want)
    # With full Henke terms, refraction primes the memo before the reflection setup.
    assert bool(native_launches) == (not use_henke and chantler._supported_runtime())
    if native_launches:
        kernel = chantler._kernel()
        qualified = kernel is not None and chantler._qualified_table("Mo", kernel) is not None
        assert native_launches.count(grid.size) == int(qualified)
