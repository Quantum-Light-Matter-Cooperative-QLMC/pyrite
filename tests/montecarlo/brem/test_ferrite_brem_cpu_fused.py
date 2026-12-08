"""Installed Ferrite scoring through the covered CPU BremsLib boundary.

Validation: bremslib-angular-model, segment-escape-average, dielectric-suppression
"""

import os
from functools import partial
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from inspect import isbuiltin
from pathlib import Path

import numpy as np
import pytest

from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum import _brem_cpu_fused as fused
from pyrite.montecarlo.spectrum import brem
from pyrite.montecarlo.spectrum.brem_bremslib import stage_bremslib_table
from tests.montecarlo.brem.test_brem_cpu_fused import _case, _table

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the fused reducer uses float64 CPU arrays",
)

# Cross-platform libm can round exp/expm1/hypot differently. Each spectrum or
# band is a fixed-order reduction of positive terms with identical support.
_RTOL = 128 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_BREM_SITE")
    extension = import_module("_pyrite_ferrite") if site else pytest.importorskip("_pyrite_ferrite")
    compiled = import_module(extension.abi_version.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    assert isbuiltin(extension.brem_accumulate)
    return extension


@pytest.fixture(scope="module")
def tables():
    return {"C": _table(6), "N": _table(7)}


@pytest.mark.parametrize("band", [False, True], ids=["spectrum", "band"])
@pytest.mark.parametrize("layered", [False, True], ids=["slab", "layered"])
@pytest.mark.parametrize("grid_nodes", [18, 153], ids=["narrow", "wide"])
def test_ferrite_fused_scores_real_caller(native, tables, monkeypatch, band, layered, grid_nodes):
    segments, kwargs = _case(tables, layered=layered, plasma=30.0 if layered else 0.0, band=False)
    first = tables["C"].minimum_incident_energy_keV
    last = tables["C"].maximum_incident_energy_keV
    segments["E_keV"][:2] = [first, last]
    tip = last * 1e3
    segments["E_repr_keV"][:2] = segments["E_keV"][:2]
    # Include an incident-table knot, the held top node and all three
    # float64 positions around the kinematic tip in both grid widths.
    photons = np.r_[
        np.geomspace(800.0, 150_000.0, grid_nodes),
        tip - 50.0,
        np.nextafter(tip, 0.0),
        tip,
        np.nextafter(tip, np.inf),
        210_000.0,
    ]
    q = np.gradient(photons)
    q[::7] = 0.0
    if band:
        kwargs["electron_band_weights"] = q
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    monkeypatch.delenv("PYRITE_FERRITE_BREM", raising=False)
    monkeypatch.delenv("PYRITE_FERRITE_BREM_THREADS", raising=False)
    expected = brem.mc_brem_spectrum(segments, photons, **kwargs)
    original = native.brem_accumulate
    sizes = []

    def record(rows, weight, energy, layer_mu, table, out, band_weights, **options):
        sizes.append(
            (rows[0].size, layer_mu.shape[0], band_weights is not None, options.get("threads"))
        )
        return original(rows, weight, energy, layer_mu, table, out, band_weights, **options)

    monkeypatch.setattr(native, "brem_accumulate", record)
    monkeypatch.setenv("PYRITE_FERRITE_BREM", "1")
    monkeypatch.setattr(fused, "FUSED_ROW_BLOCK", 17)
    actual = brem.mc_brem_spectrum(segments, photons, **kwargs)
    # Crossing the layer boundary splits one input segment.
    last_block = 7 if layered else 6
    assert sizes == [(n, 2 if layered else 1, band, None) for n in (17, 17, 17, last_block)]
    assert np.any(expected > 0.0)
    np.testing.assert_array_equal(actual == 0.0, expected == 0.0)
    np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=0.0)
    integrated = np.sum if band else lambda spectrum: np.dot(spectrum, q)
    np.testing.assert_allclose(integrated(actual), integrated(expected), rtol=_RTOL, atol=0.0)
    if not band:
        assert np.all(actual[-4:-2] > 0.0)
        np.testing.assert_array_equal(actual[-2:], 0.0)

    for threads in ("2", "4"):
        sizes.clear()
        monkeypatch.setenv("PYRITE_FERRITE_BREM_THREADS", threads)
        parallel = brem.mc_brem_spectrum(segments, photons, **kwargs)
        assert sizes == [
            (n, 2 if layered else 1, band, int(threads)) for n in (17, 17, 17, last_block)
        ]
        assert parallel.tobytes() == actual.tobytes()

    sizes.clear()
    monkeypatch.setattr(fused, "FUSED_ROW_BLOCK", 1 << 16)
    combined = brem.mc_brem_spectrum(segments, photons, **kwargs)
    assert sizes == [(51 + last_block, 2 if layered else 1, band, 4)]
    assert combined.tobytes() == actual.tobytes()

    for options in ({"_narrow_grain": 1}, {"_narrow_grain": 6}, {"_pooled": True}):
        monkeypatch.setattr(native, "brem_accumulate", partial(record, **options))
        for block in (17, 1 << 16):
            monkeypatch.setattr(fused, "FUSED_ROW_BLOCK", block)
            for threads in ("1", "2", "4"):
                monkeypatch.setenv("PYRITE_FERRITE_BREM_THREADS", threads)
                experimental = brem.mc_brem_spectrum(segments, photons, **kwargs)
                assert experimental.tobytes() == actual.tobytes()


@pytest.mark.parametrize("band", [False, True], ids=["spectrum", "band"])
def test_ferrite_adds_to_existing_output_on_unordered_nodes(native, tables, monkeypatch, band):
    staged = [stage_bremslib_table(table) for table in tables.values()]
    energies = np.array([10.0, 20.0, 50.0])
    angles = np.array([0.35, -0.25, 1.0])
    paths = np.arange(6, dtype=float).reshape(3, 2)
    weights = np.array([[1.0, 2.0, 9.0], [3.0, 7.0, 0.1]]) * 1e13
    photons = np.array([10_000.0, -1.0, 55_000.0, 0.0, 1500.0])
    mu = np.array([[0.0, 0.0, 0.0, 0.0, 0.005], [0.001, 0.0, 0.0, 0.0, 0.008]])
    q = np.array([1.0, 0.0, 1.0, 0.0, 2.0]) if band else None
    initial = np.arange(1, (energies.size if band else photons.size) + 1) * 1e-18

    def accumulated(flag):
        monkeypatch.setenv("PYRITE_FERRITE_BREM", flag)
        backing = np.zeros((initial.size, 2))
        out = backing[:, 0] if flag == "1" else np.zeros(initial.size)
        out[:] = initial
        for _ in range(2):
            fused.accumulate_bremslib_fused(
                staged, weights, energies, angles, paths, paths + 0.01, mu, photons,
                out, plasma_eV=30.0, band_weights=q,
            )  # fmt: skip
        return out

    expected = accumulated("0")
    actual = accumulated("1")
    np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=0.0)
    if not band:
        np.testing.assert_array_equal(actual[[1, 2, 3]], initial[[1, 2, 3]])


def test_forced_ferrite_missing_reducer_fails_closed(native, tables, monkeypatch):
    segments, kwargs = _case(tables, layered=False, plasma=0.0, band=False)
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    monkeypatch.setenv("PYRITE_FERRITE_BREM", "1")
    monkeypatch.delattr(native, "brem_accumulate")
    with pytest.raises(RuntimeError, match="wheel with BremsLib kernels"):
        brem.mc_brem_spectrum(segments, np.array([1000.0, 2000.0]), **kwargs)


@pytest.mark.parametrize("band", [False, True], ids=["spectrum", "band"])
@pytest.mark.parametrize(
    ("nodes", "order"),
    [(253, "sorted"), (253, "reversed"), (0, "empty"), (24, "sorted"), (24, "reversed")],
)
def test_native_tiles_preserve_prefill_and_row_order(native, tables, band, nodes, order):
    staged = [stage_bremslib_table(table) for table in tables.values()]
    energies = np.resize([10.0, 20.0, 50.0], 257)
    paths = np.linspace(0.0, 12.0, 2 * energies.size).reshape(-1, 2)
    weights = (1.0 + paths.T.copy()) * 1e13
    photons = np.r_[-1.0, 0.0, np.linspace(1500.0, 50_000.0, nodes), 55_000.0]
    if order == "reversed":
        photons = photons[::-1].copy()
    elif order == "empty":
        photons = photons[:0]
    mu = np.linspace(0.001, 0.01, 2 * photons.size).reshape(2, -1)
    q = np.linspace(0.0, 2.0, photons.size) if band else None
    table = (
        np.array([s.nominal_reduced_energy for s in staged]),
        np.array([s.table.atomic_number for s in staged], dtype=np.float64),
        30.0,
    )
    rows = fused._staged_rows(staged, energies, paths[:, 0] / 12, paths, paths + 0.01, 2, 30.0)
    initial = np.arange(1, (energies.size if band else photons.size) + 1) * 1e-18
    serial = initial.copy()
    hints = bool(np.all(photons[1:] >= photons[:-1]))
    if band:
        positive = np.searchsorted(photons, 0.0, side="right") if hints else 0
        numba = initial.copy()
        fused._band_rows(rows, weights, q, photons, mu, table, numba, hints, positive)
    elif hints and photons.size - 2 >= 2 * fused._PHOTON_TILE:
        numba = initial.copy()
        fused._spectrum_photon_tiles(rows, weights, photons, mu, table, 2, numba)
    else:
        numba = initial.copy()
        fused._spectrum_tile(rows, weights, 0, energies.size, photons, mu, table, numba)

    native.brem_accumulate(rows, weights, photons, mu, table, serial, q)
    np.testing.assert_allclose(serial, numba, rtol=_RTOL, atol=0.0)
    if photons.size and not band:
        inactive = (photons <= 0.0) | (photons > energies.max() * 1e3)
        np.testing.assert_array_equal(serial[inactive], initial[inactive])
    if not photons.size:
        assert serial.tobytes() == initial.tobytes()
    for threads in (1, 2, 4):
        for options in (
            {},
            {"_narrow_grain": 1},
            {"_narrow_grain": 6},
            {"_pooled": True},
            {"_pooled": True, "_inline_cells_per_lane": 4096},
            {"_narrow_grain": 6, "_pooled": True, "_inline_cells_per_lane": 4096},
        ):
            actual = initial.copy()
            native.brem_accumulate(
                rows, weights, photons, mu, table, actual, q, threads=threads, **options
            )
            assert actual.tobytes() == serial.tobytes()
