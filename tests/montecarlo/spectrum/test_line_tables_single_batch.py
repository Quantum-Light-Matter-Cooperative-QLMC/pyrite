"""Single-batch fast path of ``fill_tables_in_batches`` stays bit-identical.

When the whole reflection set fits in one batch and the built tables already
match the REAL dtype and shape, ``fill_tables_in_batches`` returns the build's
own arrays instead of copying them into preallocated outputs; every other
shape keeps the copying loop. The tables themselves must equal one unbatched
build bit for bit, under both kernel backends.
"""

import numpy as np
import pytest

from pyrite._backend import REAL
from pyrite.materials.crystal import emission_coupling_tables
from pyrite.montecarlo.spectrum.cxr import _kernels, _line_tables
from pyrite.montecarlo.spectrum.cxr._line_tables import fill_tables_in_batches
from tests.helpers.native_parity import assert_same_bits

CRYSTAL = "mos2"
HKLS = [(0, 0, 2), (1, 1, 0), (1, 0, 1), (2, 2, 0), (-2, 3, -1), (0, 0, 4), (3, 1, 0)]


def _build(crystal, hkl_list, grid):
    return lambda batch: emission_coupling_tables(crystal, batch, grid, 0.48, True)


def test_single_batch_returns_the_built_tables():
    n_tab = 16
    built = []

    def build(batch):
        tables = tuple(np.full((len(batch), n_tab), float(i), dtype=np.float64) for i in range(4))
        built.append(tables)
        return tables

    out = fill_tables_in_batches(build, [(1, 1, 1), (2, 0, 0)], n_tab)
    assert len(built) == 1 and built[0][0].shape == (2, n_tab)
    # One batch, matching dtype and shape: the outputs are the build's arrays.
    for got, want in zip(out, built[0], strict=True):
        assert got is want
        assert got.dtype == np.dtype(REAL)


def test_dtype_mismatch_still_copies_into_real_outputs():
    n_tab = 8

    def build(batch):
        return tuple(np.ones((len(batch), n_tab), dtype=np.float32) for _ in range(4))

    out = fill_tables_in_batches(build, [(1, 0, 0), (0, 1, 0)], n_tab)
    assert len(out) == 4
    for table in out:
        assert table.dtype == np.dtype(REAL)
        assert table.shape == (2, n_tab)
        assert_same_bits(table, np.ones((2, n_tab), dtype=np.float64))


def test_empty_hkl_list():
    n_tab = 4

    def build(batch):
        assert len(batch) == 0
        return tuple(np.empty((0, n_tab), dtype=np.float64) for _ in range(4))

    out = fill_tables_in_batches(build, [], n_tab)
    assert len(out) == 4
    for table in out:
        assert table.shape == (0, n_tab)
        assert table.dtype == np.dtype(REAL)


@pytest.mark.parametrize("backend", ["numba", "rust"])
@pytest.mark.parametrize("crystal", ["mos2", "silicon"])
def test_single_batch_equals_forced_multibatch_bits(monkeypatch, backend, crystal):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    grid = np.linspace(1_000.0, 12_000.0, 501)
    n_tab = int(grid.size)
    single = fill_tables_in_batches(_build(crystal, HKLS, grid), HKLS, n_tab)
    # Force one reflection per batch: the copying loop must give the same bits.
    monkeypatch.setattr(_line_tables, "TABLE_BATCH_BYTES", 6 * 8 * n_tab)
    multi = fill_tables_in_batches(_build(crystal, HKLS, grid), HKLS, n_tab)
    assert len(single) == len(multi) == 4
    for a, b in zip(single, multi, strict=True):
        assert a.shape == (len(HKLS), n_tab) and a.dtype == np.dtype(REAL)
        assert_same_bits(a, b)


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_reflection_tables_equal_full_emission_call(monkeypatch, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    grid = np.linspace(1_000.0, 12_000.0, 501)
    got = _kernels._reflection_tables(CRYSTAL, HKLS, grid, 0.48, True)
    want = emission_coupling_tables(CRYSTAL, HKLS, grid, 0.48, True)
    assert len(got) == len(want) == 4
    for a, b in zip(got, want, strict=True):
        assert a.shape == (len(HKLS), grid.size)
        assert_same_bits(a, b)
