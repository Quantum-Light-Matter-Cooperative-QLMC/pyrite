"""Qualification of the archived serial CPU cell integrator."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from importlib.util import find_spec
from inspect import isbuiltin
from pathlib import Path

import numpy as np
import pytest
from numba import config

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.transport import _dielectric_cell_qualification
from pyrite.montecarlo.transport._dielectric_cell_qualification import cell_moments_batch
from pyrite.montecarlo.transport._jit_radiative import radiative_moments_scalar
from pyrite.montecarlo.transport.dielectric_radiative import dielectric_scale_eV
from pyrite.montecarlo.transport.hard_radiative import build_radiative_partition
from pyrite.xsgen._errors import TableNotFoundError
from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables
from tests.montecarlo.cascades.test_dielectric_radiative import table  # noqa: F401

_FLAG = "PYRITE_FERRITE_DIELECTRIC_CELLS"


def _pack_cells(partition):
    grid, chi = partition.photon_grid_eV, partition.scaled_sdcs_mb
    scale = dielectric_scale_eV(partition.incident_energy_eV, partition.plasma_energy_eV)
    return np.column_stack((grid[:-1], grid[1:], chi[:-1], chi[1:], np.full(grid.size - 1, scale)))


@pytest.fixture(scope="module")
def caller_cells(table):  # noqa: F811
    batches = []
    for energy in (30e6, 50e6, 100e6):
        for cutoff in (500.0, 1e4, 1e5):
            for plasma in (0.0, 31.05, 80.0):
                partition = build_radiative_partition(
                    table, energy, cutoff, plasma_energy_eV=plasma
                )
                batches.append(_pack_cells(partition))
    return np.concatenate(batches)


@pytest.fixture(scope="module")
def native_dielectric():
    site = os.getenv("PYRITE_TEST_FERRITE_DIELECTRIC_SITE")
    if not site and find_spec("_pyrite_ferrite") is None:
        pytest.skip("optional pyrite-ferrite wheel is absent")
    native = load_native_cpu(force=True)
    kernel = native.dielectric_cell_moments_batch
    assert isbuiltin(kernel)
    compiled = import_module(kernel.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site:
        assert not config.DISABLE_JIT
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return native


@pytest.fixture(scope="module")
def released_si():
    try:
        return load_bremsstrahlung_tables(["Si"])["Si"]
    except TableNotFoundError as exc:
        if os.getenv("PYRITE_TEST_FERRITE_DIELECTRIC_SITE"):
            raise
        pytest.skip(f"released BremsLib table is absent: {exc}")


def test_default_batch(monkeypatch):
    monkeypatch.delenv(_FLAG, raising=False)
    # Strided inputs are normalized before dispatch.
    cells = np.zeros((3, 10))[:, ::2]
    cells[:] = [[0, 2, 1, 2, 0], [2, 2, 3, 4, 5], [3, 2, 3, 4, 0]]
    expected = np.array([[0, 3], [0, 0], [0, 0]], dtype=np.float64)
    assert cell_moments_batch(cells).tobytes() == expected.tobytes()
    assert cell_moments_batch(np.empty((0, 5))).shape == (0, 2)
    with pytest.raises(ValueError, match="shape"):
        cell_moments_batch(np.zeros((5,)))


def test_forced_batch_without_wheel(monkeypatch):
    if find_spec("_pyrite_ferrite") is not None:
        pytest.skip("optional wheel is installed")
    monkeypatch.setenv(_FLAG, "1")
    with pytest.raises(RuntimeError, match="pyrite-ferrite"):
        cell_moments_batch(np.empty((0, 5)))


def test_forced_native_parity(native_dielectric, monkeypatch, caller_cells):
    edges = np.array(
        [
            [0, 1, 5, 1.5, 0],  # Vacuum infrared sentinel
            [1, 1, 5, 1.5, 100],  # Zero width
            [2, 1, 5, 1.5, 0],  # Reversed
            [0, 0.01, 5, 1.5, 100],  # Taylor, k/a << 1
            [0, 9.999999, 5, 1.5, 100],  # Below the branch
            [0, 10, 5, 1.5, 100],  # At the branch
            [8, 8.000008, 2, 2, 100],  # Narrow Taylor cell
            [20, 20.00002, 2, 2, 100],  # Narrow primitive differences
            [1e6, 1e8, 5, 1.5, 100],  # k/a >> 1
        ]
    )
    cells = np.concatenate((edges, caller_cells))
    monkeypatch.delenv(_FLAG, raising=False)
    expected = cell_moments_batch(cells)

    def forbid_fallback(*_args):
        pytest.fail("forced Ferrite dispatch used the Numba fallback")

    monkeypatch.setattr(
        _dielectric_cell_qualification, "_numba_cell_moments_batch", forbid_fallback
    )
    monkeypatch.setenv(_FLAG, "1")
    actual = cell_moments_batch(cells)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float64
    assert actual[:3].tobytes() == expected[:3].tobytes()
    zero = expected == 0.0
    assert actual[zero].tobytes() == expected[zero].tobytes()
    # Primitive subtraction amplifies libm rounding in narrow cells. Bound that
    # fixture separately so it does not relax parity on the regular cells.
    np.testing.assert_allclose(actual[7], expected[7], rtol=2e-8, atol=0)
    regular = np.arange(cells.shape[0]) != 7
    np.testing.assert_allclose(actual[regular], expected[regular], rtol=2e-11, atol=0)
    assert cell_moments_batch(np.empty((0, 5))).shape == (0, 2)
    with pytest.raises(ValueError, match="five columns"):
        native_dielectric.dielectric_cell_moments_batch(np.empty((2, 4)))


@pytest.mark.parametrize(("cutoff", "plasma"), [(617.0, 0.0), (617.0, 31.05), (31.7e6, 31.05)])
def test_released_si_partition_moments(native_dielectric, released_si, monkeypatch, cutoff, plasma):
    # Off-table energy exercises interpolation of both incident rows and their
    # photon endpoints. A cutoff at the beam energy leaves no hard photons.
    energy = 31.7e6
    partition = build_radiative_partition(released_si, energy, cutoff, plasma_energy_eV=plasma)
    cells = _pack_cells(partition)
    monkeypatch.setenv(_FLAG, "1")
    moments = cell_moments_batch(cells)
    soft = cells[:, 1] <= cutoff
    assert np.any(cells[:, 1] == cutoff)

    cm2_per_mb = 1e-27 * released_si.atomic_number**2
    hard_cells = np.zeros_like(partition.hard_cell_cs_cm2)
    hard_cells[~soft] = cm2_per_mb * moments[~soft, 0]
    np.testing.assert_array_equal(hard_cells == 0.0, partition.hard_cell_cs_cm2 == 0.0)
    # These cells share staged inputs with the host; allow primitive
    # subtraction to amplify platform libm rounding, as in the regular fixture.
    np.testing.assert_allclose(hard_cells, partition.hard_cell_cs_cm2, rtol=2e-11, atol=0.0)

    actual = cm2_per_mb * np.array(
        [moments[soft, 1].sum(), moments[~soft, 0].sum(), moments[~soft, 1].sum()]
    )
    np.testing.assert_allclose(
        actual,
        [
            partition.soft_stopping_cs_eV_cm2,
            partition.hard_rate_cs_cm2,
            partition.hard_stopping_cs_eV_cm2,
        ],
        rtol=2e-11,
        atol=0.0,
    )
    compiled = radiative_moments_scalar(
        released_si.incident_energy_keV,
        released_si.nominal_reduced_energy,
        released_si.top_reduced_energy,
        released_si.scaled_sdcs_mb,
        released_si.atomic_number,
        energy,
        cutoff,
        plasma,
    )
    # Compiled transport independently interpolates the table; retain the
    # host/compiled caller budget from test_dielectric_radiative.py.
    np.testing.assert_allclose(actual, compiled, rtol=2e-6, atol=0.0)
