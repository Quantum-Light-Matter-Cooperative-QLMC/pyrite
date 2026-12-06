"""Qualification of the archived serial CPU cell integrator."""

import os
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.transport._dielectric_cell_qualification import cell_moments_batch
from pyrite.montecarlo.transport.dielectric_radiative import dielectric_scale_eV
from pyrite.montecarlo.transport.hard_radiative import build_radiative_partition
from tests.montecarlo.cascades.test_dielectric_radiative import table  # noqa: F401

_FLAG = "PYRITE_FERRITE_DIELECTRIC_CELLS"


@pytest.fixture(scope="module")
def caller_cells(table):  # noqa: F811
    batches = []
    for energy in (30e6, 50e6, 100e6):
        for cutoff in (500.0, 1e4, 1e5):
            for plasma in (0.0, 31.05, 80.0):
                partition = build_radiative_partition(
                    table, energy, cutoff, plasma_energy_eV=plasma
                )
                grid, chi = partition.photon_grid_eV, partition.scaled_sdcs_mb
                scale = np.full(grid.size - 1, dielectric_scale_eV(energy, plasma))
                batches.append(np.column_stack((grid[:-1], grid[1:], chi[:-1], chi[1:], scale)))
    return np.concatenate(batches)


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


def test_forced_native_parity(monkeypatch, caller_cells):
    site = os.getenv("PYRITE_TEST_FERRITE_DIELECTRIC_SITE")
    if not site and find_spec("_pyrite_ferrite") is None:
        pytest.skip("optional pyrite-ferrite wheel is absent")
    native = load_native_cpu(force=True)
    if site:
        assert Path(native.__file__).resolve().is_relative_to(Path(site).resolve())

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
        native.dielectric_cell_moments_batch(np.empty((2, 4)))
