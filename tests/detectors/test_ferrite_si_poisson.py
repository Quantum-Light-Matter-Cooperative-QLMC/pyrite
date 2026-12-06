"""Qualification of the private silicon expectation kernel against PyRITE."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._grid_semantics import is_uniform_grid
from pyrite._native_cpu import load_native_cpu
from pyrite.detectors import _si_sensor, eaglexo_response, timepix_response


@pytest.fixture
def native_expected():
    if os.environ.get("PYRITE_REQUIRE_FERRITE_SI_POISSON") != "1":
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    kernel = native.si_poisson_expected
    compiled = import_module(kernel.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if os.environ.get("PYRITE_REQUIRE_FERRITE_SI_POISSON") == "1":
        # The forced CI test receives the installed wheel's sole PYTHONPATH entry.
        wheel_site = Path(os.environ["PYTHONPATH"]).resolve()
        assert Path(compiled.__file__).resolve().is_relative_to(wheel_site)
    return kernel


def _assert_bits(actual, reference):
    assert actual.dtype == reference.dtype
    np.testing.assert_array_equal(actual.view(np.uint64), reference.view(np.uint64))


@pytest.mark.parametrize(
    ("grid", "uniform"),
    [
        pytest.param(np.array([0.5, 1.5]), True, id="two-nodes"),
        pytest.param(np.linspace(0.0, 1024.0, 513), True, id="uniform"),
        pytest.param(np.linspace(1600.0, 1600.01, 401), True, id="roundoff-jitter"),
        pytest.param(np.geomspace(100.0, 30_000.0, 512), False, id="log-grid"),
        pytest.param(np.array([0.25, 4.25, 12.25]), False, id="reflected-edges"),
    ],
)
def test_grid_expectations(native_expected, grid, uniform):
    assert is_uniform_grid(grid) == uniform
    density = np.random.default_rng(341).uniform(-0.25, 2.0, size=grid.size)
    exposure = 0.75
    reference = _si_sensor._poisson_expected(grid, density, exposure)
    _assert_bits(native_expected(grid, density, exposure), reference)


@pytest.mark.parametrize(
    ("steps", "uniform"),
    [
        ([999_999_991, 999_999_991, 1_000_000_008], False),
        ([999_999_991, 1_000_000_008, 1_000_000_008], True),
        ([999_999_990, 999_999_990, 1_000_000_007, 1_000_000_007], False),
        ([999_999_992, 999_999_992, 1_000_000_009, 1_000_000_009], True),
    ],
)
def test_median_resolves_uniformity_threshold(native_expected, steps, uniform):
    grid = 1.0 + np.r_[0, np.cumsum(steps)] * np.spacing(1.0)
    assert is_uniform_grid(grid) == uniform
    density = np.ones(grid.size)
    _assert_bits(
        native_expected(grid, density, 1.0),
        _si_sensor._poisson_expected(grid, density, 1.0),
    )


def test_reflected_edges_and_clipping(native_expected):
    grid = np.array([0.25, 4.25, 12.25])
    # Edges are [-1.75, 2.25, 8.25, 16.25]. Neither end is clamped.
    _assert_bits(native_expected(grid, np.ones(3), 1.0), np.array([4.0, 6.0, 8.0]))
    _assert_bits(
        native_expected(grid, np.array([-0.0, -2.0, 3.0]), 0.5),
        np.array([0.0, 0.0, 12.0]),
    )
    _assert_bits(
        native_expected(grid, np.array([-2.0, 0.0, 3.0]), -0.5),
        np.array([4.0, 0.0, 0.0]),
    )


def test_nonfinite_rates_and_extreme_spacings(native_expected):
    largest = np.finfo(float).max
    cases = [
        (np.linspace(1.0, 4.0, 4), np.array([np.nan, np.inf, -np.inf, 0.0])),
        (np.array([-largest, 0.0, largest]), np.ones(3)),
        (np.array([0.0, 1e-320, 2e-320, 3e-320]), np.ones(4)),
    ]
    for grid, density in cases:
        with np.errstate(over="ignore", invalid="ignore"):
            reference = _si_sensor._poisson_expected(grid, density, 1.0)
        actual = native_expected(grid, density, 1.0)
        missing = np.isnan(reference)
        np.testing.assert_array_equal(np.isnan(actual), missing)
        _assert_bits(actual[~missing], reference[~missing])


@pytest.mark.parametrize(
    ("grid", "density", "message"),
    [
        ([1.0], [1.0], "energy grid must be 1-D"),
        ([[1.0, 2.0]], [[1.0, 1.0]], "energy grid must be 1-D"),
        ([1.0, np.nan, 3.0], [1.0, 1.0, 1.0], "finite and strictly increasing"),
        ([1.0, np.inf], [1.0, 1.0], "finite and strictly increasing"),
        ([2.0, 1.0], [1.0, 1.0], "finite and strictly increasing"),
        ([1.0, 1.0], [1.0, 1.0], "finite and strictly increasing"),
        ([1.0, 2.0], [1.0], "detected density shape"),
        ([1.0, 2.0], [[1.0, 1.0]], "detected density shape"),
        ([1.0, 2.0], 1.0, "detected density shape"),
    ],
)
def test_invalid_grid_or_shape(native_expected, grid, density, message):
    grid, density = np.asarray(grid), np.asarray(density)
    for expected in (_si_sensor._poisson_expected, native_expected):
        with pytest.raises(ValueError, match=message):
            expected(grid, density, 1.0)


@pytest.mark.parametrize(
    ("module", "kwargs"),
    [(timepix_response, {}), (eaglexo_response, {"add_read_dark": True})],
)
def test_seeded_acquisition(native_expected, monkeypatch, module, kwargs):
    grid = np.geomspace(100.0, 30_000.0, 512)
    density = np.linspace(-0.25, 2.0, grid.size)
    baseline_rng = np.random.default_rng(341)
    counts, means = module.poisson_counts(grid, density, 0.75, rng=baseline_rng, **kwargs)

    # Substitute only the expectation while using the real acquisition caller.
    monkeypatch.setattr(_si_sensor, "_poisson_expected", native_expected)
    native_rng = np.random.default_rng(341)
    native_counts, native_means = module.poisson_counts(
        grid, density, 0.75, rng=native_rng, **kwargs
    )
    _assert_bits(native_counts, counts)
    _assert_bits(native_means, means)
    assert native_rng.bit_generator.state == baseline_rng.bit_generator.state
