"""Qualify Ferrite's private tabulated detector kernels against PyRITE."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.detectors._tabulated import TabulatedEfficiency

CURVE = TabulatedEfficiency((40.0, 50.0, 100.0, 300.0), (0.42, -0.0, 0.15, 0.91))


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_TABULATED_SITE")
    if site is None:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    assert native is not None
    compiled = import_module(native.detectors_tabulated_call.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site is not None:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return native


def _interpolate(native, query, curve=CURVE):
    return native.detectors_tabulated_call(
        np.asarray(query, dtype=np.float64, order="C"),
        np.asarray(curve.energy_eV),
        np.asarray(curve.value),
    )


def test_knots_endpoints_and_outside_band(native):
    knots = np.asarray(CURVE.energy_eV)
    queries = np.r_[
        knots,
        -np.inf,
        np.nextafter(knots[0], -np.inf),
        np.nextafter(knots[-1], np.inf),
        np.inf,
        np.nan,
    ]

    actual = _interpolate(native, queries)
    expected = CURVE(queries)
    assert actual[:-1].tobytes() == expected[:-1].tobytes()
    assert np.isnan(actual[-1])
    np.testing.assert_array_equal(
        native.detectors_tabulated_covers(queries, *CURVE.band_eV),
        CURVE.covers(queries),
        strict=True,
    )


@pytest.mark.parametrize("query", [80.0, np.nan, np.empty((2, 0)), np.empty((0, 3))])
def test_scalar_and_empty_shapes(native, query):
    actual = _interpolate(native, query)
    np.testing.assert_array_equal(actual, np.asarray(CURVE(query)), strict=True)
    queries = np.asarray(query)
    np.testing.assert_array_equal(
        native.detectors_tabulated_covers(queries, *CURVE.band_eV),
        np.asarray(CURVE.covers(query)),
        strict=True,
    )


@pytest.mark.parametrize("order", ["C", "F", "strided"])
def test_shaped_interior_matches_numpy(native, order):
    rng = np.random.default_rng(1754)
    curve = TabulatedEfficiency(
        tuple(np.r_[40.0, np.cumsum(rng.uniform(0.1, 20.0, 79)) + 40.0]),
        tuple(rng.random(80)),
    )
    query = rng.uniform(20.0, 900.0, (32, 16))
    if order == "F":
        query = np.asfortranarray(query)
    if order == "strided":
        query = query[::-2, ::2]

    actual = _interpolate(native, query, curve)
    expected = curve(query)
    # Single-digit ulp differences can arise from NumPy's platform-specific
    # contraction of slope * delta + value. The efficiency scale is [0, 1].
    np.testing.assert_allclose(actual, expected, atol=2 * np.finfo(float).eps, rtol=0, strict=True)
    np.testing.assert_array_equal(
        native.detectors_tabulated_covers(np.ascontiguousarray(query), *curve.band_eV),
        curve.covers(query),
        strict=True,
    )


def test_rejects_malformed_buffers(native):
    nodes = np.asarray(CURVE.energy_eV)
    values = np.asarray(CURVE.value)
    with pytest.raises(ValueError, match="equal-length"):
        native.detectors_tabulated_call(np.arange(3.0), nodes, values[:-1])
    with pytest.raises(ValueError, match="C-contiguous"):
        native.detectors_tabulated_call(np.arange(6.0)[::2], nodes, values)
    with pytest.raises(ValueError, match="C-contiguous"):
        native.detectors_tabulated_covers(np.arange(6.0)[::2], *CURVE.band_eV)
