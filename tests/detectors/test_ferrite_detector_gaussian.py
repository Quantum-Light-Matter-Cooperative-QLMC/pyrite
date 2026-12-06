"""Qualify the optional Ferrite float64 uniform-grid filter against SciPy."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from pyrite._native_cpu import load_native_cpu
from pyrite.detectors.response import convolve_detector

EPS = np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native_filter():
    site = os.environ.get("PYRITE_TEST_FERRITE_DETECTOR_GAUSSIAN_SITE")
    if site is None:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    assert native is not None
    compiled = import_module(native.detector_gaussian_filter.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site is not None:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return native.detector_gaussian_filter


@pytest.mark.parametrize(("length", "sigma"), [(17, 0.8), (7, 12.0)])
def test_impulses_match_current_detector_and_lose_edge_mass(native_filter, length, sigma):
    energy = 100.0 + np.arange(length)
    values = np.zeros((3, length))
    values[[0, 1, 2], [0, length // 2, length - 1]] = 1.0
    fwhm = sigma * (2.0 * np.sqrt(2.0 * np.log(2.0)))
    expected = convolve_detector(energy, values, fwhm)
    actual = native_filter(values, sigma)

    assert actual.shape == values.shape
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=64 * EPS, atol=0)
    np.testing.assert_array_equal(actual[0], actual[-1, ::-1])
    np.testing.assert_array_equal(actual[1], actual[1, ::-1])
    assert 0 < actual[0].sum() < actual[1].sum()
    assert actual[0].sum() < 1.0


@pytest.mark.parametrize("radius", [1, 5, 8, 9])
def test_radius_rounding_changes_exact_support(native_filter, radius):
    boundary = (radius - 0.5) / 4
    # At the first boundary the immediately preceding float still rounds up
    # in the addition, so step back twice to straddle the actual operation.
    below = np.nextafter(np.nextafter(boundary, 0.0), 0.0)
    values = np.zeros(25)
    values[12] = 1.0
    for sigma, support in [(below, radius - 1), (boundary, radius)]:
        actual = native_filter(values, sigma)
        expected = gaussian_filter1d(values, sigma, mode="constant", cval=0.0)
        np.testing.assert_array_equal(np.flatnonzero(actual), np.arange(12 - support, 13 + support))
        np.testing.assert_allclose(actual, expected, rtol=64 * EPS, atol=0)


@pytest.mark.parametrize("shape", [(4096,), (4, 79), (2, 3, 41), (0, 7), (2, 0)])
def test_batch_matches_scipy(native_filter, shape):
    rng = np.random.default_rng(1749)
    values = rng.uniform(-1.0, 1.0, size=shape)
    expected = gaussian_filter1d(values, 3.2, mode="constant", cval=0.0)
    actual = native_filter(values, 3.2)
    # Cancellation in signed spectra makes absolute error the meaningful
    # bound near zero. With 13 tap pairs, 64 eps covers weight and sum rounding.
    np.testing.assert_allclose(actual, expected, rtol=64 * EPS, atol=64 * EPS, strict=True)


def test_radius_zero_preserves_samples_bitwise(native_filter):
    values = np.array([0.0, -0.0, 2.0, -1.0, np.inf, -np.inf])
    actual = native_filter(values, 0.1)
    expected = gaussian_filter1d(values, 0.1, mode="constant", cval=0.0)
    assert actual.tobytes() == expected.tobytes() == values.tobytes()
    assert not np.shares_memory(actual, values)


def test_nonfinite_samples_keep_the_scipy_footprint(native_filter):
    values = np.ones(32)
    values[[0, 12, 25]] = [np.nan, np.inf, -np.inf]
    actual = native_filter(values, 1.0)
    expected = gaussian_filter1d(values, 1.0, mode="constant", cval=0.0)
    np.testing.assert_allclose(actual, expected, rtol=64 * EPS, atol=0)


@pytest.mark.parametrize("sigma", [np.nan, np.inf, -1.0, 2.0**27])
def test_rejects_invalid_or_oversized_sigma(native_filter, sigma):
    with pytest.raises(ValueError, match=r"sigma|radius"):
        native_filter(np.ones(4), sigma)


def test_rejects_noncontiguous_or_scalar_input(native_filter):
    with pytest.raises(ValueError, match="C-contiguous"):
        native_filter(np.ones(8)[::2], 1.0)
    with pytest.raises(ValueError, match="axis"):
        native_filter(np.array(1.0), 1.0)
