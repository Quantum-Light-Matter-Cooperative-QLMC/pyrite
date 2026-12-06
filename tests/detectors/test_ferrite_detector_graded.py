"""Qualify the optional Ferrite detector response on nonuniform grids."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from pyrite._grid_semantics import node_bin_edges_and_widths
from pyrite._native_cpu import load_native_cpu
from pyrite.detectors.response import (
    _FWHM_PER_SIGMA,
    _ferrite_convolve_graded,
    _graded_response_kernel,
    convolve_detector,
)

EPS = np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native_graded():
    site = os.environ.get("PYRITE_TEST_FERRITE_DETECTOR_GRADED_SITE")
    if site is None:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    for fn in (native.detector_graded_kernel, native.detector_graded_outside_mass):
        compiled = import_module(fn.__module__)
        assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
        if site is not None:
            assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return native


@pytest.mark.parametrize("sigma", [0.37, 92.0, 5000.0])
def test_graded_kernel_matches_source_weights(native_graded, sigma):
    energy = np.geomspace(120.0, 8700.0, 97)
    _, widths = node_bin_edges_and_widths(energy)
    actual = native_graded.detector_graded_kernel(energy, widths, sigma)
    expected = _graded_response_kernel(energy, widths, sigma)
    assert actual.dtype == np.float64
    # Rust/libm and NumPy's vector exponential can differ in their final bits.
    np.testing.assert_allclose(actual, expected, rtol=8 * EPS, atol=np.finfo(float).tiny)
    np.testing.assert_array_equal(actual.diagonal(), expected.diagonal())


@pytest.mark.parametrize("sigma", [0.5, 93.0, 10000.0])
def test_batch_matches_numpy_and_scores_window_losses(native_graded, sigma):
    energy = np.geomspace(200.0, 14000.0, 151)
    edges, widths = node_bin_edges_and_widths(energy)
    values = np.zeros((2, 2, energy.size))
    values[0, 0, 0] = 2.0 / widths[0]
    values[0, 1, -1] = 3.0 / widths[-1]
    values[1, 0] = np.random.default_rng(1768).random(energy.size)
    expected, (low_expected, high_expected) = convolve_detector(
        energy, values, sigma * _FWHM_PER_SIGMA, return_outside=True
    )
    actual, (low, high) = _ferrite_convolve_graded(
        energy, values, sigma * _FWHM_PER_SIGMA, return_outside=True
    )
    assert actual.shape == values.shape
    assert low.shape == high.shape == values.shape[:-1]
    np.testing.assert_allclose(actual, expected, rtol=64 * EPS, atol=np.finfo(float).tiny)
    # Sequential Rust accumulation and NumPy's pairwise reduction differ.
    np.testing.assert_allclose(low, low_expected, rtol=energy.size * EPS, atol=0)
    np.testing.assert_allclose(high, high_expected, rtol=energy.size * EPS, atol=0)
    np.testing.assert_array_equal(actual[1, 1], 0.0)
    assert low[1, 1] == high[1, 1] == 0.0
    assert low[0, 0] == pytest.approx(2.0 * ndtr((edges[0] - energy[0]) / sigma))
    assert high[0, 1] == pytest.approx(3.0 * ndtr((energy[-1] - edges[-1]) / sigma))


def test_scalar_losses_and_resolved_line_normalization(native_graded):
    energy = np.linspace(0.0, 1.0, 257) ** 1.1 * 100.0 + 100.0
    _, widths = node_bin_edges_and_widths(energy)
    values = np.zeros_like(energy)
    values[128] = 1.0 / widths[128]
    fwhm = 4.0 * _FWHM_PER_SIGMA
    blurred, (low, high) = _ferrite_convolve_graded(energy, values, fwhm, return_outside=True)
    expected, losses = convolve_detector(energy, values, fwhm, return_outside=True)
    assert isinstance(low, float) and isinstance(high, float)
    np.testing.assert_array_equal((low, high), losses)
    np.testing.assert_allclose(blurred, expected, rtol=64 * EPS, atol=np.finfo(float).tiny)
    assert blurred @ widths + low + high == pytest.approx(1.0, rel=2e-6)


def test_signed_strided_and_empty_batches(native_graded):
    energy = np.geomspace(100.0, 10000.0, 131)[::2]
    values = np.random.default_rng(1768).normal(size=(3, 2 * energy.size))[:, ::2]
    expected, losses = convolve_detector(energy, values, 1300.0, return_outside=True)
    actual, actual_losses = _ferrite_convolve_graded(energy, values, 1300.0, return_outside=True)
    np.testing.assert_allclose(actual, expected, rtol=64 * EPS, atol=64 * EPS)
    _, widths = node_bin_edges_and_widths(energy)
    np.testing.assert_allclose(
        actual_losses, losses, rtol=0, atol=energy.size * EPS * np.max(np.abs(values) @ widths)
    )
    empty, (low, high) = _ferrite_convolve_graded(
        energy, np.empty((0, 3, energy.size)), 10.0, return_outside=True
    )
    assert empty.shape == (0, 3, energy.size)
    assert low.shape == high.shape == (0, 3)


def test_private_boundary_rejects_unmatched_input(native_graded):
    energy = np.array([100.0, 150.0, 400.0])
    with pytest.raises(ValueError, match="spectrum last axis"):
        _ferrite_convolve_graded(energy, np.ones(2), 10.0)
    with pytest.raises(ValueError, match="nonuniform"):
        _ferrite_convolve_graded(np.arange(3.0), np.ones(3), 10.0)
    with pytest.raises(ValueError, match="sigma must be finite and positive"):
        _ferrite_convolve_graded(energy, np.ones(3), 0.0)
    with pytest.raises(ValueError, match="matching grids"):
        native_graded.detector_graded_kernel(energy, np.ones(2), 1.0)
    with pytest.raises(ValueError, match="match the spectrum axis"):
        native_graded.detector_graded_outside_mass(np.ones((1, 3)), energy, energy, np.ones(2))
