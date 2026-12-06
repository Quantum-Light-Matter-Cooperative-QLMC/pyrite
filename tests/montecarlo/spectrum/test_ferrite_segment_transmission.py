"""Qualify the private, installed Ferrite segment-transmission means."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from inspect import isbuiltin
from pathlib import Path

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.segment_escape import mean_transmission, piece_mean_transmission

# NumPy's vector exp/expm1 and Rust's libm may round differently.
_TOL = 8 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_SEGMENT_TRANSMISSION_SITE")
    extension = import_module("_pyrite_ferrite") if site else pytest.importorskip("_pyrite_ferrite")
    compiled = import_module(extension.abi_version.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    assert isbuiltin(extension.spectrum_host_mean_transmission)
    assert isbuiltin(extension.spectrum_host_piece_mean_transmission)
    return extension


def test_mean_optical_depth_limits_and_series_switch(native):
    switch = 1e-4
    start = np.array([0.0, 0.8, 0.0, 0.0, 0.0, 3.0, 40.0, 800.0]).reshape(2, 4)
    end = np.array(
        [0.0, 0.8, np.nextafter(switch, 0.0), switch, np.nextafter(switch, np.inf), 0.5, 800, 801]
    ).reshape(2, 4)
    actual = native.spectrum_host_mean_transmission(start, end)
    np.testing.assert_allclose(actual, mean_transmission(start, end), rtol=_TOL, atol=0)
    np.testing.assert_array_equal(actual, native.spectrum_host_mean_transmission(end, start))
    assert actual[0, 0] == 1.0
    assert actual[-1, -1] == 0.0
    assert np.all((actual >= 0.0) & (actual <= np.exp(-np.minimum(start, end)) + _TOL))


@pytest.mark.parametrize("layers", [1, 3, 8, 129])
def test_fractional_piece_means_with_strides(native, layers):
    rng = np.random.default_rng(1756)
    fraction = np.array([[0.25, 0.75], [1.0, 0.0], [0.5, 0.5]])
    start = rng.uniform(0.0, 1100.0, (3, 2, layers))[::-1]
    end = rng.uniform(0.0, 1100.0, start.shape)[..., ::-1]
    mu = np.broadcast_to(rng.uniform(0.0, 0.001, (4, layers)), (3, 4, layers))
    want = piece_mean_transmission(fraction, start, end, mu)
    actual = native.spectrum_host_piece_mean_transmission(fraction, start, end, mu)
    assert actual.shape == want.shape == (3, 4)
    np.testing.assert_allclose(actual, want, rtol=_TOL, atol=0)
    np.testing.assert_array_equal(
        native.spectrum_host_piece_mean_transmission(fraction, start, end, np.zeros_like(mu)),
        np.ones_like(actual),
    )


def test_empty_and_incompatible_inputs(native):
    zeros = np.zeros((2, 0))
    assert native.spectrum_host_mean_transmission(zeros, zeros).shape == (2, 0)
    pieces = np.ones((2, 1))
    paths = np.zeros((2, 1, 3))
    assert native.spectrum_host_piece_mean_transmission(
        pieces, paths, paths, np.zeros((2, 0, 3))
    ).shape == (2, 0)
    with pytest.raises(ValueError, match="matching shapes"):
        native.spectrum_host_mean_transmission(zeros, np.zeros((0, 2)))
    with pytest.raises(ValueError, match="incompatible"):
        native.spectrum_host_piece_mean_transmission(pieces, paths, paths, np.zeros((1, 4, 3)))
