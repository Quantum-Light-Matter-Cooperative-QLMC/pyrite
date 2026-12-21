"""Qualify Ferrite's 3x3 charge split against the seeded Timepix response."""

import os

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.detectors import timepix_response as timepix


@pytest.fixture(scope="module")
def split():
    if os.environ.get("PYRITE_REQUIRE_FERRITE_TIMEPIX") != "1":
        pytest.importorskip("_pyrite_ferrite")
    return load_native_cpu(force=True).timepix_split_fractions


@pytest.mark.parametrize("sigma", [0.1, timepix.sigma_diffusion_um(), 30.0])
def test_shared_edges_and_pixel_order(split, sigma):
    pitch = timepix.PIXEL_PITCH_UM
    rng = np.random.default_rng(1952)
    x, y = rng.uniform(-0.5, 0.5, (2, 4097)) * pitch
    x[:4] = [-pitch / 2, 0, pitch / 2, pitch / 2]
    y[:4] = [0, 0, -pitch / 2, pitch / 2]
    expected = timepix._split_fractions(x, y, sigma, pitch)
    actual = split(x, y, sigma, pitch, 1)
    assert actual.shape == (len(x), 9)
    assert actual.dtype == np.float64
    # Subtracting nearly equal erf values loses relative accuracy in the tails.
    # Allow a few last bits per edge and both factors of the product.
    tol = 8 * np.finfo(float).eps
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)
    assert np.all(actual >= 0)
    assert np.all(actual.sum(axis=1) <= 1 + tol)


def test_old_wheel_only_blocks_explicit_qualification(monkeypatch):
    monkeypatch.setattr(timepix, "load_native_cpu", lambda *, force: object())
    energies = np.array([3000.0])
    edges = np.array([0.0, 6000.0])
    result = timepix.build_response(energies, edges, n_mc=32, seed=1952, neighborhood=2)
    assert result["R"].shape == (1, 1)
    with pytest.raises(RuntimeError, match="timepix_split_fractions"):
        timepix._ferrite_build_response(energies, edges, n_mc=32, seed=1952)


def test_seeded_response_replays(split, monkeypatch):
    energies = np.array([1500.0, 3000.0, 6000.0, 12000.0])
    edges = np.arange(0.0, 20001.0, 50.0)
    expected = timepix.build_response(energies, edges, n_mc=4096, seed=1952)

    def unexpected_split(*args):
        pytest.fail("Ferrite qualification fell back to SciPy")

    monkeypatch.setattr(timepix, "_split_fractions", unexpected_split)
    actual = timepix._ferrite_build_response(energies, edges, n_mc=4096, seed=1952)
    for key in ("R", "P_det", "eps_abs", "E_out", "sigma_diff_um"):
        np.testing.assert_array_equal(actual[key], expected[key])
    for key in ("mean_rec", "fwhm_rec"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-13)


def test_split_inputs(split):
    x = np.zeros(4)
    assert split(x[:0], x[:0], 1.0, 55.0).shape == (0, 9)
    with pytest.raises(ValueError, match="length"):
        split(x, x[:2], 1.0, 55.0)
    with pytest.raises(ValueError, match="contiguous"):
        split(x[::2], x[:2], 1.0, 55.0)
    with pytest.raises(ValueError, match="3x3"):
        split(x, x, 1.0, 55.0, 2)
    for value in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="sigma"):
            split(x, x, value, 55.0)
        with pytest.raises(ValueError, match="pitch"):
            split(x, x, 1.0, value)
