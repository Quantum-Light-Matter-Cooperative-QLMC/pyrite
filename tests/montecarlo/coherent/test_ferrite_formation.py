"""Installed Ferrite wheel qualification for the coherent formation integral."""

import importlib
import os
from inspect import isbuiltin

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cxr._formation import (
    FORMATION_SERIES_W2,
    formation_coefficients,
    formation_factor,
)
from tests.montecarlo.coherent.test_coherent_formation_absorption import (
    FORMATION_CASES,
    _formation_quadrature,
)

# Account for platform sin/cos rounding before products and cancellation.
_PARITY_TOL = 8 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native_formation():
    if os.environ.get("PYRITE_REQUIRE_FERRITE_FORMATION") == "1":
        extension = importlib.import_module("_pyrite_ferrite")
    else:
        extension = pytest.importorskip("_pyrite_ferrite")
    assert isbuiltin(getattr(extension, "spectrum_host_formation_factor", None)), (
        "Install the Ferrite wheel with the compiled formation binding"
    )
    return extension.spectrum_host_formation_factor


def _parts(native, v, apb, bma, q):
    arrays = [np.asarray(arg, dtype=np.float64) for arg in (v, apb, bma, q)]
    re, im = native(*arrays, FORMATION_SERIES_W2)
    want = formation_factor(*arrays)
    for actual, expected in ((re, want.real), (im, want.imag)):
        assert actual.shape == want.shape
        assert actual.dtype == np.float64
        np.testing.assert_allclose(actual, expected, rtol=_PARITY_TOL, atol=_PARITY_TOL)
    return re, im


@pytest.mark.parametrize(("v", "tau_start", "tau_end"), FORMATION_CASES)
def test_formation_matches_quadrature(native_formation, v, tau_start, tau_end):
    re, im = _parts(native_formation, v, *formation_coefficients(tau_start, tau_end))
    expected = _formation_quadrature(v, tau_start, tau_end)
    # The existing trapezoid oracle uses 400,001 nodes and 1e-9 absolute tolerance.
    np.testing.assert_allclose([re, im], [expected.real, expected.imag], atol=1e-9, rtol=0)


def test_transparent_and_uniform_formation(native_formation):
    v = np.r_[np.linspace(-30.0, 30.0, 6001), -np.pi, np.pi, -1e-150, 1e-150]
    for tau in (0.0, 0.75):
        re, im = _parts(native_formation, v, *formation_coefficients(tau, tau))
        np.testing.assert_allclose(re, np.exp(-tau / 2) * np.sinc(v / np.pi), atol=1e-15, rtol=0)
        np.testing.assert_array_equal(im, np.zeros_like(v))
        assert re[3000] == np.exp(-tau / 2)


def test_strict_series_switch(native_formation):
    edge = np.sqrt(FORMATION_SERIES_W2)
    v = np.array([np.nextafter(edge, 0), edge, np.nextafter(edge, np.inf)])
    np.testing.assert_array_equal(v * v < FORMATION_SERIES_W2, [True, False, False])
    re, im = _parts(native_formation, v, 2.0, 0.0, 0.0)
    assert re[0] == 1.0 - v[0] * v[0] / 6.0
    np.testing.assert_allclose(re[1:], np.sin(v[1:]) / v[1:], atol=2e-16, rtol=0)
    np.testing.assert_array_equal(im, np.zeros_like(v))


def test_formation_envelope_and_reversal(native_formation):
    v = np.linspace(0.5, 200.0, 4000)
    for start, end in ((0.0, 60.0), (5.0, 0.3), (0.2, 3.0)):
        re, im = _parts(native_formation, v, *formation_coefficients(start, end))
        reverse_re, reverse_im = _parts(native_formation, v, *formation_coefficients(end, start))
        assert np.all(np.hypot(re, im) <= (1.0 + _PARITY_TOL) / v)
        np.testing.assert_array_equal(reverse_re, re)
        np.testing.assert_array_equal(reverse_im, -im)


def test_strided_broadcast_formation(native_formation):
    v = np.linspace(-20.0, 20.0, 24).reshape(6, 4)[::-2, ::-1]
    tau_start = np.array([0.0, 0.2, 5.0])[:, None]
    tau_end = np.asfortranarray(np.array([[2.0, 0.2], [0.3, 0.0], [0.75, 60.0]]))
    coeffs = formation_coefficients(tau_start, tau_end)
    re, im = _parts(native_formation, v[:, :, None], *(a[:, None, :] for a in coeffs))
    assert re.shape == im.shape == (3, 4, 2)
    transparent = np.broadcast_to(2.0, v.shape)
    _parts(native_formation, v, transparent, 0.0, 0.0)


def test_empty_and_incompatible_shapes(native_formation):
    re, im = _parts(native_formation, np.empty((2, 0, 3)), np.empty((0, 1)), 0.0, 0.0)
    assert re.shape == im.shape == (2, 0, 3)
    zero = np.array(0.0)
    with pytest.raises(ValueError, match="broadcast"):
        native_formation(np.empty(0), np.ones(2), zero, zero, FORMATION_SERIES_W2)
    with pytest.raises(TypeError):
        native_formation(np.empty(0, dtype=np.float32), zero, zero, zero, FORMATION_SERIES_W2)


def test_formation_rejects_unaligned_arrays(native_formation):
    unaligned = np.ndarray(2, dtype=np.float64, buffer=bytearray(17), offset=1)
    zero = np.array(0.0)
    with pytest.raises(ValueError, match="v must be aligned"):
        native_formation(unaligned, zero, zero, zero, FORMATION_SERIES_W2)
