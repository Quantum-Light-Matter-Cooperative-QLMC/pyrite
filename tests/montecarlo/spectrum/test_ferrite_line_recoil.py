"""Installed Ferrite qualification for the CXR float64 line-recoil terms."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.spectrum.cxr import _recoil


@pytest.fixture(scope="module")
def native_recoil():
    site = os.environ.get("PYRITE_TEST_FERRITE_RECOIL_SITE")
    if site is None:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    assert native is not None
    compiled = import_module(native.spectrum_host_line_recoil_terms.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site is not None:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return native.spectrum_host_line_recoil_terms


def _check_terms(native, gamma, g2, n_dot_g):
    inputs = [np.asarray(arg, dtype=np.float64) for arg in (gamma, g2, n_dot_g)]
    expected = _recoil._line_recoil_terms(*inputs)
    actual = native(*inputs, _recoil._RECOIL_HBARC_EV_ANG, _recoil.M_E_EV)
    for native_array, python_array in zip(actual, expected, strict=True):
        python_array = np.asarray(python_array)
        assert native_array.shape == python_array.shape
        assert native_array.dtype == python_array.dtype
        assert native_array.tobytes() == python_array.tobytes()
    return actual


@pytest.mark.parametrize(
    ("gamma", "g2", "n_dot_g"),
    [(1.0, 0.0, -0.0), (1.062, 2.5, -0.0625), (1e300, 100.0, 10.0)],
)
def test_scalar_limits(native_recoil, gamma, g2, n_dot_g):
    result = _check_terms(native_recoil, gamma, g2, n_dot_g)
    assert all(array.shape == () for array in result)


def test_broadcast_pairs_keep_minimal_shapes(native_recoil):
    gamma = np.linspace(1.01, 1.6, 11)[:, None]
    g2 = np.linspace(0.2, 9, 7)
    n_dot_g = 0.2

    numerator, denominator, inverse = _check_terms(native_recoil, gamma, g2, n_dot_g)
    assert numerator.shape == (11, 7)
    assert denominator.shape == inverse.shape == (11, 1)
    # g2 and n_dot_g participate in separate operations when gamma is scalar.
    _check_terms(native_recoil, 1.05, np.ones(2), np.ones(3))


def test_strided_and_already_broadcast_inputs(native_recoil):
    gamma = np.linspace(1.01, 1.6, 24).reshape(8, 3)[::-2, ::-1]
    g2 = np.broadcast_to(np.linspace(1.0, 20.0, 3), (4, 3))
    n_dot_g = np.asfortranarray(np.linspace(-0.5, 1.0, 12).reshape(4, 3))
    _check_terms(native_recoil, gamma, g2, n_dot_g)


def test_empty_axes_do_not_expand_inverse_energy(native_recoil):
    _check_terms(native_recoil, np.empty((0, 1)), np.ones(3), 0.0)
    numerator, _, inverse = _check_terms(native_recoil, 1.0, np.empty((2, 0)), 0.0)
    assert numerator.shape == (2, 0)
    assert inverse.shape == ()


def test_classical_limit_uses_callers_constants(native_recoil, monkeypatch):
    monkeypatch.setattr(_recoil, "_RECOIL_HBARC_EV_ANG", 0.0)
    for term in _check_terms(native_recoil, np.arange(1.0, 4.0), 0.7, -0.5):
        np.testing.assert_array_equal(term, np.zeros(3))


def test_rejects_incompatible_shape_and_unaligned_data(native_recoil):
    scalar = np.array(1.0)
    constants = (_recoil._RECOIL_HBARC_EV_ANG, _recoil.M_E_EV)
    with pytest.raises(ValueError, match="broadcast"):
        native_recoil(np.ones(2), np.ones(3), scalar, *constants)
    unaligned = np.ndarray(2, dtype=np.float64, buffer=bytearray(17), offset=1)
    with pytest.raises(ValueError, match="gamma must be aligned"):
        native_recoil(unaligned, scalar, scalar, *constants)
