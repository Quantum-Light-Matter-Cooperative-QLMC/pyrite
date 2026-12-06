"""Qualification of the installed Ferrite kernel against the ordered NumPy fold."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._native_cpu import load_native_cpu
from pyrite.materials import attenuation


@pytest.fixture(scope="module", autouse=True)
def compiled_ferrite():
    install_dir = os.environ.get("PYRITE_TEST_FERRITE_ATTENUATION_SITE")
    if not install_dir:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    compiled = import_module(native.materials_stack_tau.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if install_dir:
        assert Path(compiled.__file__).resolve().is_relative_to(Path(install_dir).resolve())
    return native


def _compare(monkeypatch, layers, depths, n_z, exit_distance=None):
    # Compare the real NumPy fold at the resolved-row boundary.
    monkeypatch.setattr(attenuation, "_mu_total_inv_ang", lambda resolved, _: resolved)
    expected = attenuation._stack_tau(layers, depths, n_z, None, exit_distance_ang=exit_distance)
    actual = attenuation._ferrite_stack_tau(layers, depths, n_z, exit_distance_ang=exit_distance)
    expected, actual = np.asarray(expected), np.asarray(actual)
    assert actual.dtype == expected.dtype == np.float64
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    # Require bitwise agreement for the ordered float64 fold, including zero.
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[valid].view(np.uint64), expected[valid].view(np.uint64))
    return actual


@pytest.mark.parametrize("n_z", [-0.41, 0.37, -1e-14, 1e-14, -0.0, 0.0])
@pytest.mark.parametrize("finite", [False, True])
@pytest.mark.parametrize("layer_count", [1, 3])
def test_ordered_tau_broadcast_and_strided_inputs(monkeypatch, n_z, finite, layer_count):
    rng = np.random.default_rng(1735)
    z = np.concatenate(([0.0, 4.0, 10.0, 16.0], rng.uniform(-2.0, 18.0, 43)))[None, ::-1]
    bounds = (0.0, 4.0, 10.0, 16.0) if layer_count == 3 else (0.0, 16.0)
    layers = [
        (top, bottom, rng.uniform(0.02, 0.2, size=(10, 1))[::2])
        for top, bottom in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    exit_distance = rng.uniform(0.0, 20.0, size=z.shape)[..., ::-1] if finite else None
    actual = _compare(monkeypatch, layers, z, n_z, exit_distance)
    assert actual.shape == (5, 47)


@pytest.mark.parametrize("n_z", [-0.0, 0.0])
def test_grazing_half_open_interfaces(monkeypatch, n_z):
    layers = [(0.0, 2.0, 1.0), (2.0, 5.0, 4.0)]
    actual = _compare(monkeypatch, layers, np.array([-1.0, 0.0, 2.0, 5.0]), n_z, 3.0)
    np.testing.assert_array_equal(actual, [0.0, 3.0, 12.0, 0.0])


@pytest.mark.parametrize(("n_z", "expected"), [(-0.5, 1.75), (0.5, 3.25)])
def test_finite_ray_crosses_interface(monkeypatch, n_z, expected):
    layers = [(0.0, 2.0, 0.5), (2.0, 5.0, 2.0)]
    depth = 2.25 if n_z < 0.0 else 1.75
    actual = _compare(monkeypatch, layers, depth, n_z, 2.0)
    np.testing.assert_array_equal(actual, expected)


def test_rounding_preserves_layer_order(monkeypatch):
    layers = [(0.0, 1.0, 1e16), (1.0, 2.0, 1.0), (2.0, 3.0, 1.0)]
    forward = _compare(monkeypatch, layers, 3.0, -1.0)
    reverse = _compare(monkeypatch, layers[::-1], 3.0, -1.0)
    assert forward == 1e16
    assert reverse == np.nextafter(1e16, np.inf)


@pytest.mark.parametrize("n_z", [-0.5, 0.0])
def test_nonfinite_rows_and_empty_grid(monkeypatch, n_z):
    layers = [(0.0, 3.0, np.array([[1.0], [np.nan]]))]
    _compare(monkeypatch, layers, np.array([0.0, np.nan, 2.0]), n_z, [1.0, 3.0, np.nan])
    actual = _compare(monkeypatch, layers, np.empty((1, 0)), n_z)
    assert actual.shape == (2, 0)


def test_binding_checks_all_row_shapes(compiled_ferrite):
    z = np.zeros(3)
    with pytest.raises(ValueError, match="matching shapes"):
        compiled_ferrite.materials_stack_tau(z, 0.5, [((0.0, 2.0), np.zeros(2))])
    with pytest.raises(ValueError, match="matching shapes"):
        compiled_ferrite.materials_stack_tau(z, 0.5, [((0.0, 2.0), z)], np.zeros(2))
