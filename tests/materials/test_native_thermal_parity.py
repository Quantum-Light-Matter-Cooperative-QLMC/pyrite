"""Bit-pattern comparisons for Debye quadrature and temperature fitting."""

import numpy as np
import pytest
from scipy.optimize import brentq

from pyrite import _native
from pyrite.materials.channeling import thermal

_RULE = (thermal._GL_NODES, thermal._GL_WEIGHTS)
_B_ARGS = (thermal._DEBYE_PREFACTOR_ANG2_K, *_RULE)
_RATIOS = np.geomspace(1e-3, 1e3, 4096).reshape(8, 16, 32)


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")


def _assert_bits(actual, expected):
    assert actual.shape == np.shape(expected)
    assert actual.dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(actual.view(np.uint64), np.asarray(expected).view(np.uint64))


@pytest.mark.parametrize("y", [*_RATIOS.flat[::127], _RATIOS])
def test_debye_integral_bits(y):
    _assert_bits(
        _native.materials_debye_integral(np.asarray(y), *_RULE),
        thermal.debye_integral(y),
    )


@pytest.mark.parametrize("theta", [73.126, 645.0, 1831.99567])
@pytest.mark.parametrize("weight", [6.941, 28.0855, 196.96657])
def test_debye_b_factor_bits(theta, weight):
    temperatures = theta / _RATIOS
    _assert_bits(
        _native.materials_debye_b_factor(temperatures, weight, theta, *_B_ARGS),
        thermal.debye_b_factor(temperatures, weight, theta),
    )
    for t in temperatures.flat[::251]:
        _assert_bits(
            _native.materials_debye_b_factor(np.asarray(t), weight, theta, *_B_ARGS),
            thermal.debye_b_factor(t, weight, theta),
        )


@pytest.mark.parametrize("temperature", [1.5, 21.0, 87.148, 300.0, 933.0, 2900.0, 9855.0])
@pytest.mark.parametrize("weight", [6.941, 12.011, 28.0855, 196.96657])
def test_fit_debye_temperature_bits_and_iterations(temperature, weight):
    for theta in np.geomspace(1.001, 99999.0, 27):
        target = thermal.debye_b_factor(temperature, weight, float(theta))
        root, result = brentq(
            lambda trial, target=target: (
                thermal.debye_b_factor(temperature, weight, trial) - target
            ),
            1.0,
            1e5,
            xtol=1e-10,
            full_output=True,
        )
        native_root, iterations = _native.materials_fit_debye_temperature(
            target, temperature, weight, *_B_ARGS
        )
        _assert_bits(np.asarray(native_root), root)
        assert iterations == result.iterations


def test_native_thermal_rejects_invalid_arrays():
    with pytest.raises(ValueError, match="64 nodes and weights"):
        _native.materials_debye_integral(np.ones(1), _RULE[0][:-1], _RULE[1])
    with pytest.raises(ValueError, match="C-contiguous"):
        _native.materials_debye_integral(np.ones((2, 3)).T, *_RULE)
    with pytest.raises(ValueError, match="y > 0"):
        _native.materials_debye_integral(np.zeros(1), *_RULE)
