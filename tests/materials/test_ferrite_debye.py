"""Parity for the private Ferrite port of the existing 64-point Debye rule."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite.materials.channeling import thermal

RULE = (thermal._GL_NODES, thermal._GL_WEIGHTS)
PREFACTOR = thermal._DEBYE_PREFACTOR_ANG2_K
# The sum is nonnegative and uses the same accumulation order. Allow a few
# ulps for the independent scalar libm and NumPy expm1/power implementations.
RTOL = 16 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_DEBYE_SITE")
    if site is None:
        return pytest.importorskip("_pyrite_ferrite")
    native = import_module("_pyrite_ferrite")
    compiled = import_module(native.materials_debye_integral.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return native


@pytest.mark.parametrize(
    "ratios",
    [
        2.0,
        np.array(0.125),
        np.geomspace(1e-12, 1e7, 4096).reshape(64, 64),
        np.geomspace(1e-300, 1e300, 48).reshape(2, 4, 6)[:, ::-1, ::2],
        np.empty((2, 0, 3)),
    ],
    ids=["scalar", "0d", "physical-to-unresolved", "strided-extremes", "empty"],
)
def test_integral_matches_current_rule(native, ratios):
    values = np.require(ratios, dtype=np.float64, requirements="C")
    expected = thermal.debye_integral(ratios)
    actual = native.materials_debye_integral(values, *RULE)
    assert actual.shape == np.shape(ratios)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0)
    np.testing.assert_array_equal(actual == 0, expected == 0)


@pytest.mark.parametrize(("weight", "theta"), [(12.011, 1890.0), (28.0855, 561.0), (183.84, 346.0)])
def test_b_factor_matches_current_rule(native, weight, theta):
    temperatures = np.geomspace(0.01, 1e12, 720).reshape(3, 12, 20)
    actual = native.materials_debye_b_factor(temperatures, weight, theta, PREFACTOR, *RULE)
    assert actual.shape == temperatures.shape
    assert actual.dtype == np.float64
    np.testing.assert_allclose(
        actual, thermal.debye_b_factor(temperatures, weight, theta), rtol=RTOL, atol=0
    )
    assert np.all(actual > 0)
    assert np.all(np.diff(actual[(temperatures >= 5) & (temperatures <= 5000)]) > 0)
    scalar = native.materials_debye_b_factor(
        np.asarray(temperatures[1, 2, 3]), weight, theta, PREFACTOR, *RULE
    )
    assert scalar.shape == ()
    assert scalar.view(np.uint64).item() == actual.view(np.uint64)[1, 2, 3]
    empty = native.materials_debye_b_factor(np.empty((0, 2)), weight, theta, PREFACTOR, *RULE)
    assert empty.shape == (0, 2)


def test_resolved_analytic_limits(native):
    y = 1e-3
    small, large = native.materials_debye_integral(np.array([y, 200.0]), *RULE)
    assert small == pytest.approx(1 - y / 4 + y**2 / 36, rel=2e-15, abs=0)
    # The finite tail at y=200 is negligible and the 64-point rule resolves the peak.
    assert large == pytest.approx(np.pi**2 / (6 * 200), rel=1e-11, abs=0)
    assert large > 0

    weight, theta = 28.0855, 561.0
    cold, hot = theta * np.array([1e-8, 1e7])
    low, high = native.materials_debye_b_factor(
        np.array([cold, hot]), weight, theta, PREFACTOR, *RULE
    )
    assert low == pytest.approx(PREFACTOR / (4 * weight * theta), rel=1e-14, abs=0)
    assert high == pytest.approx(PREFACTOR * hot / (weight * theta**2), rel=1e-14, abs=0)


def test_nonfinite_and_subnormal_follow_current_rule(native):
    values = np.array([np.nextafter(0.0, 1.0), np.nan, np.inf, 90.0])
    with np.errstate(invalid="ignore", divide="ignore", under="ignore", over="ignore"):
        expected = thermal.debye_integral(values)
        expected_b = thermal.debye_b_factor(values[[1, 3]], 1.0, 1.0)
    actual = native.materials_debye_integral(values, *RULE)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0, equal_nan=True)
    actual_b = native.materials_debye_b_factor(values[[1, 3]], 1.0, 1.0, PREFACTOR, *RULE)
    np.testing.assert_allclose(actual_b, expected_b, rtol=RTOL, atol=0, equal_nan=True)


@pytest.mark.parametrize("value", [-np.inf, -1.0, -0.0, 0.0])
def test_rejects_nonpositive_ratio_and_temperature(native, value):
    values = np.array([[1.0, value]])
    with pytest.raises(ValueError, match="Debye integral requires y > 0"):
        native.materials_debye_integral(values, *RULE)
    with pytest.raises(ValueError, match="temperature_K must be positive"):
        native.materials_debye_b_factor(values, 1.0, 1.0, PREFACTOR, *RULE)


def test_rejects_invalid_thermal_parameters_and_rule_buffers(native):
    values = np.array([1.0, 100.0])
    for theta in (-1.0, 0.0, np.nextafter(0.0, 1.0)):
        with pytest.raises(ValueError, match="Debye integral requires y > 0"):
            native.materials_debye_b_factor(values, 1.0, theta, PREFACTOR, *RULE)
    with pytest.raises(ZeroDivisionError):
        native.materials_debye_b_factor(values, 0.0, 1.0, PREFACTOR, *RULE)
    with pytest.raises(OverflowError):
        native.materials_debye_b_factor(values, 1.0, 1e200, PREFACTOR, *RULE)
    with pytest.raises(ValueError, match="64 nodes and weights"):
        native.materials_debye_integral(values, RULE[0][:-1], RULE[1])
    with pytest.raises(ValueError, match="64 nodes and weights"):
        native.materials_debye_integral(values, RULE[0], RULE[1][:-1])
    with pytest.raises(ValueError, match="nodes must be C-contiguous"):
        native.materials_debye_integral(values, np.zeros(128)[::2], RULE[1])
    with pytest.raises(ValueError, match="y must be C-contiguous"):
        native.materials_debye_integral(np.ones(4)[::2], *RULE)
    with pytest.raises(TypeError):
        native.materials_debye_integral(values.astype(np.float32), *RULE)
