"""Compare native sampling primitives with the installed SciPy and Python paths."""

import numpy as np
import pytest
from scipy import optimize, special

from pyrite import _native
from pyrite.montecarlo.transport.kinematics import counter_normals
from tests.helpers.native_parity import assert_same_bits


def _neighbors(values):
    values = np.asarray(values, dtype=np.float64)
    return np.concatenate((np.nextafter(values, -np.inf), values, np.nextafter(values, np.inf)))


@pytest.mark.parametrize("name", ["ndtr", "erf", "erfc"])
def test_cephes_error_functions(name):
    maxlog = 709.782712893384
    # erfc switches at 1 and 8, and underflows when x*x exceeds MAXLOG.
    thresholds = np.array([1.0, 8.0, np.sqrt(maxlog)])
    if name == "ndtr":
        thresholds /= np.sqrt(0.5)
    magnitude = np.geomspace(np.finfo(float).smallest_subnormal, 1.0, 1024)
    x = np.concatenate(
        (
            np.linspace(-40.0, 40.0, 32_769),
            np.linspace(-thresholds[0], thresholds[0], 8193),
            _neighbors(np.concatenate((-thresholds, thresholds))),
            -magnitude,
            magnitude,
            [-0.0, 0.0, -np.inf, np.inf, -1e300, 1e300, np.nan],
        )
    )
    assert_same_bits(getattr(_native, f"special_{name}")(x), getattr(special, name)(x))


def test_ndtri():
    exp_neg_two = np.exp(-2.0)
    exp_neg_thirty_two = np.exp(-32.0)
    p = np.concatenate(
        (
            np.geomspace(np.finfo(float).smallest_subnormal, exp_neg_two, 16_385),
            np.linspace(exp_neg_two, 1.0 - exp_neg_two, 16_385),
            np.linspace(0.49, 0.51, 8193),
            1.0 - np.geomspace(2.0**-53, exp_neg_two, 8193),
            _neighbors([0.0, exp_neg_thirty_two, exp_neg_two, 0.5]),
            _neighbors([1.0 - exp_neg_two, 1.0 - exp_neg_thirty_two, 1.0]),
            [-0.0, -1.0, 2.0, -np.inf, np.inf, np.nan],
        )
    )
    assert_same_bits(_native.special_ndtri(p), special.ndtri(p))


@pytest.mark.parametrize(
    ("name", "x"),
    [
        ("erfc", 1.1),  # Fused: 0x1.eaae16c67ea00p-4, split: 0x1.eaae16c67ea04p-4.
        # Fused: -0x1.106fb09dc85b8p+0, split: -0x1.106fb09dc85bap+0.
        ("ndtri", float.fromhex("0x1.26213dccd9f92p-3")),
    ],
)
def test_scipy_contraction_sentinels(name, x):
    assert_same_bits(getattr(_native, f"special_{name}")(np.array(x)), getattr(special, name)(x))


def test_special_array_shape():
    x = np.array([[0.0, 0.25], [0.5, 0.75]])
    assert_same_bits(_native.special_ndtr(x), special.ndtr(x))


@pytest.mark.parametrize(
    ("coefficients", "a", "b", "options"),
    [
        ([1.0, 0.0], -1.0, 1.0, {}),
        ([1.0, 0.0, -2.0], 0.0, 2.0, {}),
        ([1.0, 0.0, -2.0], 2.0, 0.0, {}),
        ([1.0, 0.0, -1.0, -2.0], 1.0, 2.0, {}),
        ([1.0, 0.0, 0.0, -0.01], 0.0, 1.0, {"xtol": 1e-10, "rtol": 1e-9}),
        # Fused: 0x1.441fc00000000p-68, split: 0x1.441f800000000p-68.
        ([1.0, 6.0, 12.0, 0.0], -31.0, 29.0, {}),
        ([1.0, 0.0, -2.0], 0.0, 2.0, {"maxiter": 0}),
        ([1.0, 0.0, -2.0], 0.0, 2.0, {"maxiter": 2}),
        ([1e-300, -1e-300], 0.0, 2.0, {}),  # Endpoint signs survive product underflow.
    ],
)
def test_brentq(coefficients, a, b, options):
    coefficients = np.array(coefficients, dtype=np.float64)
    expected, info = optimize.brentq(
        lambda x: np.polyval(coefficients, x), a, b, full_output=True, disp=False, **options
    )
    root, iterations, calls, converged = _native.special_brentq_bracketed(
        coefficients, a, b, **options
    )
    assert_same_bits(root, expected)
    assert (iterations, calls, converged) == (info.iterations, info.function_calls, info.converged)


@pytest.mark.parametrize(("a", "b"), [(0.0, 1.0), (-1.0, -0.0), (-0.0, 0.0)])
def test_brentq_endpoint(a, b):
    coefficients = np.array([1.0, 0.0])
    expected, info = optimize.brentq(lambda x: np.polyval(coefficients, x), a, b, full_output=True)
    root, iterations, calls, converged = _native.special_brentq_bracketed(coefficients, a, b)
    assert_same_bits(root, expected)
    assert (calls, converged) == (info.function_calls, info.converged)
    # SciPy 1.18.1's brentq.c returns before initializing the endpoint count.
    assert iterations == 0


@pytest.mark.parametrize(
    ("coefficients", "options", "message"),
    [
        ([1e-300, 1e-300], {}, "different signs"),
        ([np.nan], {}, "is NaN"),
        ([1.0, -1.0], {"xtol": 0.0}, "xtol too small"),
        ([1.0, -1.0], {"rtol": 0.0}, "rtol too small"),
        ([1.0, -1.0], {"maxiter": -1}, "maxiter must be >= 0"),
    ],
)
def test_brentq_errors(coefficients, options, message):
    coefficients = np.array(coefficients, dtype=np.float64)
    with pytest.raises(ValueError, match=message):
        optimize.brentq(lambda x: np.polyval(coefficients, x), 0.0, 2.0, **options)
    with pytest.raises(ValueError, match=message):
        _native.special_brentq_bracketed(coefficients, 0.0, 2.0, **options)


def test_counter_normals():
    assert not hasattr(_native, "counter_normals")
    for root, n_electrons, n_draws, start in [
        (0, 17, 4, 0),
        (99, 2, 2, 3),
        (0xFEDC_BA98_7654_3210, 4096, 7, 81),
        (12345, 4, 2, 2**64 - 2),
        (19, 0, 4, 1),
        (12345, 7, 0, 5),
        (12345, 7, -1, 5),
    ]:
        assert_same_bits(
            _native.special_counter_normals(root, n_electrons, n_draws, start=start),
            counter_normals(root, n_electrons, n_draws, start=start),
        )


@pytest.mark.parametrize(("n_electrons", "start"), [(-1, 0), (1, -1)])
def test_counter_normals_rejects_negative_start_or_count(n_electrons, start):
    for sample in (_native.special_counter_normals, counter_normals):
        with pytest.raises(ValueError, match="non-negative start and count"):
            sample(0, n_electrons, 1, start=start)


@pytest.mark.parametrize("n_electrons", [0, 1])
def test_special_counter_normals_rejects_oversized_bytes(n_electrons):
    with pytest.raises((MemoryError, ValueError)):
        _native.special_counter_normals(0, n_electrons, 2**61)


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)
