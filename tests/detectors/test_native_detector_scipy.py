"""Bit parity and runtime selection for the detector SciPy ports."""

from dataclasses import asdict
from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest
from scipy import optimize, special

from pyrite import _native
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.detectors import _scipy, grating, grating_image, response, timepix_response
from pyrite.detectors.optical_ctr_inference import (
    ChargeJitterModel,
    GaussianCTRTemplates,
    OpticalVoltageScan,
    _profile_interval,
    fit_gaussian_ctr,
    gaussian_ctr_forward_voltage,
)
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.detectors.optical_interferometer import IdealMartinPuplett
from pyrite.detectors.optical_phase_retrieval import minimal_phase
from tests.helpers.native_parity import assert_same_bits


def _require_sites(monkeypatch, *sites):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    if not native_rounding_verified(*sites):
        pytest.skip(f"reference rounding unavailable for {sites}")


def test_spence_all_branches(monkeypatch):
    _require_sites(monkeypatch, "scipy")
    edges = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    nans = np.array(
        [0x7FF8000000000000, 0xFFF8000000000432, 0x7FF0000000000123], dtype=np.uint64
    ).view(np.float64)
    x = np.r_[
        -np.inf, -1.0, -0.0, edges, np.nextafter(edges, -np.inf), np.nextafter(edges, np.inf),
        np.linspace(0.0001, 4.0, 4096), np.geomspace(1e-320, 1e308, 1024), np.finfo(float).max,
        np.inf, nans,
    ]  # fmt: skip
    with np.errstate(invalid="ignore"):
        expected = special.spence(x)
    assert_same_bits(_native.special_spence(x), expected)


def _assert_bounded(twin, objective, a, b, xatol, maxiter=500):
    reference_calls, native_calls = [], []

    def record(calls, x):
        assert type(x) is np.float64
        value = objective(x)
        calls.append((x, value))
        return value

    expected = optimize.minimize_scalar(
        partial(record, reference_calls),
        bounds=(a, b),
        method="bounded",
        options={"xatol": xatol, "maxiter": maxiter},
    )
    result = twin(partial(record, native_calls), a, b, xatol, maxiter)
    x, fun, nit, nfev, status = result
    assert_same_bits((x, fun), (expected.x, expected.fun))
    assert (nit, nfev, status) == (expected.nit, expected.nfev, expected.status)
    assert_same_bits(native_calls, reference_calls)
    return result


@pytest.mark.parametrize(
    ("objective", "bounds", "xatol", "maxiter"),
    [
        (lambda x: float((x - 0.25) ** 2), (-2.0, 3.0), 1e-11, 500),
        (lambda x: np.sin(x) + 0.1 * x**2, (-2.0, 1.0), 1e-10, 500),
        (lambda x: abs(x), (-2.0, 1.0), 1e-12, 500),
        (lambda x: x, (0.0, 1.0), 1e-5, 1),
        (lambda x: x, (-0.0, 0.0), 1e-5, 500),
        (lambda x: 5.0, (-1.0, 1.0), 1e-5, 500),
        (lambda x: np.nan, (-1.0, 1.0), 1e-5, 2),
    ],
    ids=["quadratic", "smooth", "cusp", "budget", "zero-width", "constant", "nan"],
)
def test_bounded_optimizer_trace(objective, bounds, xatol, maxiter):
    _assert_bounded(_native.special_minimize_bounded, objective, *bounds, xatol, maxiter)


def test_optimizers_propagate_callback_errors():
    error = ZeroDivisionError("objective failed")
    objective = Mock(side_effect=error)
    for twin in (_native.special_minimize_bounded, _native.special_brentq):
        objective.reset_mock()
        with pytest.raises(ZeroDivisionError) as caught:
            twin(objective, -1.0, 1.0)
        assert caught.value is error
        objective.assert_called_once()


def test_brentq_objective_trace(monkeypatch):
    _require_sites(monkeypatch, "scipy_brent")
    expected_calls, native_calls = [], []

    def objective(calls, x):
        assert type(x) is float
        calls.append(x)
        return ((0.5669232252382906 * x + 0.9411645270902118) * x + 0.7887263562982193) * x + (
            0.2833295471720222
        )

    expected = optimize.brentq(partial(objective, expected_calls), -2.0, 2.0)
    assert_same_bits(_native.special_brentq(partial(objective, native_calls), -2.0, 2.0), expected)
    assert_same_bits(native_calls, expected_calls)


def _physical_grating_image():
    energy = np.arange(650.0, 950.0, 1.0)
    spectrum = np.exp(-0.5 * ((energy - 850.0) / 0.5) ** 2)
    return grating.detected_image_physical(
        energy,
        spectrum,
        grating.Grating(1200.0, np.deg2rad(86.0)),
        grating.SimpleCCD(n_pix=4000, pixel_mm=0.01),
        distance_mm=200.0,
        active_um=100.0,
        v_dep=0.5,
        temp_c=20.0,
        weight_by_throughput=False,
    )


def _assert_output(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_output(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        for a, e in zip(actual, expected, strict=True):
            _assert_output(a, e)
    elif isinstance(expected, (float, np.ndarray)):
        assert_same_bits(actual, expected)
    else:
        assert actual == expected


_ENERGY = np.linspace(0.0, 1.0, 101)
_GRID = np.linspace(1000.0, 1100.0, 51)
_VALUES = np.exp(-0.01 * (_GRID - 1045.0) ** 2)


@pytest.mark.parametrize(
    ("twin", "sites", "call"),
    [
        (
            "special_spence",
            ("scipy",),
            partial(minimal_phase, _ENERGY, -np.log1p(2 * _ENERGY**2), high_power_exponent=2.5),
        ),
        (
            "special_ndtr",
            ("scipy",),
            partial(grating_image._gauss_integrals, np.linspace(-3, 3, 63), np.full(63, 0.16)),
        ),
        (
            "special_erf",
            ("scipy",),
            partial(timepix_response._split_fractions, _ENERGY * 48 - 22, 12 - _ENERGY * 48, 6, 55),
        ),
        (
            "detectors_gaussian_filter1d",
            ("ndimage_correlate", "numpy_exp"),
            _physical_grating_image,
        ),
        (
            "special_brentq",
            ("scipy_brent",),
            partial(
                _profile_interval,
                lambda x: (x**2,),
                np.arange(-2.0, 3.0),
                np.array([4, 1, 0, 1, 4]),
                1.5,
            ),
        ),
        (
            "detectors_gaussian_outside_mass",
            ("scipy",),
            partial(response._gaussian_outside_mass, _GRID, _VALUES, 5.0),
        ),
        (
            "detectors_convolve_detector",
            ("ndimage_correlate",),
            partial(response.convolve_detector, _GRID, _VALUES, 5.0),
        ),
    ],
    ids=["phase", "slit", "timepix", "grating-blur", "ctr-interval", "eds-tails", "eds-blur"],
)
def test_detector_selector_and_masked_sites(monkeypatch, twin, sites, call):
    real_calibrate = native_reference.calibrate
    spy = Mock(wraps=getattr(_native, twin))
    monkeypatch.setattr(_native, twin, spy)

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    spy.assert_not_called()

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", " RuSt ")
    verified = native_rounding_verified(*sites)
    _assert_output(call(), expected)
    assert spy.called == verified

    for masked in sites:
        spy.reset_mock()
        monkeypatch.setattr(
            native_reference,
            "calibrate",
            lambda *names, masked=masked: real_calibrate(*names) - {masked},
        )
        _assert_output(call(), expected)
        spy.assert_not_called()


@pytest.mark.parametrize(
    "with_jitter", [False, True], ids=["duration", "duration-and-jitter-scale"]
)
def test_ctr_fit_and_optimizer_traces(monkeypatch, with_jitter):
    """Compare the inner minimizers as well as the full CTR fit."""
    energy = np.linspace(0.0005, 0.025, 35)
    templates = GaussianCTRTemplates(
        energy,
        np.full_like(energy, 4e9),
        2e10 * (0.7 + 0.3 * energy / energy[-1]),
        np.pi / 4,
        "test",
    )
    detector = CalibratedPulseEnergyDetector([0.0001, 0.03], [0.72, 0.72], 1e12, "test response")
    instrument = IdealMartinPuplett("test")
    shifts = np.linspace(-0.0012, 0.0012, 15)
    voltages = gaussian_ctr_forward_voltage(
        templates,
        shifts,
        rms_duration_fs=200,
        instrument=instrument,
        detectors=(detector, detector),
    )
    scan = OpticalVoltageScan(shifts, voltages, np.full_like(voltages, 1.5e-5), "test scan")
    fit = partial(
        fit_gaussian_ctr, scan, templates, instrument=instrument, detectors=(detector, detector),
        sigma_bounds_fs=(20, 3000), profile_points=21, fit_offsets=True,
        charge_jitter=ChargeJitterModel(6e6, 0.06, 8) if with_jitter else None,
    )  # fmt: skip

    spy = Mock(side_effect=partial(_assert_bounded, _native.special_minimize_bounded))
    monkeypatch.setattr(_native, "special_minimize_bounded", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "")
    expected = fit()
    spy.assert_not_called()

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = fit()
    tolerances = {call.args[-1] for call in spy.call_args_list}
    assert tolerances == ({1e-11, 1e-10} if with_jitter else {1e-11})
    _assert_output(asdict(actual), asdict(expected))


def test_invalid_backend(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "invalid")
    with pytest.raises(ValueError, match="PYRITE_KERNEL_BACKEND"):
        _scipy.minimize_bounded(abs, (-1.0, 1.0), 1e-5)
