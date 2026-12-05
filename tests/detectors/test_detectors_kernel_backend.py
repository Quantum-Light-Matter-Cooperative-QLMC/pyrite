"""Production backend selection and bit parity for detector numerics."""

from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _grid_semantics as semantics
from pyrite import _native
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.detectors import _si_sensor, response
from pyrite.detectors._tabulated import TabulatedEfficiency

_UNIFORM = np.linspace(1000.0, 1100.0, 51)
_GRADED = np.geomspace(1000.0, 1100.0, 51)
_SPECTRUM = np.linspace(0.0, 1.0, _UNIFORM.size)
_CURVE = TabulatedEfficiency((1000.0, 1023.0, 1100.0), (0.23, 0.61, 0.78))
_GATED = {"gaussian_outside_mass": "scipy", "tabulated_call": "numpy_interp"}


def _assert_result(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, tuple):
        for a, e in zip(actual, expected, strict=True):
            _assert_result(a, e)
    else:
        a, e = np.asarray(actual), np.asarray(expected)
        assert (a.shape, a.dtype, a.tobytes()) == (e.shape, e.dtype, e.tobytes())


def _poisson(grid):
    return _si_sensor.poisson_core(grid, _SPECTRUM, 6.3, np.random.default_rng(411))


@pytest.mark.parametrize(
    ("twin", "call"),
    [
        ("is_uniform_grid", partial(semantics.is_uniform_grid, _UNIFORM)),
        ("is_uniform_grid", partial(semantics.is_uniform_grid, _GRADED[::2])),
        ("spacing_spread", partial(semantics.spacing_spread, _GRADED)),
        ("node_bin_edges_and_widths", partial(semantics.node_bin_edges_and_widths, _GRADED[::2])),
        ("detector_efficiency", partial(response.detector_efficiency, _GRADED)),
        ("detector_efficiency", partial(response.detector_efficiency, 1031.0)),
        ("convolve_detector", partial(response.convolve_detector, _UNIFORM, _SPECTRUM, 5.0)),
        (
            "convolve_detector",
            partial(response.convolve_detector, _GRADED, _SPECTRUM, 5.0, return_outside=True),
        ),
        (
            "convolve_detector",
            partial(
                response.convolve_detector,
                _GRADED,
                np.broadcast_to(_SPECTRUM, (2, 2, 51)).copy(),
                5.0,
            ),
        ),
        (
            "gaussian_outside_mass",
            partial(response._gaussian_outside_mass, _UNIFORM, _SPECTRUM, 5.0),
        ),
        (
            "gaussian_outside_mass",
            partial(response._gaussian_outside_mass, _GRADED, np.stack([_SPECTRUM] * 3), 5.0),
        ),
        (
            "prep_spectrum",
            partial(
                _si_sensor.prep_spectrum,
                np.array([np.nan, -0.0, np.inf, -np.inf])[::-1],
                _GRADED[:4],
                "timepix",
            ),
        ),
        ("poisson_expected", partial(_poisson, _UNIFORM)),
        ("poisson_expected", partial(_poisson, _GRADED)),
        ("tabulated_call", partial(_CURVE, _GRADED[::2])),
        ("tabulated_call", partial(_CURVE, 1013.1)),
        ("tabulated_covers", partial(_CURVE.covers, [[1000.0, 1102.0], [np.nan, np.inf]])),
        ("tabulated_covers", partial(_CURVE.covers, 1100.0)),
    ],
)
def test_detector_selector(monkeypatch, twin, call):
    # Inject single-element EPDL outputs to exercise the real window kernel.
    factors = {"C": 1e-4, "H": 3e-4, "N": 0.0, "O": 2e-4, "Al": 4e-4}
    monkeypatch.setattr(
        response,
        "_mu_total_inv_ang",
        lambda comp, energies: factors[comp[0][0]] * comp[0][1] * (energies / 1000.0),
    )
    name = f"detectors_{twin}"
    spy = Mock(wraps=getattr(_native, name))
    monkeypatch.setattr(_native, name, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    spy.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = call()
    site = _GATED.get(twin)
    if twin == "convolve_detector":
        grid, values = call.args[:2]
        site = (
            "ndimage_correlate"
            if grid is _UNIFORM
            else ("blas_gemv" if values.ndim == 1 else "blas_gemm")
        )
    if site is None or native_rounding_verified(site):
        spy.assert_called_once()
    else:
        spy.assert_not_called()
    _assert_result(actual, expected)
    if site:
        spy.reset_mock()
        monkeypatch.setattr(
            native_reference, "_verified", frozenset(native_reference.SITE_PROBES) - {site}
        )
        _assert_result(call(), expected)
        spy.assert_not_called()


@pytest.mark.parametrize(
    "call",
    [
        partial(semantics.node_bin_edges_and_widths, [1.0]),
        partial(semantics.node_bin_edges_and_widths, [1.0, 1.0]),
        partial(response.convolve_detector, _UNIFORM, 3.0, 5.0),
        partial(response.convolve_detector, _GRADED, _SPECTRUM[:4], 5.0),
        partial(response.convolve_detector, _UNIFORM, _SPECTRUM, -5.0),
        partial(_si_sensor.prep_spectrum, _SPECTRUM[:4], _GRADED, "timepix"),
        partial(_poisson, _GRADED[:4]),
    ],
)
def test_detector_validation(monkeypatch, call):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    with pytest.raises((ValueError, IndexError, RuntimeError)) as expected:
        call()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    with pytest.raises(expected.type) as actual:
        call()
    assert type(actual.value) is expected.type
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize(
    ("twin", "call"),
    [
        ("spacing_spread", partial(semantics.spacing_spread, _GRADED.astype(np.float32))),
        ("is_uniform_grid", partial(semantics.is_uniform_grid, _UNIFORM.astype(np.float32))),
        (
            "convolve_detector",
            partial(
                response.convolve_detector,
                np.geomspace(1000.0, 1200.0, 513),
                np.ones((2, 513)),
                5.0,
            ),
        ),
        ("convolve_detector", partial(response.convolve_detector, _UNIFORM, _SPECTRUM[:4], 5.0)),
    ],
)
def test_detector_fallback(monkeypatch, twin, call):
    name = f"detectors_{twin}"
    spy = Mock(wraps=getattr(_native, name))
    monkeypatch.setattr(_native, name, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    _assert_result(call(), expected)
    spy.assert_not_called()


def test_nonfinite_spacing_preserves_numpy_median(monkeypatch):
    grid = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert semantics.spacing_spread(grid) == float("inf")
    assert semantics.is_uniform_grid(grid, rtol=float("inf")) is True


def test_poisson_validates_grid_before_coercing_density(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    with pytest.raises(
        ValueError, match="^energy-grid nodes must be finite and strictly increasing$"
    ):
        _si_sensor.poisson_core([1.0, 1.0], [object(), object()], 1.0, np.random.default_rng(411))
