"""Bit parity for the SciPy peak-finding paths used by result metrics."""

import subprocess
import sys
import warnings
from unittest.mock import Mock

import numpy as np
import pytest
import scipy.signal
from scipy.signal import find_peaks, peak_widths
from scipy.signal._peak_finding_utils import PeakPropertyWarning

from pyrite import _native
from pyrite._util.native_reference import calibrate
from pyrite.results import Settings, cxr_index, cxr_metrics, cxr_quality, metrics
from pyrite.results import _peaks as dispatch


@pytest.fixture
def calibrated():
    if dispatch._WIDTH_SITE not in calibrate(dispatch._WIDTH_SITE):
        pytest.skip("Installed SciPy peak contour rounding is not reproducible")


def _check_arrays(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _call_with_warnings(func, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [(w.category, str(w.message)) for w in caught]


def _edge_spectra():
    lo = np.nextafter(1.0, 2.0)
    hi = np.nextafter(lo, 2.0)
    tiny = np.finfo(np.float64).smallest_subnormal
    return [
        [],
        [0.0],
        [1.0, 0.0],
        [1.0] * 12,
        [0.0] * 12,
        [0.0, 2.0, 0.0],
        [3.0, 3.0, 2.0, 1.0, 2.0, 3.0],
        [0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 0.0],
        [1.0, 0.0, 0.0, 3.0, -1.0, -1.0, 2.0, 0.0, 4.0],
        [-1.0, -0.0, 0.0, -1.0],
        [lo, hi, lo, hi, lo],
        [0.0, 3 * tiny, 0.0],
        [-1e308, 1e308, -1e308],
        [0.0, np.inf, 0.0, np.nan, 0.0, 2.0, 0.0],
        [-np.inf] * 4,
        [0.0, np.inf, np.inf],
        [0.0, -np.nan, np.nan, 0.0],
    ]


def _spectra():
    for spec in _edge_spectra():
        yield np.asarray(spec, dtype=np.float64)
    rng = np.random.default_rng(851)
    for size in rng.integers(3, 650, size=96):
        yield rng.normal(size=size)
        yield rng.integers(0, 8, size=size).astype(np.float64)
        nodes = np.linspace(-2.0, 2.0, size)
        yield np.exp(-(nodes**2)) + 0.02 * rng.random(size)


@pytest.mark.parametrize("filter_height", [True, False])
def test_find_peaks_matches_scipy(calibrated, filter_height):
    for spec in _spectra():
        for floor in (0.0, 0.17, 2.0, np.nan):
            height = floor if filter_height else None
            (expected_peaks, expected_props), expected_warnings = _call_with_warnings(
                find_peaks, spec, height=height, prominence=floor, width=0
            )
            (actual_peaks, actual_props), actual_warnings = _call_with_warnings(
                _native.results_find_peaks, spec, floor, height
            )
            _check_arrays(actual_peaks, expected_peaks)
            assert list(actual_props) == list(expected_props)
            for key in expected_props:
                _check_arrays(actual_props[key], expected_props[key])
            assert actual_warnings == expected_warnings


def test_peak_width_matches_scipy(calibrated):
    for spec in _spectra():
        if not spec.size:
            continue
        for peak in {0, spec.size - 1, int(np.argmax(spec)), spec.size // 2}:
            expected, expected_warnings = _call_with_warnings(peak_widths, spec, [peak])
            actual, actual_warnings = _call_with_warnings(_native.results_peak_width, spec, peak)
            assert isinstance(actual, tuple)
            for actual_array, expected_array in zip(actual, expected, strict=True):
                _check_arrays(actual_array, expected_array)
            assert actual_warnings == expected_warnings


def test_peak_property_warning_can_be_an_error(calibrated):
    with warnings.catch_warnings():
        warnings.simplefilter("error", PeakPropertyWarning)
        with pytest.raises(PeakPropertyWarning, match="prominence of 0"):
            _native.results_peak_width(np.array([3.0, 2.0, 1.0]), 0)
        lo = np.nextafter(1.0, 2.0)
        hi = np.nextafter(lo, 2.0)
        with pytest.raises(PeakPropertyWarning, match="width of 0"):
            _native.results_find_peaks(np.array([lo, hi, lo]), 0.0)


def test_metrics_match_across_backends(monkeypatch, calibrated):
    rng = np.random.default_rng(232)
    finite = [s for s in _spectra() if s.size and np.isfinite(s).all()][:50]
    for spec in finite:
        # A nonuniform grid exposes any differences in the fractional crossings.
        energy = 1000.0 + rng.uniform(0.1, 2.0, spec.size).cumsum()
        record = {"E_grid": energy, "spec": spec, "brem": rng.random(spec.size), "scale": 2.5}
        for metric in ("sharpness", "prominence", "max"):
            monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
            expected_index = cxr_index(spec, metric=metric)
            expected_quality = cxr_quality(spec)
            expected = cxr_metrics(record, Settings(), metric=metric)

            monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
            assert cxr_index(spec, metric=metric) == expected_index
            _check_arrays(np.asarray(cxr_quality(spec)), np.asarray(expected_quality))
            actual = cxr_metrics(record, Settings(), metric=metric)
            assert list(actual) == list(expected)
            _check_arrays(np.array(list(actual.values())), np.array(list(expected.values())))


def test_metrics_dispatch_at_call_time(monkeypatch, calibrated):
    native_find = Mock(wraps=_native.results_find_peaks)
    native_width = Mock(wraps=_native.results_peak_width)
    scipy_find = Mock(wraps=find_peaks)
    scipy_width = Mock(wraps=peak_widths)
    monkeypatch.setattr(_native, "results_find_peaks", native_find)
    monkeypatch.setattr(_native, "results_peak_width", native_width)
    # The fallback imports SciPy at call time, so patch the SciPy module itself.
    monkeypatch.setattr(scipy.signal, "find_peaks", scipy_find)
    monkeypatch.setattr(scipy.signal, "peak_widths", scipy_width)
    spec = np.array([0.0, 99.0, 3.0, 99.0, 0.0, 99.0])[::2]
    record = {"E_grid": np.arange(3.0), "spec": spec, "brem": np.ones(3), "scale": 1.0}

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    cxr_metrics(record, Settings())
    scipy_find.assert_called_once()
    scipy_width.assert_called_once()
    native_find.assert_not_called()
    native_width.assert_not_called()

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    cxr_metrics(record, Settings())
    scipy_find.assert_called_once()
    scipy_width.assert_called_once()
    native_find.assert_called_once()
    native_width.assert_called_once()
    assert native_find.call_args.args[0].flags.c_contiguous
    assert native_width.call_args.args[0].flags.c_contiguous

    monkeypatch.setattr(dispatch, "native_rounding_verified", lambda *_: False)
    cxr_metrics(record, Settings())
    assert scipy_find.call_count == scipy_width.call_count == 2
    native_find.assert_called_once()
    native_width.assert_called_once()


def test_metrics_import_defers_scipy_signal():
    # scipy.signal costs a quarter second to import; routed calls never need it.
    script = "import sys, pyrite.results.metrics; assert 'scipy.signal' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_empty_peaks_short_circuit(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    search = Mock(side_effect=AssertionError)
    monkeypatch.setattr(metrics, "find_peaks_props", search)
    for spec in (np.array([]), np.zeros(9), -np.ones(9)):
        peaks, props, smax = metrics._find_peaks_props(spec, 0.03)
        assert peaks.size == 0 and props == {} and smax <= 0.0
    search.assert_not_called()


@pytest.mark.parametrize(
    "spec",
    [
        [],
        np.ones((2, 2)),
        np.ones(3, dtype=np.float32),
        np.ones(3, dtype=np.dtype("=f8").newbyteorder("S")),
        np.arange(6.0)[::2],
        np.ndarray(3, dtype=np.float64, buffer=bytearray(25), offset=1),
    ],
)
def test_invalid_spectrum_names_argument(spec):
    with pytest.raises(ValueError, match="spec"):
        _native.results_find_peaks(spec, 0.0)
    with pytest.raises(ValueError, match="spec"):
        _native.results_peak_width(spec, 0)


@pytest.mark.parametrize("peak", [-1, 3, 2**100, 1.0, "1", [1]])
def test_invalid_peak_names_argument(peak):
    with pytest.raises(ValueError, match="peak"):
        _native.results_peak_width(np.arange(3.0), peak)


@pytest.mark.parametrize("arg", ["prominence", "height"])
def test_invalid_floor_names_argument(arg):
    kwargs = {"prominence": 0.0, arg: [0.0]}
    with pytest.raises(ValueError, match=arg):
        _native.results_find_peaks(np.arange(3.0), **kwargs)
