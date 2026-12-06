"""Parity for the bounded result-metrics calls, using the compiled CPU wheel."""

import os
import warnings
from importlib import import_module
from importlib.machinery import ExtensionFileLoader

import numpy as np
import pytest
from scipy.signal import find_peaks, peak_widths
from scipy.signal._peak_finding_utils import PeakPropertyWarning

from pyrite.results import Settings, metrics
from pyrite.results._ferrite_peaks import FerritePeaks


@pytest.fixture(scope="module")
def native():
    if os.environ.get("PYRITE_TEST_FERRITE_PEAKS") != "1":
        pytest.skip("Set PYRITE_TEST_FERRITE_PEAKS=1 and install the Ferrite wheel.")
    adapter = FerritePeaks()
    wheel = import_module("_pyrite_ferrite")
    for name in ("results_find_peaks", "results_peak_width"):
        binding = getattr(wheel, name)
        compiled = import_module(binding.__module__)
        assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    return adapter


def _spectra():
    tiny = np.finfo(np.float64).smallest_subnormal
    near = np.nextafter(1.0, 2.0)
    for spec in (
        [],
        [2.0],
        [1.0, 0.0],
        [1.0] * 12,
        [0.0] * 12,
        [0.0, 2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 0.0],
        [1.0, 0.0, 0.0, 3.0, -1.0, -1.0, 2.0, 0.0, 4.0],
        [0.0, 3.0, 1.0, 0.0, np.nan, -1.0, 4.0, 1.0],
        [np.nan, 2.0, 0.0],
        [-1.0, -0.0, 0.0, -1.0],
        [near, np.nextafter(near, 2.0), near],
        [0.0, 3 * tiny, 0.0],
        [-1e308, 1e308, -1e308],
        [0.0, np.inf, np.inf, 0.0],
        [0.0, -np.inf, np.nan, -np.inf],
    ):
        yield np.asarray(spec, dtype=np.float64)
    rng = np.random.default_rng(851)
    for size in (31, 400, 4096):
        yield rng.random(size)
        yield rng.normal(size=size)
        yield rng.integers(0, 8, size=size).astype(np.float64)
    yield rng.random(800)[::2]
    yield rng.random(400).astype(np.float32)


def _check_array(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)
    if actual.dtype == np.float64:
        # Require zero ULP, including signed zeros. NaN payloads are platform-dependent.
        valid = ~np.isnan(expected)
        np.testing.assert_array_equal(
            actual[valid].view(np.uint64), expected[valid].view(np.uint64)
        )


def _call(func, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    return result, [(item.category, str(item.message)) for item in caught]


@pytest.mark.parametrize("height_condition", [False, True])
def test_find_peaks_matches_scipy(native, height_condition):
    for spec in _spectra():
        for floor in (0.0, 0.17, 2.0, np.nan):
            options = {
                "prominence": floor,
                "height": floor if height_condition else None,
                "width": 0,
            }
            (want_peaks, want_props), want_warn = _call(find_peaks, spec, **options)
            (got_peaks, got_props), got_warn = _call(native.find_peaks, spec, **options)
            _check_array(got_peaks, want_peaks)
            assert list(got_props) == list(want_props)
            for name in want_props:
                _check_array(got_props[name], want_props[name])
            assert got_warn == want_warn


def test_widths_match_scipy(native):
    for spec in _spectra():
        if spec.size == 0:
            with pytest.raises(ValueError, match="valid index"):
                native.peak_widths(spec, [0], rel_height=0.5)
            continue
        for peak in {0, int(np.argmax(spec)), spec.size // 2, spec.size - 1}:
            want, want_warn = _call(peak_widths, spec, [peak], rel_height=0.5)
            got, got_warn = _call(native.peak_widths, spec, [peak], rel_height=0.5)
            for actual, expected in zip(got, want, strict=True):
                _check_array(actual, expected)
            assert got_warn == want_warn


def test_warning_can_be_an_error(native):
    with warnings.catch_warnings():
        warnings.simplefilter("error", PeakPropertyWarning)
        with pytest.raises(PeakPropertyWarning, match="prominence of 0"):
            native.peak_widths([3.0, 2.0, 1.0], [0], rel_height=0.5)
        base = np.nextafter(1.0, 2.0)
        with pytest.raises(PeakPropertyWarning, match="width of 0"):
            native.find_peaks([base, np.nextafter(base, 2.0), base], prominence=0.0, width=0)


def test_cxr_metrics_match_through_forced_bindings(native, monkeypatch):
    settings = Settings()
    rng = np.random.default_rng(232)
    for spec in _spectra():
        if not spec.size or not np.isfinite(spec).all() or float(np.max(np.abs(spec))) > 1e300:
            continue
        energy = 1000.0 + rng.uniform(0.1, 2.0, spec.size).cumsum()
        record = {"E_grid": energy, "spec": spec, "brem": rng.random(spec.size), "scale": 2.5}
        for metric in ("sharpness", "prominence", "max"):
            reference = metrics.cxr_metrics(record, settings, metric=metric)
            index = metrics.cxr_index(spec, metric=metric)
            quality = metrics.cxr_quality(spec)
            with monkeypatch.context() as forced:
                forced.setattr(metrics, "find_peaks", native.find_peaks)
                forced.setattr(metrics, "peak_widths", native.peak_widths)
                actual = metrics.cxr_metrics(record, settings, metric=metric)
                assert metrics.cxr_index(spec, metric=metric) == index
                _check_array(np.asarray(metrics.cxr_quality(spec)), np.asarray(quality))
            assert list(actual) == list(reference)
            _check_array(np.array(list(actual.values())), np.array(list(reference.values())))


@pytest.mark.parametrize("boundary", [False, True])
def test_cxr_metrics_warning_visibility(native, monkeypatch, boundary):
    base = np.nextafter(1.0, 2.0)
    spec = np.array([3.0, 2.0, 1.0] if boundary else [base, np.nextafter(base, 2.0), base])
    record = {"E_grid": np.arange(3.0), "spec": spec, "brem": np.ones(3), "scale": 1.0}
    args = (record, Settings())
    _, expected = _call(metrics.cxr_metrics, *args, rel_prominence=0.0)
    monkeypatch.setattr(metrics, "find_peaks", native.find_peaks)
    monkeypatch.setattr(metrics, "peak_widths", native.peak_widths)
    _, actual = _call(metrics.cxr_metrics, *args, rel_prominence=0.0)
    assert expected == ([] if boundary else [(PeakPropertyWarning, "some peaks have a width of 0")])
    assert actual == expected
