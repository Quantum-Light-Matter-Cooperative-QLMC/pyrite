"""Installed Ferrite wheel qualification for the CXR row support plan."""

import importlib
import os
from inspect import isbuiltin

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cxr._node_window import NodeTail, row_window_plan


@pytest.fixture(scope="module")
def native_row_window():
    if os.environ.get("PYRITE_REQUIRE_FERRITE_ROW_WINDOW") == "1":
        extension = importlib.import_module("_pyrite_ferrite")
    else:
        extension = pytest.importorskip("_pyrite_ferrite")
    assert isbuiltin(getattr(extension, "spectrum_host_window_plan", None)), (
        "Install the Ferrite wheel with the compiled row-window binding"
    )
    return extension.spectrum_host_window_plan


def _native_plan(native, tail, energy, width):
    return native(
        energy,
        width,
        tail.E0,
        tail.step,
        tail.x_c,
        tail.n,
        tail.pad,
        tail.length,
        tail.resolved_only,
    )


def _assert_plan(native, tail, energy, width):
    want = row_window_plan(tail, energy, width)
    got = _native_plan(native, tail, energy, width)
    for actual, expected in zip(got, want, strict=True):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        if expected.dtype == np.float64:
            # The kernel preserves each elementary operation and its order.
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
        else:
            np.testing.assert_array_equal(actual, expected)
    return got


def test_ties_clipped_support_and_tail_modes(native_row_window):
    tail = NodeTail(np.arange(1000.0, 1064.0), 1, 2.0)
    energy = np.array([999.5, 1000.5, 1001.5, 1063.5, 800.0, 1030.0])
    width = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.1])
    node, lo, hi, mode, *_ = _assert_plan(native_row_window, tail, energy, width)
    np.testing.assert_array_equal(node, [0, 0, 2, 64, -200, 30])
    np.testing.assert_array_equal(lo, [0, 0, 0, 61, 0, 0])
    np.testing.assert_array_equal(hi, [3, 3, 5, 63, -198, 63])
    np.testing.assert_array_equal(mode, [0, 0, 0, 0, 2, 1])


def test_padding_exterior_can_reach_band_without_widening(native_row_window):
    tail = NodeTail(np.arange(1000.0, 1064.0), 1, 2.0)
    energy = np.array([935.0, 1128.0])
    # Both centres lie immediately beyond padding. Only one reaches the grid.
    width = np.array([2.0 / 67.0, 1.0])
    _, lo, hi, mode, *_ = _assert_plan(native_row_window, tail, energy, width)
    np.testing.assert_array_equal(lo, [0, 126])
    np.testing.assert_array_equal(hi, [2, 63])
    np.testing.assert_array_equal(mode, [1, 2])


def test_resolved_only_and_capped_radius(native_row_window):
    tail = NodeTail(np.arange(1000.0, 1064.0), 1, 2.0)
    tail.resolved_only = True
    threshold = np.pi / 4.0
    width = np.array([threshold, np.nextafter(threshold, np.inf), 1e-30])
    energy = np.array([1030.0, 1030.0, 1030.0])
    _, lo, hi, mode, *_ = _assert_plan(native_row_window, tail, energy, width)
    np.testing.assert_array_equal(lo, [27, 0, 0])
    np.testing.assert_array_equal(hi, [33, 63, 63])
    np.testing.assert_array_equal(mode, [0, 1, 1])


def test_realistic_row_batch_matches_numpy(native_row_window):
    tail = NodeTail(np.arange(500.0, 4000.0, 0.09375), 1, 100.0)
    rng = np.random.default_rng(1191)
    energy = rng.uniform(-3000.0, 15000.0, 1500)
    width = np.pi / rng.uniform(1.0, 60.0, energy.size)
    _assert_plan(native_row_window, tail, energy, width)


def test_empty_and_invalid_input_vectors(native_row_window):
    tail = NodeTail(np.arange(1000.0, 1064.0), 1, 2.0)
    empty = np.empty(0)
    _assert_plan(native_row_window, tail, empty, empty)
    with pytest.raises(ValueError, match="must have one length"):
        _native_plan(native_row_window, tail, np.ones(1), empty)
    with pytest.raises(ValueError, match="E_r must be C-contiguous"):
        _native_plan(native_row_window, tail, np.ones(4)[::2], np.ones(2))
