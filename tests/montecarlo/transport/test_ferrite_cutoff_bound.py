"""Installed-wheel qualification for Ferrite's transport cutoff bounds."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from inspect import isbuiltin
from pathlib import Path

import numpy as np
import pytest
from numba import config

from pyrite.montecarlo.transport import _jit_cutoff_bound as reference


@pytest.fixture(scope="module")
def native():
    site = os.environ.get("PYRITE_TEST_FERRITE_CUTOFF_SITE")
    extension = import_module("_pyrite_ferrite") if site else pytest.importorskip("_pyrite_ferrite")
    compiled = import_module(extension.abi_version.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if site:
        assert not config.DISABLE_JIT, "Run the forced comparison with NUMBA_DISABLE_JIT=0"
        assert Path(compiled.__file__).resolve().is_relative_to(Path(site).resolve())
    return extension


def _compare(initial, call_reference, call_native, *inputs):
    expected = initial.copy()
    untouched = initial.copy()
    assert isbuiltin(call_native)
    accepted = call_reference(expected, *inputs)
    actual, ok = call_native(initial, *inputs)
    assert ok is accepted
    np.testing.assert_array_equal(initial, untouched)
    # A platform's compiled exp may differ from Rust's platform libm by a ULP.
    np.testing.assert_allclose(actual, expected, rtol=2 * np.finfo(float).eps, atol=0)
    return actual, ok


@pytest.mark.parametrize("bad", [None, 0.0, np.inf, np.nan, 1.0, -1e-10])
def test_lut_rows_and_partial_refusal(native, bad):
    lut = np.array([[-2.0, -4.0, -1.0], [-0.5, -2.0, -1.5]])
    if bad is not None:
        lut[1, -1] = bad
    initial = np.array([20.0, 30.0])
    actual, ok = _compare(initial, reference.lut_cutoff_bound, native.cutoff_lut_bound, lut)
    assert ok is (bad is None)
    np.testing.assert_array_equal(actual, [4.0, 2.0 if ok else 30.0])


@pytest.mark.parametrize(
    ("enabled", "second_count", "second_node", "success"),
    [
        (True, 3, -4.0, True),
        (False, 3, -4.0, False),
        (True, 0, -4.0, False),
        (True, -1, -4.0, False),
        (True, 3, -700.0, False),
        (True, 3, np.nan, False),
    ],
)
def test_sbethe_counts_floor_and_partial_refusal(
    native, enabled, second_count, second_node, success
):
    logs = np.array([[-2.0, -1.0, np.nan], [-5.0, -3.0, second_node]])
    counts = np.array([2, second_count], dtype=np.int64)
    actual, ok = _compare(
        np.array([20.0, 30.0]),
        reference.sbethe_cutoff_bound,
        native.cutoff_sbethe_bound,
        enabled,
        counts,
        logs,
    )
    assert ok is success
    expected_first = np.exp(-1.0) if enabled else 20.0
    assert actual[0] == pytest.approx(expected_first)
    assert actual[1] == pytest.approx(np.exp(-3.0) if success else 30.0)


def _soft_table():
    # Two packed three-node rows. The first of each moment triplet is the soft
    # stopping rate, the second and third are irrelevant to this bound.
    return np.array(
        [
            11.0,
            20.0,
            0.0,
            3.0,
            3.0,
            3.0,
            1000,
            2000,
            3000,
            1500,
            2500,
            3500,
            0,
            0,
            0,
            0,
            0,
            0,
            3,
            100,
            100,
            4,
            100,
            100,
            5,
            100,
            100,
            6,
            100,
            100,
            8,
            100,
            100,
            7,
            100,
            100,
        ],
        dtype=np.float64,
    )


@pytest.mark.parametrize(
    ("ok", "second_value", "cutoffs", "success", "partial"),
    [
        (True, 8.0, [1.5, 2], True, True),
        (True, 8.0, [1.25, 2], False, True),
        (True, -8.0, [1.5, 2], False, True),
        (True, np.nan, [1.5, 2], False, True),
        (False, 8.0, [1.5, 2], False, False),
        (True, 8.0, [], False, False),
    ],
)
def test_soft_moments_and_cutoff_coverage(native, ok, second_value, cutoffs, success, partial):
    plasma = _soft_table()
    plasma[30] = second_value
    initial = np.array([0.25, 0.5])
    expected = initial.copy()
    nel = np.array([1, 2], dtype=np.int64)
    cutoffs = np.asarray(cutoffs, dtype=np.float64)
    ref_ok = reference.add_soft_moment_bound(ok, expected, nel, plasma, cutoffs)
    actual, native_ok = native.cutoff_add_soft_moment_bound(ok, initial, nel, plasma, cutoffs)
    assert isbuiltin(native.cutoff_add_soft_moment_bound)
    assert native_ok is ref_ok is success
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, [0.255 if partial else 0.25, 0.508 if success else 0.5])
    np.testing.assert_array_equal(initial, [0.25, 0.5])


def test_malformed_packed_metadata_refuses_safely(native):
    plasma = _soft_table()
    plasma[3] = 20.0  # second layer starts beyond the three packed columns
    initial = np.array([0.25, 0.5])
    actual, ok = native.cutoff_add_soft_moment_bound(
        True, initial, np.array([1, 2], dtype=np.int64), plasma, np.array([2.0])
    )
    assert not ok
    np.testing.assert_array_equal(actual, [0.255, 0.5])


@pytest.mark.parametrize(
    ("bound", "ok", "success"), [(1.5, True, True), (0.0, True, False), (2, False, False)]
)
def test_widening_includes_conservative_margin(native, bound, ok, success):
    initial = np.array([2.0, bound], dtype=np.float64)
    expected = initial.copy()
    expected_ok = reference.widen_cutoff_bound(ok, expected)
    actual, native_ok = native.cutoff_widen_bound(ok, initial)
    assert isbuiltin(native.cutoff_widen_bound)
    assert native_ok is expected_ok is success
    np.testing.assert_array_equal(actual, expected)
    if success:
        assert np.all(actual > initial)


def test_idle_uses_strict_rounded_threshold(native):
    assert isbuiltin(native.cutoff_solve_idle)
    for lazy, energy, cutoff, bound in [
        (True, 2.0, 1.0, 0.5),
        (False, 2.0, 1.0, 0.0),
        (True, 1.0, 2.0, 0.0),
    ]:
        for step in [np.nextafter(2.0, 0), 2.0, np.nextafter(2.0, np.inf)]:
            assert native.cutoff_solve_idle(lazy, bound, energy, cutoff, step) is (
                reference.cutoff_solve_idle(lazy, bound, energy, cutoff, step)
            )
    with pytest.raises(ZeroDivisionError):
        native.cutoff_solve_idle(True, 0.0, 2.0, 1.0, 2.0)
