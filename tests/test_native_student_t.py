"""Bounded parity of the native Student-t quantile and the routed ``_t``.

The Rust core solves the A&S 26.7.3/26.7.4 tail identities with a safeguarded
Newton iteration; parity with ``scipy.stats.t.ppf`` is a stated relative
accuracy bound (1e-12), not bit-exactness.
"""

import math
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.stats import t as student_t

from pyrite import _native
from pyrite.montecarlo.channeling.axial_depth_calibration import _t

DFS = (1, 2, 3, 4, 5, 7, 10, 30, 100, 1000)


def _p_grid():
    """Log-spaced toward both ends of [1e-12, 1 - 1e-12], plus 0.5 +- 1e-10."""
    tail = np.geomspace(1e-12, 0.49, 100)
    return np.concatenate((tail, [0.5 - 1e-10, 0.5 + 1e-10], 1.0 - tail[::-1]))


@pytest.fixture(autouse=True)
def _clean_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)


@pytest.mark.parametrize("df", DFS)
def test_grid_parity_with_scipy(df):
    tail = np.geomspace(1e-12, 0.49, 100)
    grid = np.concatenate((tail, 1.0 - tail[::-1]))
    worst = 0.0
    worst_p = None
    for p in grid:
        ours = _native.special_t_ppf(float(p), df)
        ref = float(student_t.ppf(float(p), df))
        rel = abs(ours - ref) / abs(ref)
        if rel > worst:
            worst, worst_p = rel, float(p)
    print(f"df={df:5d} tail-grid worst rel err = {worst:.3g} at p={worst_p}")
    assert worst <= 1e-12, f"df={df}: worst rel err {worst:.3g} at p={worst_p}"
    # Near the median the exact quantile is t = (p - 0.5)/C_nu + O(t^3) with
    # t ~ 1e-10, so the linear term is exact to ~1e-20 relative; scipy's own
    # ppf only has ~1e-16 absolute accuracy there (it returns exactly 0.0 for
    # df=4 at 0.5 - 1e-10), so compare against the analytic slope and report
    # the scipy difference.
    c_nu = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - 0.5 * math.log(df * math.pi))
    for p in (0.5 - 1e-10, 0.5 + 1e-10):
        ours = _native.special_t_ppf(p, df)
        expected = (p - 0.5) / c_nu
        ref = float(student_t.ppf(p, df))
        print(
            f"df={df:5d} p={p!r}: ours={ours:.17g} analytic={expected:.17g} "
            f"scipy={ref:.17g} scipy abs err={abs(ours - ref):.3g}"
        )
        assert ours == pytest.approx(expected, rel=1e-12), (df, p, ours, expected)


def test_closed_forms():
    for p in (1e-12, 1e-6, 0.01, 0.25, 0.4, 0.49, 0.6, 0.9, 0.999999):
        q = min(p, 1.0 - p)
        sign = 1.0 if p > 0.5 else -1.0
        # df = 1: t = cot(pi q) (the stable evaluation of tan(pi (0.5 - q)))
        expected = 1.0 / math.tan(math.pi * q) if q < 0.25 else math.tan(math.pi * (0.5 - q))
        assert _native.special_t_ppf(p, 1) == pytest.approx(sign * expected, rel=1e-15)
        # df = 2: t = (1 - 2q) / sqrt(2 q (1 - q))
        expected = (1.0 - 2.0 * q) / math.sqrt(2.0 * q * (1.0 - q))
        assert _native.special_t_ppf(p, 2) == pytest.approx(sign * expected, rel=1e-15)
    assert _native.special_t_ppf(0.75, 1) == pytest.approx(1.0, rel=1e-15)


def test_symmetry_and_median():
    for df in DFS:
        assert _native.special_t_ppf(0.5, df) == 0.0
        for p in (0.25, 0.125, 0.375):
            assert _native.special_t_ppf(p, df) == -_native.special_t_ppf(1.0 - p, df)
        for p in (0.4, 1e-6, 0.9):
            a = _native.special_t_ppf(p, df)
            b = _native.special_t_ppf(1.0 - p, df)
            assert abs(a + b) <= 1e-9 * abs(a)


@pytest.mark.parametrize("p", [0.0, 1.0, -0.5, 1.5, math.nan, math.inf])
def test_bad_p_raises_value_error(p):
    with pytest.raises(ValueError, match="p must lie strictly inside"):
        _native.special_t_ppf(p, 10)


@pytest.mark.parametrize("df", [0, -3, 1001, 10**30, 2.5, "3"])
def test_bad_df_raises_value_error(df):
    with pytest.raises(ValueError, match="df must be an integer"):
        _native.special_t_ppf(0.975, df)


@pytest.mark.parametrize("backend", ["numba", "rust"])
@pytest.mark.parametrize("batches", [2, 5, 11, 101, 200, 1001])
def test_routed_t_matches_scipy_on_both_backends(monkeypatch, backend, batches):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    for alpha in (0.05, 0.01, 1e-6, 1e-12):
        got = _t(alpha, batches)
        ref = float(student_t.ppf(1.0 - alpha, batches - 1))
        assert got == pytest.approx(ref, rel=1e-12), (backend, batches, alpha, got, ref)


def test_rust_routes_out_of_scope_df_to_scipy(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    spy = Mock(wraps=_native.special_t_ppf)
    monkeypatch.setattr(_native, "special_t_ppf", spy)
    # df = 1001 and non-integer df fall back to SciPy under rust.
    for batches in (1002, 2.5):
        got = _t(0.05, batches)
        ref = float(student_t.ppf(0.95, batches - 1))
        assert got == ref
    spy.assert_not_called()


def test_numba_never_calls_the_binding(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    spy = Mock(side_effect=AssertionError("numba must not call the binding"))
    monkeypatch.setattr(_native, "special_t_ppf", spy)
    got = _t(0.05, 200)
    assert got == float(student_t.ppf(0.95, 199))
    spy.assert_not_called()


def test_rust_calls_the_binding(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    spy = Mock(wraps=_native.special_t_ppf)
    monkeypatch.setattr(_native, "special_t_ppf", spy)
    got = _t(0.05, 200)
    assert got == pytest.approx(float(student_t.ppf(0.95, 199)), rel=1e-12)
    spy.assert_called_once_with(0.95, 199)
