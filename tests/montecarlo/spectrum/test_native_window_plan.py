"""``row_window_plan`` under ``rust`` is the bit-exact ``spectrum_host_window_plan``.

Validation: node-support-window-tail
"""

import warnings
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.spectrum.cxr import _node_window


def _tail(resolved_only):
    tail = _node_window.NodeTail(1000.0 + 47.5 * np.arange(400), 1, 30.0)
    tail.resolved_only = resolved_only
    return tail


def _lines(seed=227):
    """Centres inside, beside and far outside the grid, exact half-node ties,
    widths from tiny to broad, and the non-finite and zero inputs."""
    rng = np.random.default_rng(seed)
    E0, step = 1000.0, 47.5
    centres = np.concatenate(
        [
            rng.uniform(E0 - 2e3, E0 + 400 * step + 2e3, 4000),
            E0 + (np.arange(-3, 403) + 0.5) * step,
            [1e9, -1e9, 1e300, np.nan, np.inf, -np.inf, E0, E0 + 399 * step],
        ]
    )
    widths = np.concatenate(
        [
            10.0 ** rng.uniform(-7, 1, centres.size - 8),
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, np.nan],
        ]
    )
    return centres, widths


def _bits(array):
    array = np.asarray(array)
    return array.view(np.uint64) if array.dtype == np.float64 else array


@pytest.mark.parametrize("resolved_only", [False, True])
@pytest.mark.parametrize("threads", [1, 3])
def test_native_window_plan_is_bit_identical(monkeypatch, resolved_only, threads):
    tail = _tail(resolved_only)
    centres, widths = _lines()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # NaN/inf casts warn in NumPy
        want = _node_window.row_window_plan(tail, centres, widths)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(_node_window, "get_num_threads", lambda: threads)
    spy = Mock(wraps=_native.spectrum_host_window_plan)
    monkeypatch.setattr(_native, "spectrum_host_window_plan", spy)
    got = _node_window.row_window_plan(tail, centres, widths)
    spy.assert_called_once()
    assert len(got) == len(want) == 7
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(_bits(a), _bits(b))


def test_window_plan_keeps_the_reference_off_route(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the native twin must not run here")

    monkeypatch.setattr(_native, "spectrum_host_window_plan", refuse)
    tail = _tail(False)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    _node_window.row_window_plan(tail, np.array([5000.0]), np.array([0.5]))
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    # 2-D lines and NumPy's raise error state keep the NumPy plan.
    _node_window.row_window_plan(tail, np.full((2, 2), 5000.0), np.full((2, 2), 0.5))
    with np.errstate(invalid="raise"):
        _node_window.row_window_plan(tail, np.array([5000.0]), np.array([0.5]))
