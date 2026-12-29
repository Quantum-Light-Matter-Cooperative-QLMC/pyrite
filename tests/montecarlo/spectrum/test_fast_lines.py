"""Fast scoring is local to a final CPU call with automatic support.

Validation: node-support-window-tail
"""

from contextlib import nullcontext

import numpy as np
import pytest

from pyrite._backend import REAL, xp
from pyrite._math_mode import math_mode_scope
from pyrite.montecarlo.runner import absorption_pruning as pruning
from pyrite.montecarlo.spectrum.cxr import _node_window as window

pytestmark = pytest.mark.skipif(
    xp is not np or np.dtype(REAL) != np.float64, reason="CPU FP64 scoring only"
)


def _lines(n):
    rng = np.random.default_rng(2225)
    grid = np.linspace(500.0, 2500.0, n)
    rows = 640 if n < 4096 else 80
    centres = rng.uniform(600.0, 2400.0, rows)
    slope = rng.uniform(0.22, 1.4, rows) if n < 4096 else rng.uniform(0.01, 0.15, rows)
    return grid, centres, slope, [rng.uniform(0.1, 1.0, rows)]


def _score(grid, centres, slope, weights, *, final=True, mode="fast", auto=True):
    tail = window.NodeTail(grid, len(weights), 100.0)
    tail.resolved_only = auto
    out = [np.zeros_like(grid) for _ in weights]
    with math_mode_scope(mode), pruning.final_lines() if final else nullcontext():
        window.accumulate_sincsq_windowed(centres, slope, weights, grid, out, tail, range(len(out)))
        tail.apply(out)
    return np.array(out)


@pytest.mark.slow
@pytest.mark.parametrize("n", [400, 4099])
def test_only_final_fast_score_uses_approximation(n):
    args = _lines(n)
    reference = _score(*args, mode="reproducible", final=False)
    np.testing.assert_array_equal(_score(*args, mode="reproducible"), reference)
    control = _score(*args, final=False)
    score = _score(*args)
    assert not np.array_equal(score, control)
    np.testing.assert_array_equal(_score(*args), score)
    np.testing.assert_array_equal(_score(*args, final=False), control)
    assert np.all(score >= 0.0)
    # Node-support margins on positive spectra. Deep sinc minima need a
    # peak-relative or integrated bound, not pointwise relative accuracy.
    assert abs(score.sum() / reference.sum() - 1.0) < 1e-3
    assert np.abs(score - reference).sum() / reference.sum() < 1e-2
    assert np.max(np.abs(score - reference)) / reference.max() < (2e-3 if n < 4096 else 1e-5)


def test_unresolved_lines_with_vanishing_central_signal_keep_direct_support():
    # All nearest samples lie at a sinc minimum. The phase step of 100 rad
    # is far enough from a multiple of pi to pass a dephasing check alone.
    grid = 1000.0 + 10.0 * np.arange(128)
    centres = np.full(512, grid[60] + np.pi)
    slopes = np.full(512, 10.0)
    args = grid, centres, slopes, [np.ones_like(centres)]
    expected = _score(*args, final=False)
    assert expected.max() > 0.0
    np.testing.assert_array_equal(_score(*args), expected)


@pytest.mark.parametrize("n", [128, 4096])
def test_user_support_multiple_targets_and_signed_weights_bypass(n):
    grid, centres, slopes, weights = _lines(n)
    # Keep the reference small while satisfying both work gates.
    if n >= 4096:
        centres, slopes, weights = centres[:32], slopes[:32], [weights[0][:32]]
    for rows, auto in (
        (weights, False),
        ([weights[0], 2 * weights[0]], True),
        ([-weights[0]], True),
    ):
        args = (grid, centres, slopes, rows)
        expected = _score(*args, final=False, auto=auto)
        np.testing.assert_array_equal(_score(*args, auto=auto), expected)


def test_short_sinc_squared_at_zeros_phase_folds_and_large_arguments():
    from pyrite.montecarlo.spectrum.cxr._fast_lines import _short_sinc2
    from pyrite.montecarlo.spectrum.cxr._vector_sin import VECTOR_SIN_LIMIT

    folds = np.arange(-100, 101) * np.pi / 2
    edge = np.nextafter(VECTOR_SIN_LIMIT, 0.0)
    phase = np.r_[
        np.linspace(-np.pi, np.pi, 4097),
        np.nextafter(folds, -np.inf),
        folds,
        np.nextafter(folds, np.inf),
        np.linspace(-edge, edge, 4097),
    ]
    actual = np.array([_short_sinc2(y) for y in phase])
    assert _short_sinc2(0.0) == 1.0
    assert np.all(actual >= 0)
    np.testing.assert_allclose(actual, np.sinc(phase / np.pi) ** 2, atol=2e-6, rtol=0.0)


@pytest.mark.parametrize("centre", [800.0, 1680.5])
def test_off_grid_or_repeating_unresolved_phase_keeps_full_support(centre):
    grid = 1000.0 + 10 * np.arange(256)
    centres = np.full(512, centre)
    phase = np.pi + (0.25 if centre < grid[0] else 1e-4)
    slopes = np.full_like(centres, phase / 10.0)
    args = grid, centres, slopes, [np.ones_like(centres)]
    reference = _score(*args, final=False)
    score = _score(*args)
    np.testing.assert_allclose(score, reference, rtol=2.5e-6, atol=2e-12 * reference.max())


def test_fast_lines_are_scoped_to_this_thread_and_reset_on_error():
    from concurrent.futures import ThreadPoolExecutor

    from pyrite.montecarlo.spectrum import _fast_scoring

    def allowed():
        return _fast_scoring.enabled("lines")

    with math_mode_scope("fast"):
        with ThreadPoolExecutor(max_workers=1) as worker, pruning.final_lines():
            assert allowed()
            assert not worker.submit(allowed).result()
        with pytest.raises(RuntimeError, match="interrupted"), pruning.final_lines():
            raise RuntimeError("interrupted")
        assert not allowed()
        record = {pruning.RECORD_KEY: {"lines": True, "threshold": 1e-8}}
        with pruning.line_pruning_session(record, None), pruning.final_lines():
            assert not allowed()
