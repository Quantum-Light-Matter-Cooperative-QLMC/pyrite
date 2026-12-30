"""Opt-in CuPy scoring admission, interval geometry and finite-line anchors."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._backend import BACKEND, CUPY_BACKENDS
from pyrite._math_mode import math_mode_scope
from pyrite.montecarlo.runner import absorption_pruning
from pyrite.montecarlo.spectrum import _fast_scoring
from pyrite.montecarlo.spectrum.cxr import _fast_device as fast
from pyrite.montecarlo.spectrum.cxr._setup import SpectrumRequest

device = pytest.mark.skipif(BACKEND.name not in CUPY_BACKENDS, reason="CuPy GPU required")


def _setup(**changes):
    grid = np.linspace(300.0, 2300.0, 4103)
    return SimpleNamespace(
        request=SpectrumRequest({}, grid, "silicon", [], **changes),
        E_grid_host=grid,
        grouped=False,
        row_tail=None,
    )


def test_final_device_scope_excludes_decisions_and_pruning(monkeypatch):
    cupy = SimpleNamespace(__name__="cupy")
    monkeypatch.setattr(_fast_scoring, "xp", cupy)
    st = _setup()
    with math_mode_scope("reproducible"), absorption_pruning.final_lines():
        assert fast.plan_for(st, cupy) is None
    with math_mode_scope("fast"):
        assert fast.plan_for(st, cupy) is None
        with absorption_pruning.final_continuum_pruning({}, None):
            assert _fast_scoring.enabled("continuum") == (_fast_scoring.REAL == np.float64)
            assert fast.plan_for(st, cupy) is None
        record = {absorption_pruning.RECORD_KEY: {"lines": True, "threshold": 1e-8}}
        with (
            absorption_pruning.line_pruning_session(record, None),
            absorption_pruning.final_lines(),
        ):
            assert fast.plan_for(st, cupy) is None
        with absorption_pruning.final_lines():
            assert fast.plan_for(st, np) is None
            assert fast.plan_for(st, cupy).levels
            st.grouped = True
            assert fast.plan_for(st, cupy) is None
            st.grouped = False
            st.row_tail = object()
            assert fast.plan_for(st, cupy) is None
        assert fast.plan_for(st, cupy) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"node_support_cutoff": None},
        {"node_support_cutoff": 100.0},
        {"sinc_cutoff": 10.0},
        {"line_quadrature": "bin_mean"},
        {"coherent": True},
        {"components": True},
        {"temporal": {}},
        {"_stokes": "total"},
        {"coefficient_capture": {}},
    ],
)
def test_incompatible_line_requests_do_not_build_plans(monkeypatch, changes):
    cupy = SimpleNamespace(__name__="cupy")
    monkeypatch.setattr(_fast_scoring, "xp", cupy)
    with math_mode_scope("fast"), absorption_pruning.final_lines():
        assert fast.plan_for(_setup(**changes), cupy) is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_levels_bound_every_tile_including_the_shifted_last_tile(dtype):
    grid = np.geomspace(800.0, 9000.0, 8193).astype(dtype)
    plan = fast._plan(grid)
    widths, limits = zip(*plan.levels, strict=True)
    assert widths[0] == 8192
    assert widths[-1] == (32 if dtype == np.float32 else 20)
    assert np.all(np.diff(limits) > 0)
    for width, limit in plan.levels:
        for start in range(0, grid.size, width):
            left = min(start, grid.size - width)
            span = float(grid[left + width - 1]) - float(grid[left])
            assert span * limit <= 5
            assert dtype(limit) == limit
    adjacent = dtype(1024) + np.arange(8193, dtype=dtype) * np.spacing(dtype(1024))
    assert min(w for w, _ in fast._plan(adjacent).levels) >= 64


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_extra_short_intervals_require_large_double_precision_batches(dtype):
    plan = fast._plan(np.linspace(500.0, 3000.0, 20_000, dtype=dtype))
    powers = {1 << e for e in range(5, 15)}
    assert not plan.for_batch(25_599)
    assert set(dict(plan.for_batch(25_600))) == powers
    mid = set(dict(plan.for_batch(100_000)))
    fine = set(dict(plan.for_batch(800_000)))
    if dtype == np.float32:
        assert mid == fine == powers
    else:
        assert mid - powers == {24, 48, 96, 192, 384}
        assert powers < mid < fine
        assert {20, 28, 640, 768, 896} <= fine
        assert len(fine) == len(plan.levels) == 28


def test_grid_and_work_guards():
    grid = np.linspace(10.0, 20.0, 8000)
    assert fast._plan(grid[:400]).levels == ()  # Direct FP64 reduction.
    assert fast._plan(grid[:400].astype(np.float32)) is None
    for bad in (
        grid[:1],
        grid[::-1],
        np.ones_like(grid),
        grid - 10,
        grid[:, None],
        grid.astype(int),
    ):
        assert fast._plan(bad) is None
    grid[1] = np.nan
    assert fast._plan(grid) is None
    grid = np.linspace(1.0, 2.0, 8000, dtype=np.float32)
    lines = np.ones(16, dtype=grid.dtype)
    out = np.full(grid.size, 0.125)
    assert not fast.try_accumulate(
        fast._plan(grid), lines, lines, lines, grid, out, config=object()
    )
    np.testing.assert_array_equal(out, 0.125)


def _mixture(grid):
    # Exact grid hits at the two edges, a broad floor, negative and large
    # positive phases, plus one sharp line narrower than the node step.
    rng = np.random.default_rng(601)
    centres = np.r_[grid[0], grid[-1], grid[31], grid[99], rng.uniform(780, 1250, 271)]
    slopes = np.r_[0, 0.03, 820.0, 1e-9, np.geomspace(0.0001, 20, 271)]
    weights = np.r_[0.001, 0.15, 1.0, 0.001, rng.uniform(0, 0.2, 271)]
    return tuple(x.astype(grid.dtype) for x in (centres, slopes, weights))


def _reference(grid, centres, slopes, weights):
    # Independent normalized sinc on exactly the staged input values.
    delta = grid.astype(float)[None, :] - centres.astype(float)[:, None]
    return weights.astype(float) @ np.sinc(slopes.astype(float)[:, None] * delta / np.pi) ** 2


@device
@pytest.mark.slow  # Compiling the device reduction kernel can take >5 s.
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ragged", [False, True])
def test_device_mixture_against_closed_form(dtype, ragged, monkeypatch):
    import cupy as cp

    from pyrite.montecarlo.spectrum.cxr_jit_kernel import DEFAULT_SPECTRUM_KERNEL_CONFIG

    monkeypatch.setattr(fast, "_MIN_CELLS", 0)
    monkeypatch.setattr(fast, "_FINE_CELLS" if ragged else "_MID_CELLS", 0)
    n = 4097 if ragged else 4096
    grid = np.linspace(800.0, 1200.0, n).astype(dtype)
    if ragged:
        grid[1:-1:2] += 0.03
    lines = _mixture(grid)
    expected = _reference(grid, *lines)
    # Exercise noncontiguous inputs and accumulation into a nonempty result.
    args = [cp.repeat(cp.asarray(x), 2)[1::2] for x in (*lines, grid)]
    plan = fast._plan(grid)

    def score():
        out = cp.full(n, 0.25, dtype=cp.float64)
        assert fast.try_accumulate(plan, *args, out, config=DEFAULT_SPECTRUM_KERNEL_CONFIG)
        return cp.asnumpy(out) - 0.25

    got = score()
    np.testing.assert_array_equal(got, score())
    assert np.isfinite(got).all() and np.all(got >= 0)
    assert np.max(np.abs(got - expected)) <= 2e-6 * expected.max()
    assert np.abs(got - expected).sum() <= 2e-6 * expected.sum()
    assert np.argmax(got) == np.argmax(expected)


@device
def test_fused_fp64_direct_zeros_and_large_phases():
    import cupy as cp

    grid = np.arange(401, dtype=float) + 300.0
    centres = np.array([500.0])
    weights = np.array([1.0])
    for slope in (0.0, 1e-8, np.pi, 1.031, 1.1e5):
        args = (centres, np.array([slope]), weights)
        out = cp.zeros(grid.size)
        assert fast.try_accumulate(fast._plan(grid), *map(cp.asarray, (*args, grid)), out)
        got = cp.asnumpy(out)
        assert got[200] == 1.0
        np.testing.assert_array_equal(got[:200], got[:200:-1])
        np.testing.assert_allclose(got, _reference(grid, *args), atol=3e-7, rtol=0)


@device
def test_fast_device_refuses_invalid_rows_before_writing():
    import cupy as cp

    grid = np.arange(100.0, 4300.0)
    out = cp.full(grid.size, 0.5)
    for row in (
        (np.nan, 1, 1),
        (120, np.inf, 1),
        (120, -1, 1),
        (120, 0.1, -1),
        (1e300, 0.1, 1),
        (120, 1e300, 1),
        (120, 0.1, 1e300),
    ):
        args = tuple(cp.asarray([v], dtype=cp.float64) for v in row)
        assert not fast.try_accumulate(fast._plan(grid), *args, cp.asarray(grid), out)
    np.testing.assert_array_equal(cp.asnumpy(out), 0.5)


@device
@pytest.mark.slow  # Also exercises the JIT reducer when run independently.
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_device_rounded_knots_at_adjacent_energies(dtype, monkeypatch):
    import cupy as cp

    from pyrite.montecarlo.spectrum.cxr_jit_kernel import DEFAULT_SPECTRUM_KERNEL_CONFIG

    monkeypatch.setattr(fast, "_MIN_CELLS", 0)
    grid = dtype(1024) + np.arange(4097, dtype=dtype) * np.spacing(dtype(1024))
    plan = fast._plan(grid)
    width = 128
    slope = dict(plan.levels)[width]
    inputs = tuple(np.asarray([v], dtype=dtype) for v in (grid[64], slope, 1.0))
    out = cp.zeros(grid.size)
    args = tuple(cp.asarray(x) for x in (*inputs, grid))
    assert fast.try_accumulate(plan, *args, out, config=DEFAULT_SPECTRUM_KERNEL_CONFIG)
    np.testing.assert_allclose(cp.asnumpy(out), _reference(grid, *inputs), atol=1e-6, rtol=0)
