"""Shared FP32 BremsLib brackets preserve the two-row interpolation (#1888 B10)."""

import ast
from importlib import resources

import numpy as np
import pytest

from pyrite._bremslib_reduced_energy import SMALL_REDUCED_ENERGY_NODES
from pyrite._bremslib_table import STAGED_RATIO_COUNT


def _scalar_helpers_on_host():
    """Execute the actual scalar bodies, without requiring CuPy on CPU workers.

    These helpers use only scalar arithmetic. Strip their JIT decorators and
    select their constants; no module imports or GPU launch code are executed.
    Device compilation and FMA behavior are covered separately below.
    """
    source = resources.files("pyrite.montecarlo.spectrum").joinpath("brem_jit_kernel.py")
    tree = ast.parse(source.read_text())
    names = {"_bremslib_scaled_scalar", "_bremslib_scaled_pair"}
    nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id.startswith(("F32_", "U32_"))
            for target in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            nodes.append(node)
    namespace = {"np": np, "STAGED_RATIO_COUNT": STAGED_RATIO_COUNT}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_bremslib_scaled_scalar"], namespace["_bremslib_scaled_pair"]


def _cells(grid):
    rng = np.random.default_rng(188810)
    if grid == "library":
        nominal = np.r_[0.0, SMALL_REDUCED_ENERGY_NODES, np.arange(1, 10) / 10, 0.95, 0.975, 1]
    else:
        nominal = np.linspace(0.0, 1.0, STAGED_RATIO_COUNT)
        if grid == "duplicate":
            nominal[9] = nominal[8]
    nominal = nominal.astype(np.float32)
    tops = np.asarray([0.99, 0.9999], dtype=np.float32)
    knots = np.r_[nominal, tops]
    reduced = np.r_[
        knots,
        np.nextafter(knots, np.float32(-np.inf)),
        np.nextafter(knots, np.float32(np.inf)),
        rng.uniform(0, 1, 127),
    ].astype(np.float32)
    mix = np.asarray([0.0, 0.125, 0.5, 1.0], dtype=np.float32)
    shape = (mix.size, nominal.size)
    lower = (10.0 ** rng.uniform(-10, 10, shape)).astype(np.float32)
    upper = (10.0 ** rng.uniform(-10, 10, shape)).astype(np.float32)
    lower[:, 4:6] = upper[:, 4:6] = 0.0
    lower[1, -1] = upper[2, -1] = 0.0
    return nominal, reduced, tops, mix, lower.reshape(-1), upper.reshape(-1)


@pytest.mark.parametrize("grid", ["library", "linear", "duplicate"])
def test_shared_bracket_preserves_scalar_bits_on_host(grid):
    scalar, pair = _scalar_helpers_on_host()
    nominal, reduced, tops, mix, lower, upper = _cells(grid)
    expected, actual = [], []
    for row, fraction in enumerate(mix):
        for x in reduced:
            a = scalar(x, tops[0], np.uint32(row), lower, nominal)
            b = scalar(x, tops[1], np.uint32(row), upper, nominal)
            expected.append(a + fraction * (b - a))
            actual.append(pair(x, *tops, np.uint32(row), lower, upper, nominal, fraction))
    np.testing.assert_array_equal(
        np.asarray(actual, dtype=np.float32).view(np.uint32),
        np.asarray(expected, dtype=np.float32).view(np.uint32),
    )


@pytest.mark.parametrize("grid", ["library", "linear", "duplicate"])
def test_shared_bracket_preserves_scalar_bits_on_gpu(grid, cupy_dispatch):
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.spectrum.brem_jit_kernel import (
        _bremslib_scaled_pair,
        _bremslib_scaled_scalar,
    )

    @jit.rawkernel()
    def evaluate(nominal, reduced, tops, mix, lower, upper, expected, actual):
        index = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x
        if index < actual.size:
            row = index // reduced.size
            x = reduced[index % reduced.size]
            a = _bremslib_scaled_scalar(x, tops[0], row, lower, nominal)
            b = _bremslib_scaled_scalar(x, tops[1], row, upper, nominal)
            expected[index] = a + mix[row] * (b - a)
            actual[index] = _bremslib_scaled_pair(
                x, tops[0], tops[1], row, lower, upper, nominal, mix[row]
            )

    cp = cupy_dispatch
    data = tuple(cp.asarray(x) for x in _cells(grid))
    count = data[1].size * data[3].size
    expected, actual = cp.empty(count, dtype=cp.float32), cp.empty(count, dtype=cp.float32)
    evaluate(((count + 127) // 128,), (128,), (*data, expected, actual))
    np.testing.assert_array_equal(
        cp.asnumpy(actual).view(np.uint32), cp.asnumpy(expected).view(np.uint32)
    )


@pytest.mark.parametrize("estimator", ["spectrum-1", "spectrum-16", "band"])
@pytest.mark.parametrize("plasma", [0.0, 2000.0])
def test_fp32_production_callers_preserve_support_and_moments(
    estimator, plasma, cupy_dispatch, monkeypatch
):
    """Constant reduced-energy DDCS gives an independent 1/k cell oracle.

    Exercise both vendor spectrum layouts, the band reducer, dielectric
    suppression, exact cutoffs, and primary IDs with unscored histories.
    """
    from pyrite.montecarlo.spectrum import _brem_spectrum_nodes, brem_band_jit
    from pyrite.montecarlo.spectrum.brem_jit_kernel import run_bremslib_brem_reduction_kernel

    cp = cupy_dispatch
    t = np.asarray([10, 20, 50, 100], dtype=np.float32)
    cut = t * np.float32(1000)
    grid = np.unique(np.r_[100, 500, cut, np.nextafter(cut, 0), np.nextafter(cut, np.inf)])
    grid = grid.astype(np.float32)
    mix = np.asarray([0, 0.125, 0.5, 1], dtype=np.float32)
    amplitude = np.asarray([1, 2, 4, 8], dtype=np.float32)
    lower = np.repeat(amplitude[:, None], STAGED_RATIO_COUNT, axis=1)
    nominal = _cells("library")[0]
    zeros, ones = np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32)
    arrays = (
        t, ones, zeros, zeros, np.zeros(4, dtype=np.uint32), zeros, zeros,
        np.zeros(8, dtype=np.float32), np.zeros(grid.size, dtype=np.float32), grid,
        np.zeros(2 * grid.size, dtype=np.float32), ones,
        np.full(4, 0.99, dtype=np.float32), np.full(4, 0.9999, dtype=np.float32), mix, ones,
        lower.reshape(-1), (3 * lower).reshape(-1), nominal,
    )  # fmt: skip
    scaled = amplitude + mix * (2 * amplitude)
    cells = scaled[:, None] / grid[None, :]
    if plasma:
        scale = (1 + t * np.float32(1000) / np.float32(510998.95)) * np.float32(plasma)
        k2 = grid * grid
        # Production multiplies the DDCS before dividing by k.
        cells = (scaled[:, None] * (k2 / (k2 + (scale * scale)[:, None]))) / grid
    cells = np.where(grid[None, :] > cut[:, None], np.float32(0), cells)
    kwargs = dict(Z=6, n_layers=1, plasma_eV=plasma)
    if estimator == "band":
        monkeypatch.setattr(brem_band_jit, "GROUPING", "ordered")
        weights = np.where(np.arange(grid.size) % 3, 1, 0).astype(np.float32)
        ids = np.asarray([5, 0, 5, 2], dtype=np.uint32)
        expected = np.zeros(7, dtype=np.float64)
        np.add.at(expected, ids, (cells * weights).sum(axis=1, dtype=np.float64))
        kwargs.update(band_weights=cp.asarray(weights), row_electron=cp.asarray(ids))
    else:
        monkeypatch.setattr(_brem_spectrum_nodes, "SPECTRUM_ENERGIES_PER_BLOCK", int(estimator[9:]))
        expected = cells.sum(axis=0, dtype=np.float64)
    args = tuple(cp.asarray(x) for x in arrays)

    def run():
        out = cp.zeros(expected.size, dtype=cp.float64)
        return cp.asnumpy(run_bremslib_brem_reduction_kernel(*args, out=out, **kwargs))

    actual = run()
    np.testing.assert_array_equal(actual, run())
    np.testing.assert_array_equal(actual == 0, expected == 0)
    # At most 14 nonnegative nodes per row; cells and band sums are FP32.
    rtol = 32 * np.finfo(np.float32).eps
    np.testing.assert_allclose(actual, expected, rtol=rtol)
    np.testing.assert_allclose(actual @ actual, expected @ expected, rtol=2 * rtol)
