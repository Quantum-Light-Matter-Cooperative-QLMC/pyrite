"""Paired one-thread qualification of the Ferrite CXR node-window reducer (#1787)."""

import os
import platform
import resource
from importlib import import_module
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np

from pyrite._math_mode import math_mode_scope
from pyrite.montecarlo.spectrum.cxr import _node_window as window

_SEED = 1787
_WARMUPS = 3
_REPEATS = 15
_OPT_IN = "PYRITE_FERRITE_NODE_WINDOW"


def _workloads():
    rng = np.random.default_rng(_SEED)
    # Dense shape adapted from the archive's synthetic MoS2 5 MeV fixture.
    grid = np.linspace(1000.0, 20000.0, 400)
    center = rng.uniform(grid[0], grid[-1], 8192)
    widths = np.concatenate((10.0 ** rng.uniform(-6.0, -4.0, center.size - 100), np.full(100, 2.0)))
    yield "dense", grid, center, widths, rng.uniform(-1, 1, (1, center.size))

    grid = 1000.0 + 0.125 * np.arange(4096)
    center = rng.uniform(grid[0] - 2.0, grid[-1] + 2.0, 8192)
    center[-80:] = grid[0] - 3.0 * (grid[-1] - grid[0])
    widths = rng.uniform(90.0, 240.0, center.size)
    yield "sparse", grid, center, widths, rng.uniform(-1, 1, (2, center.size))


def _paired(run):
    times = [[], []]
    for i in range(-_WARMUPS, _REPEATS):
        for arm in (i % 2, 1 - i % 2):
            elapsed = run(arm)
            if i >= 0:
                times[arm].append(elapsed / 1e6)
    paired = [a / b for a, b in zip(*times, strict=True)]
    for name, samples in zip(("Numba", "Ferrite"), times, strict=True):
        print(f"  {name} median {median(samples):.3f} ms [{min(samples):.3f}, {max(samples):.3f}]")
    print(f"  paired speedup {median(paired):.3f}x [{min(paired):.3f}, {max(paired):.3f}]")
    return [median(samples) for samples in times]


def _parity(outputs):
    ref, got = outputs
    error = np.max(np.abs(ref - got))
    peak = np.max(np.abs(ref))
    print(
        f"  max abs {error:.3g}, peak-normalized {error / peak:.3g}, bytes {ref.tobytes() == got.tobytes()}"
    )
    np.testing.assert_allclose(got, ref, rtol=0, atol=64 * np.finfo(float).eps * peak)


def _benchmark(name, grid, center, widths, weights, native):
    n_targets = len(weights)
    tail = window.NodeTail(grid, n_targets, 100.0)
    node, lo, hi, mode, *moments = window.row_window_plan(tail, center, widths)
    sizes = np.maximum(hi - lo + 1, 0)
    bounds = window._chunk_bounds((sizes + np.where(mode == 1, tail.n, 0)).astype(float))
    args = center, widths, weights, grid, node, lo, hi, mode, np.stack(moments), tail.step, bounds
    partials = [np.zeros((bounds.size - 1, n_targets, tail.n)) for _ in range(2)]
    reducers = window._sincsq_window_reduce, native
    print(
        f"{name}: {center.size} rows × {grid.size} nodes × {n_targets} targets, "
        f"{bounds.size - 1} chunks, window points {sizes.sum()}, "
        f"conv/direct/far {np.bincount(mode, minlength=3).tolist()}"
    )

    def reduce(arm):
        out = partials[arm]
        out.fill(0)
        start = perf_counter_ns()
        reducers[arm](*args, out)
        return perf_counter_ns() - start

    print("Reducer including binding, with preallocated and reset output")
    kernel_medians = _paired(reduce)
    _parity(partials)

    def accumulate(arm):
        os.environ[_OPT_IN] = str(arm)
        tail = window.NodeTail(grid, n_targets, 100.0)
        targets = np.zeros((n_targets, tail.n))
        start = perf_counter_ns()
        window.accumulate_sincsq_windowed(
            center, widths, weights, grid, targets, tail, range(n_targets)
        )
        elapsed = perf_counter_ns() - start
        tail.apply(targets)
        final[arm] = targets
        return elapsed

    final = [None, None]
    print("CPU accumulator including planning, allocations, ordered sum and tail deposits")
    boundary_medians = _paired(accumulate)
    _parity(final)
    print(
        "  approximate reducer share of accumulator median "
        + ", ".join(
            f"{name} {kernel / boundary:.0%}"
            for name, kernel, boundary in zip(
                ("Numba", "Ferrite"), kernel_medians, boundary_medians, strict=True
            )
        )
    )


def main():
    if numba.config.DISABLE_JIT or numba.get_num_threads() != 1:
        raise SystemExit("Use NUMBA_NUM_THREADS=1 with JIT enabled.")
    print(
        f"{platform.platform()}, Python {platform.python_version()}, "
        f"NumPy {np.__version__}, Numba {numba.__version__}"
    )
    print(f"Seed {_SEED}, {_WARMUPS} warmups, {_REPEATS} alternating pairs, one CPU thread")
    with math_mode_scope("reproducible"):
        os.environ[_OPT_IN] = "1"
        native = window._window_reducer()
        print(f"Extension {import_module(native.__module__).__file__}")
        for workload in _workloads():
            _benchmark(*workload, native)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = "B" if platform.system() == "Darwin" else "KiB"
    print(f"Process peak RSS across both arms, including JIT and FFT: {rss} {unit}")


if __name__ == "__main__":
    main()
