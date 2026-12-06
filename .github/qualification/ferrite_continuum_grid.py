"""Time installed Ferrite versus Python on identical geometric-grid workloads."""

from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pyrite import _continuum_grid as grid
from pyrite._native_cpu import load_native_cpu
from pyrite._photon_continuum_floor import photon_continuum_floor_eV
from pyrite.campaign._continuum_case_grid import _automatic_case_brem_grid, _automatic_grid_nodes

REPEATS = 12
PYTHON_NODES = grid._deterministic_geometric_nodes


def _paired_sample(workload, native_nodes, calls):
    durations = {"Python": [], "Ferrite": []}
    arms = [("Python", PYTHON_NODES), ("Ferrite", native_nodes)]
    for repeat in range(REPEATS):
        for name, kernel in arms if repeat % 2 == 0 else reversed(arms):
            _automatic_grid_nodes.cache_clear()
            with patch.object(grid, "_deterministic_geometric_nodes", kernel):
                start = perf_counter()
                workload(kernel)
                elapsed = perf_counter() - start
            durations[name].append(1e6 * elapsed / calls)
    for name, samples in durations.items():
        print(f"{name:7s} {median(samples):8.2f} [{min(samples):.2f}, {max(samples):.2f}] us/call")
    delta = 100.0 * (median(durations["Ferrite"]) / median(durations["Python"]) - 1.0)
    print(f"Median change {delta:+.2f}%")


def _measure_nodes(native_nodes, args):
    def workload(kernel):
        for _ in range(1000):
            kernel(*args)

    expected = PYTHON_NODES(*args)
    assert native_nodes(*args).tobytes() == expected.tobytes()
    print(f"Baseline {expected.size} nodes, 1,000 calls per sample")
    _paired_sample(workload, native_nodes, 1000)


def _measure_cases(native_nodes):
    cases = [
        (medium, energy_keV, stack)
        for medium, stack in (("hopg", ()), ("mos2", ("silicon",)))
        for energy_keV in range(15, 51, 5)
    ]

    def workload(_kernel):
        for case in cases:
            _automatic_case_brem_grid(*case)

    # Warm the material lookup and refinement code in both arms, then discard
    # the case cache so every timed grid is built and encoded once per sample.
    _automatic_grid_nodes.cache_clear()
    expected = [_automatic_case_brem_grid(*case) for case in cases]
    _automatic_grid_nodes.cache_clear()
    with patch.object(grid, "_deterministic_geometric_nodes", native_nodes):
        actual = [_automatic_case_brem_grid(*case) for case in cases]
    for left, right in zip(actual, expected, strict=True):
        assert isinstance(left, np.ndarray)
        assert left.shape == right.shape
        assert left.tobytes() == right.tobytes()

    sizes = [encoding.size for encoding in expected]
    print(f"Case resolver and encoder, {len(cases)} misses, {min(sizes)}–{max(sizes)} nodes")
    _paired_sample(workload, native_nodes, len(cases))


def main():
    native = load_native_cpu(force=True)
    assert native is not None
    native_nodes = native.continuum_geometric_nodes
    compiled = import_module(native_nodes.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    print(f"{compiled.__file__}\n{REPEATS} paired warm samples, alternating order")
    floor = photon_continuum_floor_eV("hopg")
    ratio = grid.CONTINUUM_RATIO
    for stop in (floor * ratio**16, 30_000.0 * ratio):
        _measure_nodes(native_nodes, (floor, stop, ratio))
    _measure_cases(native_nodes)


if __name__ == "__main__":
    main()
