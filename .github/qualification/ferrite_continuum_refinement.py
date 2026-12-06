"""Time installed Ferrite mark merging with the current resolved Python inputs."""

import platform
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from statistics import median
from time import perf_counter_ns

import numpy as np

from pyrite import _continuum_grid as grid
from pyrite._energy_grid_encoding import encode_energy_grid
from pyrite._native_cpu import load_native_cpu

REPEATS = 12
CALLS = 50
ENDPOINT_EV = 30_000.0
CASES = (("hopg", ()), ("ptte2", ("gold", "tungsten", "wse2")))


def _workload(medium, stack_media):
    floor = grid._stack_floor_eV(medium, stack_media)
    ratio = grid.CONTINUUM_RATIO
    baseline = grid._deterministic_geometric_nodes(floor, ENDPOINT_EV * ratio, ratio)
    marks, _ = grid.continuum_refinement_marks(
        medium,
        float(baseline[0]),
        float(baseline[-1]),
        endpoint_eV=ENDPOINT_EV,
        local_spacing_eV=ENDPOINT_EV * grid.CONTINUUM_LOG_STEP,
        stack_media=stack_media,
    )
    return baseline, marks


def _time_pair(baseline, marks, native_refine):
    samples = {"Python": [], "Ferrite": []}
    arms = [("Python", grid.refine_continuum_nodes), ("Ferrite", native_refine)]
    for repeat in range(REPEATS):
        for name, merge in arms if repeat % 2 == 0 else reversed(arms):
            started = perf_counter_ns()
            for _ in range(CALLS):
                merge(baseline, marks)
            samples[name].append((perf_counter_ns() - started) / (1000 * CALLS))

    for name, times in samples.items():
        print(f"{name:7s} {median(times):8.2f} [{min(times):.2f}, {max(times):.2f}] us/call")
    paired_speedup = [
        python / ferrite
        for python, ferrite in zip(samples["Python"], samples["Ferrite"], strict=True)
    ]
    print(
        f"Paired speedup {median(paired_speedup):.2f}x "
        f"[{min(paired_speedup):.2f}, {max(paired_speedup):.2f}]"
    )


def main():
    native = load_native_cpu(force=True)
    assert native is not None
    native_refine = native.continuum_refine_nodes
    compiled = import_module(native_refine.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    print(f"{platform.platform()}, Python {platform.python_version()}, NumPy {np.__version__}")
    print(f"{compiled.__file__}\n{REPEATS} alternating warm pairs, {CALLS} calls per arm per pair")
    for medium, stack_media in CASES:
        baseline, marks = _workload(medium, stack_media)
        expected, reference_summary = grid.refine_continuum_nodes(baseline, marks)
        actual, summary = native_refine(baseline, marks)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
        assert list(summary) == list(reference_summary) and summary == reference_summary
        encoded = encode_energy_grid(actual)
        reference = encode_energy_grid(expected)
        assert type(encoded) is type(reference)
        assert np.asarray(encoded).tobytes() == np.asarray(reference).tobytes()
        print(
            f"\n{medium} with stack {stack_media}, {ENDPOINT_EV:g} eV endpoint, "
            f"{baseline.size} baseline nodes, {len(marks)} marks, {actual.size} output nodes"
        )
        print("Exact node bytes, encoding bytes and summary")
        _time_pair(baseline, marks, native_refine)


if __name__ == "__main__":
    main()
