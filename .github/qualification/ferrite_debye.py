"""Paired, single-thread CPU qualification for the private Debye binding."""

import json
import platform
import resource
from functools import partial
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from statistics import median
from timeit import Timer

import numpy as np
import scipy

from pyrite.materials.channeling import thermal

RULE = (thermal._GL_NODES, thermal._GL_WEIGHTS)
WEIGHT = 28.0855
THETA = 561.0
PREFACTOR = thermal._DEBYE_PREFACTOR_ANG2_K
REPEATS = 7
RTOL = 16 * np.finfo(np.float64).eps


def contiguous(values):
    return np.asarray(values, dtype=np.float64, order="C")


def call_native(kernel, values, params, *, copy_rule=False):
    nodes, weights = RULE
    if copy_rule:
        nodes, weights = nodes.copy(), weights.copy()
    output = kernel(contiguous(values), *params, nodes, weights)
    return output if np.ndim(values) else float(output)


def compare(expected, actual):
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=0)
    baseline = np.asarray(expected)
    candidate = np.asarray(actual)
    nonzero = baseline != 0
    absolute = np.abs(baseline - candidate)
    return {
        "max_abs": float(absolute.max(initial=0)),
        "max_rel": float((absolute[nonzero] / np.abs(baseline[nonzero])).max(initial=0)),
        "equal_bits": int(np.count_nonzero(baseline.view(np.uint64) == candidate.view(np.uint64))),
    }


def measure(arms, calls):
    timers = {name: Timer(call) for name, call in arms.items()}
    samples = {name: [] for name in arms}
    for call in arms.values():
        for _ in range(3):
            call()
    # Alternate order to reduce systematic warm-cache and frequency bias.
    for repeat in range(REPEATS):
        order = list(timers) if repeat % 2 == 0 else reversed(timers)
        for name in order:
            samples[name].append(1e6 * timers[name].timeit(number=calls) / calls)
    return {
        name: {"median_us": median(arm), "min_us": min(arm), "max_us": max(arm)}
        for name, arm in samples.items()
    }


def benchmark_case(operation, workload, values, calls, baseline, kernel, params):
    arms = {
        "numpy": partial(baseline, values),
        "rust_prepared": partial(kernel, contiguous(values), *params, *RULE),
        "rust_end_to_end": partial(call_native, kernel, values, params),
        "rust_copy_rule": partial(call_native, kernel, values, params, copy_rule=True),
    }
    error = compare(arms["numpy"](), arms["rust_end_to_end"]())
    record = {
        "operation": operation,
        "workload": workload,
        "shape": np.shape(values),
        "count": np.size(values),
        "calls_per_repeat": calls,
        **error,
        "timing": measure(arms, calls),
    }
    print(json.dumps(record), flush=True)


def main():
    native = import_module("_pyrite_ferrite")
    compiled = import_module(native.materials_debye_integral.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "extension": compiled.__file__,
                "abi": native.abi_version(),
                "repeats": REPEATS,
            }
        ),
        flush=True,
    )
    operations = (
        ("phi", thermal.debye_integral, native.materials_debye_integral, ()),
        (
            "B",
            partial(thermal.debye_b_factor, atomic_weight=WEIGHT, debye_temperature_K=THETA),
            native.materials_debye_b_factor,
            (WEIGHT, THETA, PREFACTOR),
        ),
    )
    workloads = (
        ("scalar", 300.0, 2000),
        ("small", np.geomspace(10.0, 1500.0, 8).reshape(2, 4), 1000),
        ("large", np.geomspace(10.0, 1500.0, 32768).reshape(128, 256), 3),
        ("strided_float32", np.geomspace(10.0, 1500.0, 8192, dtype=np.float32), 12),
    )
    for operation, baseline, kernel, params in operations:
        for workload, temperature, calls in workloads:
            values = THETA / temperature if operation == "phi" else temperature
            if workload == "strided_float32":
                values = values[::2]
            benchmark_case(operation, workload, values, calls, baseline, kernel, params)
    # ru_maxrss is KiB on Linux and bytes on macOS.
    rss_divisor = 1024**2 if platform.system() == "Darwin" else 1024
    print(
        json.dumps(
            {
                "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / rss_divisor
            }
        )
    )


if __name__ == "__main__":
    main()
