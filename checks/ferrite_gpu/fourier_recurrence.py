"""Compare direct CUDA Fourier phase factors with a four-mode recurrence."""

import argparse
import json
from functools import cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np
from gpu_fast_math_1463 import _device

from pyrite._util.hashing import file_sha256
from pyrite.montecarlo.spectrum.cxr import _fourier_cuda as fourier

SEED = 1870
SOURCE_COUNT = 10_000_000
WARMUPS = 4
REPEATS = 12
PRECISIONS = ("fp64", "fp32")
DIRECT = fourier._direct_kernel


@cache
def recurrence(precision):
    source = Path(__file__).with_suffix(".cu").read_text()
    return cp.RawKernel(
        source, "rectangles_recurrence", options=(f"-DDIRECT_FP32={int(precision == 'fp32')}",)
    )


def arms():
    return {
        f"{name}_{precision}": factory(precision)
        for factory, name in ((DIRECT, "direct"), (recurrence, "recurrence"))
        for precision in PRECISIONS
    }


def arm_order(kernels, index):
    names = tuple(kernels)
    offset = index % len(names)
    return names[offset:] + names[:offset]


def launch_kernel(kernel, grid, args):
    # The production tile has at most 128 modes. Four modes per lane
    # cover that tile in one warp, with no change to the line partition.
    threads = 32 if kernel in (recurrence("fp64"), recurrence("fp32")) else 128
    kernel(grid, (threads,), args)


def launch_direct(kernel, launch, out):
    launch_kernel(
        kernel,
        launch["grid"],
        (launch["phase"], launch["constant"], launch["linear"], launch["tiles"], launch["dt"], out),
    )


def direct_launch(phase, constant, linear, dt, start, stop):
    rects = fourier._direct_tiles([(start, stop, 0, phase.size)])
    return dict(
        grid=(len(rects),),
        phase=phase,
        constant=constant,
        linear=linear,
        tiles=cp.asarray(rects),
        dt=np.float64(dt),
    )


def direct_benchmark(rng, kernels, count):
    phase = cp.asarray(rng.uniform(-np.pi, np.pi, count))
    constant = cp.asarray(rng.uniform(0.5, 1.5, count))
    linear = constant / 128.0
    for modes in (13, 125):
        launch = direct_launch(phase, constant, linear, 0.01, 1, modes + 1)
        out = cp.zeros(modes + 1, dtype=cp.complex128)
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        times = {name: [] for name in kernels}
        values = {}
        for index in range(WARMUPS + REPEATS):
            for name in arm_order(kernels, index):
                out.fill(0)
                start.record()
                launch_direct(kernels[name], launch, out)
                stop.record()
                stop.synchronize()
                if index >= WARMUPS:
                    times[name].append(cp.cuda.get_elapsed_time(start, stop))
        for name, kernel in kernels.items():
            out.fill(0)
            launch_direct(kernel, launch, out)
            values[name] = cp.asnumpy(out)
        scale = float(constant.sum()) * (1.0 - 0.01 * np.arange(modes + 1) / 128.0)
        report = {
            "sources": count,
            "modes": modes,
            "pairs": count * modes,
            "tiles": launch["grid"][0],
            "kernel_ms": times,
            "registers": {name: k.num_regs for name, k in kernels.items()},
            "coefficient_error_over_sum_abs": {
                name: float(np.max(np.abs(value - values["direct_fp64"]) / scale))
                for name, value in values.items()
            },
        }
        print(json.dumps(report), flush=True)


def cancellation(kernels):
    # Large mode offset, one ragged group, and an almost cancelling pair.
    phase = np.array([1.234, 1.234 + 2.0**-39])
    weights = np.array([1.0, -1.0])
    j0, j1 = 70_000, 70_007
    launch = direct_launch(cp.asarray(phase), cp.asarray(weights), cp.zeros(2), 1.0, j0, j1)
    angles = np.arange(j0, j1, dtype=np.longdouble)[:, None] * phase.astype(np.longdouble)
    ref = (np.exp(-1j * angles) @ weights).astype(np.complex128)
    out = cp.zeros(j1, dtype=cp.complex128)
    errors = {}
    for name, kernel in kernels.items():
        out.fill(0)
        launch_direct(kernel, launch, out)
        errors[name] = float(np.max(np.abs(cp.asnumpy(out[j0:]) - ref)))
    assert errors["recurrence_fp64"] <= 2e-11, errors
    print(json.dumps({"cancellation_max_abs": errors, "reference_peak": float(np.max(abs(ref)))}))


def spectrum(inputs, axis, kernel, **kwargs):
    launches = []

    def launch(grid, _block, args):
        launches.append(grid[0])
        launch_kernel(kernel, grid, args)

    with patch.object(fourier, "_direct_kernel", lambda _precision: launch):
        result = fourier.cuda_fourier_bin_mean_reduce(
            *inputs, axis, direct_precision="fp32", **kwargs
        )
        return cp.asnumpy(result), sum(launches)


def spectrum_arms(inputs, axis, **kwargs):
    # Fix the planner to the production FP32 partition for all arms.
    kernels = arms()
    for kernel in kernels.values():
        spectrum(inputs, axis, kernel, **kwargs)
    samples = {name: [] for name in kernels}
    values, tiles = {}, {}
    for index in range(REPEATS):
        for name in arm_order(kernels, index):
            start = perf_counter()
            values[name], tiles[name] = spectrum(inputs, axis, kernels[name], **kwargs)
            samples[name].append((perf_counter() - start) * 1000)
    if len(set(tiles.values())) != 1 or not tiles["direct_fp32"]:
        raise RuntimeError(f"expected identical, nonempty direct tiles, got {tiles}")
    return values, {"wall_ms": samples, "direct_tiles": tiles["direct_fp32"]}


def spectrum_errors(values):
    ref = values["direct_fp64"]
    peak, total = np.max(np.abs(ref)), np.sum(ref)
    if not np.all(np.isfinite(list(values.values()))) or peak <= 0.0 or total <= 0.0:
        raise AssertionError("expected finite spectra with positive peaks and yields")
    weak = (ref >= peak * 1e-5) & (ref <= peak * 1e-2)
    return {
        name: {
            "max_abs_over_peak": float(np.max(np.abs(value - ref)) / peak),
            "relative_yield_error": float(abs(value.sum() - total) / total),
            "weak_bin_relative_l1": (
                float(np.sum(abs(value[weak] - ref[weak])) / np.sum(ref[weak]))
                if weak.any()
                else None
            ),
        }
        for name, value in values.items()
    }


def weak_line(rng):
    # A weak, resolved peak on the far wing of a stronger line. Subtract
    # each arm's own strong-only result before comparing weak line shape.
    axis = (0.0, 0.25, 512)
    centers = np.r_[rng.normal(22.0, 0.2, 64), rng.normal(96.0, 0.2, 64)]
    widths = rng.uniform(0.6, 1.0, centers.size)
    weights = np.repeat((1.0, 1e-4), 64)
    inputs = tuple(map(cp.asarray, (centers, widths, weights)))
    full, timing = spectrum_arms(inputs, axis, broad_width_eV=None)
    strong = {
        name: spectrum(tuple(col[:64] for col in inputs), axis, kernel, broad_width_eV=None)[0]
        for name, kernel in arms().items()
    }
    nodes = axis[0] + axis[1] * np.arange(axis[2])
    region = np.abs(nodes - 96.0) <= 6.0
    residual = {name: (value - strong[name])[region] for name, value in full.items()}
    ref = residual["direct_fp64"]
    errors = {
        name: {
            "local_max_abs_over_weak_peak": float(np.max(np.abs(value - ref)) / np.max(ref)),
            "local_relative_l1": float(np.sum(np.abs(value - ref)) / np.sum(ref)),
            "local_relative_yield_error": float(abs(value.sum() - ref.sum()) / ref.sum()),
        }
        for name, value in residual.items()
    }
    print(
        json.dumps(
            {
                "fixture": "synthetic weak line",
                **timing,
                "weak_to_strong_weight": 1e-4,
                "weak_peak": float(np.max(ref)),
                "spectrum_errors": spectrum_errors(full),
                "weak_line_errors": errors,
            }
        ),
        flush=True,
    )


def captured_spectrum(path):
    with np.load(path) as data:
        inputs = tuple(cp.asarray(data[name]) for name in ("E_res", "a_width", "weight"))
        edges = data["edges"]
        axis = json.loads(str(data["axis"]))
        if str(data["method"]) == "segmented":
            bands = [band for _, _, band in axis if band is not None]
            axis = max(bands, key=lambda band: band[2])
        if axis is None:
            axis = [edges[0] + 0.125, 0.25, int((edges[-1] - edges[0]) / 0.25)]
    axis = (axis[0], axis[1], int(axis[2]))
    values, timing = spectrum_arms(inputs, axis)
    print(
        json.dumps(
            {
                "capture": str(path),
                "sha256": file_sha256(path),
                "lines": int(inputs[0].size),
                "axis": axis,
                **timing,
                "spectrum_errors": spectrum_errors(values),
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=int, default=SOURCE_COUNT)
    parser.add_argument("captures", nargs="*", type=Path)
    args = parser.parse_args()
    print(json.dumps({"seed": SEED, "repeats": REPEATS, "device": _device(cp)}), flush=True)
    rng = np.random.default_rng(SEED)
    kernels = arms()
    cancellation(kernels)
    direct_benchmark(rng, kernels, args.sources)
    weak_line(rng)
    for path in args.captures:
        captured_spectrum(path)


if __name__ == "__main__":
    main()
