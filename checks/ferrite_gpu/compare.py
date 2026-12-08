"""Compare the FP64 CubeCL formation profile with the current CuPy profile."""

import argparse
import json
import platform
import resource
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from pyrite.montecarlo.spectrum.cxr._formation import (
    formation_coefficients,
    formation_profile,
)

SEED = 1750
WARMUPS = 5
REPEATS = 25
TOL = 1.8e-15
WORKGROUP = 128


def fixture(rows, bins):
    rng = np.random.default_rng(SEED)
    energies = np.linspace(1550.0, 1800.0, bins)
    grid = np.stack((energies, 1e-6 * energies / energies[0]))
    tau = rng.uniform(0.0, 5.0, (2, rows))
    tau[:, ::4] = 0.0
    tau[1, 1::4] = tau[0, 1::4]
    pieces = np.stack(
        (
            rng.uniform(energies[0], energies[-1], rows),
            rng.uniform(0.02, 0.4, rows),
            rng.uniform(-2e3, 2e3, rows),
            *formation_coefficients(*tau),
        )
    )
    return grid, pieces


def edges():
    # Transparent row with v equal to energy. Also cover an asymmetric piece
    # and an effectively opaque one. Fifteen cells exercise the padded launch.
    values = np.array([0.0, 0.999e-3, 1.001e-3, 8.0, np.nextafter(8.0, np.inf)])
    grid = np.stack((values, np.zeros_like(values)))
    tau = np.array([[0.0, 0.0, 1500.0], [0.0, 2.0, 1600.0]])
    pieces = np.stack((np.zeros(3), np.ones(3), np.zeros(3), *formation_coefficients(*tau)))
    return grid, pieces


def samples(call):
    elapsed = []
    for i in range(WARMUPS + REPEATS):
        start = perf_counter()
        result = call()
        end = perf_counter()
        if i >= WARMUPS:
            elapsed.append((end - start) * 1000.0)
        if i + 1 < WARMUPS + REPEATS:
            del result
    return elapsed, result


@cache
def control_kernel(windowed):
    source = Path(__file__).with_name("formation_control.cu").read_text()
    return cp.RawKernel(source, "formation_control", options=(f"-DWINDOWED={int(windowed)}",))


def cupy_run(grid, pieces, cutoff, *, raw=False):
    def expression(device_grid, device_pieces, _output):
        return formation_profile(*device_grid, *device_pieces, sinc_cutoff=cutoff, xp=cp)

    def fused(device_grid, device_pieces, output):
        kernel(blocks, (WORKGROUP,), (device_grid, device_pieces, output, *kernel_scalars))
        return output

    def output_buffer():
        return cp.empty(shape, dtype=cp.complex128) if raw else None

    def resident_sync():
        output = launch(device_grid, device_pieces, resident_output)
        cp.cuda.get_current_stream().synchronize()
        return output

    def host():
        return launch(cp.asarray(grid), cp.asarray(pieces), output_buffer()).get()

    shape = (pieces.shape[1], grid.shape[1])
    launch = fused if raw else expression
    if raw:
        kernel = control_kernel(cutoff is not None)
        blocks = ((shape[0] * shape[1] + WORKGROUP - 1) // WORKGROUP,)
        kernel_scalars = (np.uint32(shape[1]), np.uint32(shape[0]), np.float64(cutoff or 0))
    device_grid, device_pieces = cp.asarray(grid), cp.asarray(pieces)
    resident_output = output_buffer()
    cp.cuda.get_current_stream().synchronize()
    resident_ms, output = samples(resident_sync)
    host_ms, host_output = samples(host)
    np.testing.assert_array_equal(output.get(), host_output)
    return {"resident": resident_ms, "host": host_ms}, host_output


def cubecl_run(binary, grid, pieces, cutoff, folder):
    input_path, output_path = folder / "input.fp64", folder / "output.fp64"
    with input_path.open("wb") as stream:
        grid.astype("<f8", copy=False).tofile(stream)
        pieces.astype("<f8", copy=False).tofile(stream)
    run = subprocess.run(
        [
            str(binary),
            str(input_path),
            str(output_path),
            str(grid.shape[1]),
            "none" if cutoff is None else str(cutoff),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if run.returncode:
        raise RuntimeError(f"CubeCL exited with {run.returncode}\n{run.stderr}\n{run.stdout}")
    timings = {}
    for line in run.stdout.splitlines():
        name, values = line.split(" ", 1)
        timings[name] = json.loads(values)
    output = np.fromfile(output_path, dtype="<c16").reshape(pieces.shape[1], grid.shape[1])
    return timings, output


def compare(binary, args, cutoff, folder, cubecl_first):
    grid, pieces = args
    expected = formation_profile(*grid, *pieces, sinc_cutoff=cutoff, xp=np)
    arms = {
        "cupy": lambda: cupy_run(grid, pieces, cutoff),
        "cuda_control": lambda: cupy_run(grid, pieces, cutoff, raw=True),
        "cubecl": lambda: cubecl_run(binary, grid, pieces, cutoff, folder),
    }
    order = reversed(arms) if cubecl_first else arms
    results = {name: arms[name]() for name in order}

    errors = {}
    for name, (_, output) in results.items():
        for component in ("real", "imag"):
            got, want = getattr(output, component), getattr(expected, component)
            np.testing.assert_allclose(got, want, rtol=TOL, atol=TOL, err_msg=f"{name} {component}")
            errors[f"{name}_{component}"] = float(np.max(np.abs(got - want)))
    _, cube_output = results["cubecl"]
    for name in ("cupy", "cuda_control"):
        _, baseline = results[name]
        np.testing.assert_allclose(cube_output.real, baseline.real, rtol=TOL, atol=TOL)
        np.testing.assert_allclose(cube_output.imag, baseline.imag, rtol=TOL, atol=TOL)
    if grid.shape[1] == 5:
        assert cube_output[0, 0] == 1
        if cutoff is not None:
            assert cube_output[0, -2] != 0 and cube_output[0, -1] == 0

    return {
        "shape": list(expected.shape),
        "cutoff": cutoff,
        **{f"{name}_ms": timings for name, (timings, _) in results.items()},
        "max_error": errors,
        "input_bytes": grid.nbytes + pieces.nbytes,
        "output_bytes": expected.nbytes,
        "peak_python_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_child_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--cubecl-first", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "cupy": cp.__version__,
                "numpy": np.__version__,
                "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
                "seed": SEED,
                "warmups": WARMUPS,
                "repeats": REPEATS,
                "cubecl_first": args.cubecl_first,
            }
        ),
        flush=True,
    )
    with tempfile.TemporaryDirectory() as temp:
        for rows, bins in ((3, 5), (8, 1024), (32, 2048), (128, 5000)):
            inputs = edges() if bins == 5 else fixture(rows, bins)
            for cutoff in (None, 8.0):
                output = compare(
                    args.binary.resolve(), inputs, cutoff, Path(temp), args.cubecl_first
                )
                print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
