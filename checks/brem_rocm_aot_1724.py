"""Build and qualify an opt-in gfx1151 BremsLib code object on ROCm 7.14.1.

On the pinned HIP environment, run the build twice into fresh directories.
Then run sample in fresh processes with separate empty CUPY_CACHE_DIR values.
Reuse the cold JIT cache for the warm sample. See the job wrapper for the matrix.
"""

import argparse
import ctypes
import gzip
import json
import os
import resource
import runpy
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent


def compile_code_object(source, flags):
    from cupy_backends.cuda.libs import nvrtc

    # CuPy 14.2 wraps HIPRTC's binary result as PTX and strips its final
    # byte. Read the native bytes for a complete on-disk ELF code object.
    hiprtc = ctypes.CDLL(str(Path(os.environ["ROCM_HOME"]) / "lib/libhiprtc.so"))
    get_size = hiprtc.hiprtcGetCodeSize
    get_size.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t))
    get_code = hiprtc.hiprtcGetCode
    get_code.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_char))
    program = nvrtc.createProgram(source, "bremslib-fp64.hip", (), ())
    try:
        try:
            nvrtc.compileProgram(program, flags)
        except nvrtc.NVRTCError as error:
            raise RuntimeError(nvrtc.getProgramLog(program)) from error
        size = ctypes.c_size_t()
        if status := get_size(program, ctypes.byref(size)):
            raise RuntimeError(f"hiprtcGetCodeSize failed with status {status}")
        output = ctypes.create_string_buffer(size.value)
        if status := get_code(program, output):
            raise RuntimeError(f"hiprtcGetCode failed with status {status}")
        return output.raw
    finally:
        nvrtc.destroyProgram(program)


def build(output):
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc

    from pyrite._util.hashing import file_sha256
    from pyrite.montecarlo.spectrum import _brem_rocm_aot as aot
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _SOURCE

    runtime = cp.cuda.runtime
    if not runtime.is_hip or version("rocm-sdk-core") != aot.ROCM_VERSION:
        raise ValueError(f"build requires the pinned ROCm {aot.ROCM_VERSION} SDK")
    arch = aot.TARGET

    # CuPy 14.2's HIP RawKernel uses C++17 and FTZ. The source has no
    # includes; HIPRTC provides its built-in headers. Pin the target and
    # program name explicitly for an independent, reproducible build.
    flags = (*aot.VARIANT_FLAGS, *aot.MATH_FLAGS, "--std=c++17", f"--gpu-architecture={arch}")
    binary = compile_code_object(_SOURCE, flags)
    manifest = aot.artifact_identity(_SOURCE, arch, runtime.runtimeGetVersion(), cp.__version__)
    manifest.update(compiler="HIPRTC", compiler_version=list(nvrtc.getVersion()), build_flags=flags)
    output = output.absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        payload = stage / aot.BINARY_NAME
        payload.write_bytes(binary)
        manifest["binary_sha256"] = file_sha256(payload)
        (stage / aot.MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)


@contextmanager
def first_use_events():
    from cupy.cuda import compiler

    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
    from pyrite.montecarlo.spectrum._brem_rocm_aot import VARIANT_FLAGS

    events = []
    binary_kernels = set()
    lookup = fused.precompiled_kernel
    original = compiler._NVRTCProgram.compile

    def timed(program, options=(), log_stream=None):
        start = perf_counter()
        try:
            return original(program, options, log_stream)
        finally:
            events.append(
                {
                    "covered": program.src == fused._SOURCE
                    and all(f in options for f in VARIANT_FLAGS),
                    "seconds": perf_counter() - start,
                }
            )

    def tracked(xp, directory, source, name, flags):
        kernel = lookup(xp, directory, source, name, flags)
        if kernel is not None:
            binary_kernels.add(name)
        return kernel

    compiler._NVRTCProgram.compile = timed
    fused.precompiled_kernel = tracked
    try:
        yield events, binary_kernels
    finally:
        compiler._NVRTCProgram.compile = original
        fused.precompiled_kernel = lookup


def sample(args):
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe

    prepare = runpy.run_path(str(HERE / "fp64_launch_geometry_1575.py"))["prepare"]
    score_once = runpy.run_path(str(HERE / "score_qualification_1567_1568.py"))["score_once"]
    cache = Path(os.environ["CUPY_CACHE_DIR"])
    initial_cache_files = sum(path.is_file() for path in cache.rglob("*"))
    start = perf_counter()
    with first_use_events() as (events, binary_kernels):
        fixture = prepare(args, revision=os.environ["CODE_SHA"])
        score_start = len(events)
        values, first = score_once(fixture, fp64_fused_observe())
        case_seconds = perf_counter() - start
    warm = [score_once(fixture, fp64_fused_observe())[1]["seconds"] for _ in range(args.reps)]
    launches = first["audit"]["band_launches"]
    if not launches:
        raise RuntimeError(f"production FP64 fused band did not launch: {first['audit']}")
    covered = [event["seconds"] for event in events[score_start:] if event["covered"]]
    if bool(covered) != (args.arm in {"cold", "incompatible"}):
        raise RuntimeError(f"{args.arm}: unexpected covered HIPRTC calls {covered}")
    if ("fp64_band" in binary_kernels) != (args.arm == "aot"):
        raise RuntimeError(f"{args.arm}: unexpected binary dispatch {binary_kernels}")
    if bool(initial_cache_files) != (args.arm == "warm"):
        raise RuntimeError(f"{args.arm}: unexpected initial CuPy cache size")
    if not np.isfinite(values).all() or not np.any(values > 0):
        raise RuntimeError("representative case returned invalid or empty fluence")

    report = {
        "arm": args.arm,
        "metadata": fixture["metadata"],
        "initial_cache_files": initial_cache_files,
        "case_seconds": case_seconds,
        "first_scoring_seconds": first["seconds"],
        "covered_hiprtc_seconds": covered,
        "first_scoring_hiprtc_seconds": [e["seconds"] for e in events[score_start:]],
        "whole_case_hiprtc_seconds": sum(e["seconds"] for e in events),
        "warm_scoring_seconds": warm,
        "warm_primaries_per_second": fixture["metadata"]["primaries"] / float(np.median(warm)),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "band_launches": launches,
        "binary_kernels": sorted(binary_kernels),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(args.output.with_suffix(".npy"), values)


def compare(directory):
    from pyrite.montecarlo.spectrum import _brem_rocm_aot as aot

    def files(artifact):
        return [(artifact / name).read_bytes() for name in (aot.BINARY_NAME, aot.MANIFEST_NAME)]

    payloads = files(directory / "artifact")
    if payloads != files(directory / "rebuilt"):
        raise RuntimeError("independent code object builds differ")
    samples = sorted(directory.glob("[0-9]*-cold.npy"))
    if not samples:
        raise RuntimeError("no cold JIT comparison samples")
    differences = {}
    for baseline in samples:
        expected = np.load(baseline)
        active = expected != 0
        for arm in ("aot", "warm", "incompatible"):
            path = baseline.with_name(baseline.name.replace("-cold", f"-{arm}"))
            if arm == "incompatible" and not path.exists() and baseline != samples[0]:
                continue
            actual = np.load(path)
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=0)
            differences[path.stem] = dict(
                bitwise=bool(np.array_equal(actual, expected)),
                max_abs=float(np.max(np.abs(actual - expected))),
                max_rel=float(np.max(np.abs(actual[active] / expected[active] - 1))),
            )
    print(json.dumps({
        "installed_bytes": sum(map(len, payloads)),
        "gzip_bytes": sum(len(gzip.compress(payload, mtime=0)) for payload in payloads),
        "differences": differences,
    }, indent=2))  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("output", type=Path)
    commands.add_parser("compare").add_argument("directory", type=Path)
    run = commands.add_parser("sample")
    run.add_argument("arm", choices=("cold", "warm", "aot", "incompatible"))
    run.add_argument("output", type=Path)
    run.set_defaults(
        mode="band", material="tungsten", energy=1000.0, thickness=1e7,
        tilt=10.0, azimuth=100.0, primaries=64, seed=11, inelastic_model="shell-soft-hard",
        band=None, reps=7,
    )  # fmt: skip
    args = parser.parse_args()
    if args.command == "build":
        build(args.output)
    elif args.command == "compare":
        compare(args.directory)
    else:
        sample(args)


if __name__ == "__main__":
    main()
