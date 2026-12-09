"""Build and qualify an opt-in gfx1151 BremsLib code object on ROCm 7.14.1.

On the pinned HIP environment, run the build twice into fresh directories.
Then run sample in fresh processes with separate empty CUPY_CACHE_DIR values.
Reuse the cold JIT cache for the warm sample. See the job wrapper for the matrix.
"""

import argparse
import ctypes
import gzip
import hashlib
import json
import os
import re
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
    output = output.absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        for folder, variant in aot.artifact_variants():
            flags = (*variant, *aot.MATH_FLAGS, "--std=c++17", f"--gpu-architecture={arch}")
            binary = compile_code_object(_SOURCE, flags)
            manifest = aot.artifact_identity(
                _SOURCE, arch, runtime.runtimeGetVersion(), cp.__version__, variant
            )
            manifest.update(
                compiler="HIPRTC", compiler_version=list(nvrtc.getVersion()), build_flags=flags
            )
            destination = stage / folder
            destination.mkdir(exist_ok=True)
            payload = destination / aot.BINARY_NAME
            payload.write_bytes(binary)
            manifest["binary_sha256"] = file_sha256(payload)
            (destination / aot.MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)


def build_bundle(cache, output):
    import cupy as cp

    from pyrite._gpu_kernel_bundle import bundle_identity, managed_bundle_path, read_entry

    runtime = cp.cuda.runtime
    identity = bundle_identity(cp, runtime.getDeviceProperties(0))
    if identity is None:
        raise ValueError("building the bundle requires a supported CuPy GPU stack")
    suffixes = {".hsaco"} if runtime.is_hip else {".cubin", ".ltoir"}
    if output is None:
        output = managed_bundle_path(identity)
        if output is None:
            raise ValueError("managed provisioning requires the activated pack project interpreter")
    output = output.absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        entries = {}
        for path in sorted(p for p in cache.iterdir() if p.suffix in suffixes):
            if (contents := read_entry(cache, path.name)) is None:
                raise ValueError(f"invalid CuPy cache entry: {path}")
            entries[path.name] = hashlib.sha256(contents).hexdigest()
            (stage / path.name).write_bytes(contents)
        if not entries:
            raise ValueError("the CuPy cache contains no compiled GPU entries")
        manifest = {"identity": identity, "entries": entries}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(output)


@contextmanager
def first_use_events():
    from cupy.cuda import compiler

    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
    from pyrite.montecarlo.spectrum._brem_rocm_aot import VARIANT_FLAGS

    events = []
    binary_kernels = set()
    extract_names = re.compile(r"__global__\s+[^({]*?\b([A-Za-z_]\w*)\s*\(")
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
                    "kernels": extract_names.findall(program.src),
                    "source_sha256": hashlib.sha256(program.src.encode()).hexdigest(),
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
        case = None
        if args.no_cxr:
            build = runpy.run_path(str(HERE / "no_cxr_scoring_1587.py"))["build"]
            case, _ = build("thick-w", args.primaries, args.seed, args.thickness)
        fixture = prepare(args, revision=os.environ["CODE_SHA"], case=case)
        score_start = len(events)
        values, first = score_once(fixture, fp64_fused_observe())
        case_seconds = perf_counter() - start
    warm = [score_once(fixture, fp64_fused_observe())[1]["seconds"] for _ in range(args.reps)]
    launches = first["audit"][f"{args.mode}_launches"]
    if not launches:
        raise RuntimeError(f"production FP64 fused {args.mode} did not launch: {first['audit']}")
    covered = [event["seconds"] for event in events if event["covered"]]
    if args.arm != "capture" and bool(initial_cache_files) != (args.arm == "warm"):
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
        "band_launches": first["audit"]["band_launches"],
        "scorer_launches": launches,
        "binary_kernels": sorted(binary_kernels),
        "compile_events": events,
        "new_cache_entries": sum(
            path.suffix in {".hsaco", ".cubin", ".ltoir"} for path in cache.iterdir()
        )
        if cache.is_dir()
        else 0,
        "brem_mode": os.environ.get("PYRITE_BREM_FP64_FUSED", "auto"),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    np.save(args.output.with_suffix(".npy"), values)
    if args.bundle_matrix:
        if args.arm == "bundle" and report["new_cache_entries"]:
            raise RuntimeError(f"bundle missed {report['new_cache_entries']} cacheable kernels")
        if args.arm in {"cold", "bundle-mismatch"} and not report["new_cache_entries"]:
            raise RuntimeError(f"{args.arm}: expected native compiler cache writes")
    else:
        if bool(covered) != (args.arm in {"cold", "incompatible"}):
            raise RuntimeError(f"{args.arm}: unexpected covered HIPRTC calls {covered}")
        if ("fp64_band" in binary_kernels) != (args.arm == "aot"):
            raise RuntimeError(f"{args.arm}: unexpected binary dispatch {binary_kernels}")


def compare(directory, *, bundle_mode=False):
    from pyrite.montecarlo.spectrum import _brem_rocm_aot as aot

    def files(artifact):
        return [
            (artifact / folder / name).read_bytes()
            for folder, _ in aot.artifact_variants()
            for name in (aot.BINARY_NAME, aot.MANIFEST_NAME)
        ]

    if bundle_mode:
        payloads = [path.read_bytes() for path in (directory / "bundle").iterdir()]
        arms = ("bundle", "warm", "bundle-mismatch")
    else:
        payloads = files(directory / "artifact")
        if payloads != files(directory / "rebuilt"):
            raise RuntimeError("independent code object builds differ")
        arms = ("aot", "warm", "incompatible")
    samples = sorted(directory.glob("[0-9]*-cold.npy"))
    if not samples:
        raise RuntimeError("no cold JIT comparison samples")
    differences = {}
    for baseline in samples:
        expected = np.load(baseline)
        active = expected != 0
        for arm in arms:
            path = baseline.with_name(baseline.name.replace("-cold", f"-{arm}"))
            if (
                arm in {"incompatible", "bundle-mismatch"}
                and not path.exists()
                and baseline != samples[0]
            ):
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
    package = commands.add_parser("build-bundle")
    package.add_argument("cache", type=Path)
    package.add_argument("output", nargs="?", type=Path, help="Default: the active managed pack")
    comparison = commands.add_parser("compare")
    comparison.add_argument("directory", type=Path)
    comparison.add_argument("--bundle", action="store_true")
    run = commands.add_parser("sample")
    run.add_argument(
        "arm",
        choices=("cold", "warm", "aot", "incompatible", "capture", "bundle", "bundle-mismatch"),
    )
    run.add_argument("output", type=Path)
    run.add_argument("--bundle-matrix", action="store_true")
    run.add_argument("--primaries", type=int, default=64)
    run.add_argument("--no-cxr", action="store_true", help="Use the continuum-only tungsten case")
    run.add_argument("--mode", choices=("band", "spectrum"), default="band")
    run.set_defaults(
        material="tungsten", energy=1000.0, thickness=1e7,
        tilt=10.0, azimuth=100.0, seed=11, inelastic_model="shell-soft-hard",
        band=None, reps=7,
    )  # fmt: skip
    args = parser.parse_args()
    if args.command == "build":
        build(args.output)
    elif args.command == "build-bundle":
        build_bundle(args.cache, args.output)
    elif args.command == "compare":
        compare(args.directory, bundle_mode=args.bundle)
    else:
        sample(args)


if __name__ == "__main__":
    main()
