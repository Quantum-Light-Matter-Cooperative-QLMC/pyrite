"""Child-side launcher of a profiled Python workload.

``python -m pyrite.perf.gpu_capture.launch [--line-info] -- WORKLOAD...`` runs
``WORKLOAD`` (``-m module args`` or ``script.py args``) as ``__main__``, the
way ``python`` itself would. The profiler wraps this process, so the workload
needs no knowledge of the driver.

``--line-info`` is the profiling-only build: every NVRTC compile that goes
through CuPy's compile cache in this process gets ``--generate-line-info``
appended. The option is part of CuPy's cache key, and the driver also points
``CUPY_CACHE_DIR`` at a profiling-only directory, so no production cache
entry is written or read with it. Line info adds source correlation only;
math modes and other options are unchanged. Production processes never
import this module.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import runpy
import sys
from pathlib import Path

LINE_INFO_OPTION = "--generate-line-info"
WORKLOAD_DIR_ENV = "PYRITE_GPU_CAPTURE_OUTDIR"
BUILD_LOG_ENV = "PYRITE_GPU_CAPTURE_BUILD_LOG"


def with_line_info(options: tuple) -> tuple:
    """``options`` plus ``--generate-line-info`` (once)."""
    options = tuple(options)
    return options if LINE_INFO_OPTION in options else (*options, LINE_INFO_OPTION)


def install_line_info_hook(record: list) -> bool:
    """Wrap CuPy's CUDA compile-with-cache entry; False if CuPy is unavailable."""
    try:
        from cupy.cuda import compiler
    except ImportError:
        return False
    original = compiler._compile_with_cache_cuda

    def compile_with_line_info(source, options, *args, **kwargs):
        options = with_line_info(options)
        record.append(" ".join(options))
        return original(source, options, *args, **kwargs)

    compiler._compile_with_cache_cuda = compile_with_line_info
    return True


def _nvrtc_version() -> str | None:
    try:
        from cupy.cuda import nvrtc

        major, minor = nvrtc.getVersion()
    except Exception:  # noqa: BLE001 - CuPy/NVRTC absent: version unknown
        return None
    return f"{major}.{minor}"


def _write_build_log(path: str, record: list, hooked: bool) -> None:
    payload = {
        "line_info": True,
        "hook_installed": hooked,
        "nvrtc_version": _nvrtc_version(),
        "compiles": len(record),
        "option_sets": sorted(set(record)),
        "cupy_cache_dir": os.environ.get("CUPY_CACHE_DIR"),
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_workload(workload: list[str], directory: str | None = None) -> None:
    """Run ``workload`` as ``__main__`` with its own ``sys.argv``."""
    if not workload:
        raise SystemExit("launch: no workload given")
    if workload[0] == "-m":
        if len(workload) < 2:
            raise SystemExit("launch: -m needs a module name")
        if directory:
            os.chdir(directory)
        sys.argv = [workload[1], *workload[2:]]
        runpy.run_module(workload[1], run_name="__main__", alter_sys=True)
        return
    script = Path(workload[0])
    if directory:
        script = script.absolute()
        os.chdir(directory)
    sys.argv = [str(script), *workload[1:]]
    sys.path.insert(0, str(script.resolve().parent))
    runpy.run_path(str(script), run_name="__main__")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pyrite.perf.gpu_capture.launch")
    parser.add_argument("--line-info", action="store_true")
    parser.add_argument("workload", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    workload = args.workload[1:] if args.workload[:1] == ["--"] else args.workload
    if args.line_info:
        record: list = []
        hooked = install_line_info_hook(record)
        log = os.environ.get(BUILD_LOG_ENV)
        if log:
            atexit.register(_write_build_log, log, record, hooked)
    run_workload(workload, os.environ.get(WORKLOAD_DIR_ENV))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
