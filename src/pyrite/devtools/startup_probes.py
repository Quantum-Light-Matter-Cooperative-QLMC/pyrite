"""Fresh-interpreter CLI and worker-entry probes (no scientific simulation)."""

import hashlib
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

_CLI_COMMANDS = (
    ("--help",),
    ("--version",),
    ("run", "--help"),
    ("profile", "--help"),
    ("profile", "list"),
    ("beam", "list"),
    ("detector", "list"),
    ("material", "list"),
    ("remote", "--help"),
    ("remote", "job", "--help"),
    ("cache", "--help"),
)
_WORKER_COMMANDS = {
    "runner-import": ("-c", "import pyrite.montecarlo.runner"),
    "runner-init": (
        "-c",
        "from pyrite.montecarlo._worker_bootstrap import _worker_init; _worker_init(force_cpu=True)",
    ),
    "slurm-worker-import": ("-c", "import pyrite.execution.slurm_worker"),
    "kernel-worker-import": ("-c", "import pyrite.optimization._kernel_worker"),
}


def _commands(workload: str) -> dict[str, tuple[str, ...]]:
    if workload == "cli":
        return {" ".join(args): ("-m", "pyrite.cli", *args) for args in _CLI_COMMANDS}
    if workload == "worker-startup":
        return dict(_WORKER_COMMANDS)
    raise ValueError(f"unknown startup probe workload: {workload}")


def _measure(command, env):
    start = perf_counter()
    result = subprocess.run(
        [sys.executable, *command], env=env, capture_output=True, check=True, timeout=120
    )
    return perf_counter() - start, (result.stdout, result.stderr)


def _probe(command, env, repeats):
    # One unmeasured process establishes the reference streams and warms OS caches.
    _, reference = _measure(command, env)
    samples = []
    for _ in range(repeats):
        seconds, streams = _measure(command, env)
        if streams != reference:
            raise RuntimeError(f"startup probe output changed: {command!r}")
        samples.append(seconds)
    return {
        "samples_s": samples,
        "median_s": statistics.median(samples),
        "mean_s": statistics.mean(samples),
        "stdev_s": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "min_s": min(samples),
        "max_s": max(samples),
        "stdout_sha256": hashlib.sha256(reference[0]).hexdigest(),
        "stderr_sha256": hashlib.sha256(reference[1]).hexdigest(),
    }, reference


def _trace(command, env, path, reference):
    _, (stdout, stderr) = _measure(("-X", "importtime", *command), env)
    if stdout != reference[0]:
        raise RuntimeError(f"importtime probe stdout changed: {command!r}")
    path.write_bytes(stderr)
    path.with_suffix(".stdout").write_bytes(stdout)
    path.with_suffix(".stderr").write_bytes(reference[1])


def benchmark_probes(workload: str, *, repeats: int = 3, trace_dir: Path | None = None) -> dict:
    """Measure fresh subprocesses, requiring successful and stable output.

    Worker probes measure import and initializer latency, not pool creation,
    case serialization, IPC, or the first transported history. No user cache
    is cleared and no simulation is started.
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    commands = _commands(workload)
    env = dict(os.environ)
    env.pop("PYTHON_LAZY_IMPORTS", None)
    if workload == "worker-startup":
        env["PYRITE_MC_BACKEND"] = "cpu"
        # Match the production pool's single-thread BLAS admission policy.
        for key in (
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[key] = "1"
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=False)
    probes = {}
    for name, command in commands.items():
        probes[name], reference = _probe(command, env, repeats)
        if trace_dir is not None:
            _trace(command, env, trace_dir / f"{name.replace(' ', '_')}.importtime", reference)
    return {
        "schema": "pyrite.startup-probes.v1",
        "workload": workload,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "backend": env.get("PYRITE_MC_BACKEND"),
        "threads": {
            key: env.get(key)
            for key in (
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "probes": probes,
    }
