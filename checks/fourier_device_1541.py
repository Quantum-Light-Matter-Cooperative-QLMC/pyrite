"""Replay device ES NUFFT candidates in fresh, single-stream processes (#1541–#1543)."""

import argparse
import json
import os
from collections import Counter, OrderedDict
from contextlib import ExitStack
from functools import cache, wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from fourier_host_1540 import (
    digest,
    exact_sample_error,
    frozen_inputs,
    metadata,
    peak_error,
    shared_axes,
)

from pyrite.montecarlo.spectrum.cxr import _fourier_cuda as cuda
from pyrite.montecarlo.spectrum.cxr import _fourier_runs as runs
from pyrite.montecarlo.spectrum.cxr import _fourier_spread as es

ARMS = ("base", "no-retry", "mesh1", "mesh2", "mesh12", "cache1", "cache12", "fused")


@cache
def smooth_length(minimum):
    """Smallest 2/3/5/7-smooth length at least as large as the baseline."""
    best = 1 << (minimum - 1).bit_length()
    power2 = 1
    while power2 < best:
        power3 = power2
        while power3 < best:
            power5 = power3
            while power5 < best:
                candidate = power5
                while candidate < minimum:
                    candidate *= 7
                best = min(candidate, best)
                power5 *= 5
            power3 *= 3
        power2 *= 2
    return best


class Probe:
    """Single-context, single-stream experiment. Patches are scoped to one process."""

    def __init__(self, cp, arm, budget):
        self.cp = cp
        self.arm = arm
        self.stream = cp.cuda.get_current_stream()
        # Leave the operating point conservative on both dedicated and shared memory.
        self.budget = min(budget, int(cp.cuda.runtime.memGetInfo()[0]) // 32)
        self.factors = OrderedDict()
        self.retained = 0
        self.kind = "type1"
        self.phase_enabled = False
        self.reset()

    def reset(self):
        self.seconds = Counter()
        self.calls = Counter()
        self.meshes = Counter()
        self.stats = Counter()
        self.memory_peaks = Counter()

    def sample_memory(self):
        pool = self.cp.get_default_memory_pool()
        free, total = self.cp.cuda.runtime.memGetInfo()
        samples = {
            "pool_live": pool.used_bytes(),
            "pool_reserved": pool.total_bytes(),
            "driver_used": total - free,
            "fft_plan_bytes": self.cp.fft.config.get_plan_cache().get_curr_memsize(),
        }
        for key, value in samples.items():
            self.memory_peaks[key] = max(self.memory_peaks[key], int(value))

    def timed(self, label, call, *args, **kwargs):
        if not self.phase_enabled:
            return call(*args, **kwargs)
        label = f"{self.kind}_{label}"
        self.stream.synchronize()
        start = perf_counter()
        result = call(*args, **kwargs)
        self.stream.synchronize()
        self.seconds[label] += perf_counter() - start
        self.calls[label] += 1
        self.sample_memory()
        return result

    def wrap(self, label, call):
        @wraps(call)
        def invoke(*args, **kwargs):
            return self.timed(label, call, *args, **kwargs)

        return invoke

    def sized(self, original, modes, width):
        length = original(modes, width)
        if self.arm == "mesh12" or (self.arm, self.kind) in (
            ("mesh1", "type1"),
            ("mesh2", "type2"),
        ):
            length = smooth_length(length)
        if self.phase_enabled:
            self.meshes[self.kind, modes, length, width] += 1
        return length

    def deconvolution(self, original, cp, modes, length, width):
        kind = self.kind
        key = (cp.cuda.Device().id, self.stream.ptr, modes, length, width)
        persistent = self.arm == "cache12" or (self.arm == "cache1" and kind == "type1")
        if persistent and key in self.factors:
            self.stats[kind, "persistent_hit"] += 1
            self.factors.move_to_end(key)
            return self.factors[key]
        self.stats[kind, "build"] += 1
        build = self.fused if self.arm == "fused" else original
        value = self.timed("factor_build", build, cp, modes, length, width)
        if persistent and value.nbytes <= self.budget:
            while self.retained + value.nbytes > self.budget:
                _, removed = self.factors.popitem(last=False)
                self.retained -= removed.nbytes
                self.stats[kind, "eviction"] += 1
            self.factors[key] = value
            self.retained += value.nbytes
        elif persistent:
            self.stats[kind, "oversize"] += 1
        return value

    @staticmethod
    @cache
    def fused_kernel(cp):
        return cp.ElementwiseKernel(
            "raw float64 z, raw float64 phi, float64 scale, int64 half, int32 width",
            "float64 factor",
            """
            const double m = fabs(double(i) - double(half));
            double sum = 0;
            for (int j = 0; j < 64; ++j) sum += cos((m * scale) * z[j]) * phi[j];
            factor = 2.0 / (width * sum);
            """,
            "pyrite_probe_es_factor",
        )

    def fused(self, cp, modes, length, width):
        z, phi = es._rule_arrays(cp, width)
        return self.fused_kernel(cp)(
            z, phi, np.pi * width / length, modes // 2, np.int32(width), size=modes
        )

    def install(self, stack):
        def replace(owner, name, replacement):
            return stack.enter_context(patch.object(owner, name, replacement))

        size, factor, evaluate = es._fine_size, es._deconvolution, cuda.es_mode_evaluate

        def evaluate_type2(*args, **kwargs):
            self.kind = "type2"
            try:
                return self.timed("total", evaluate, *args, **kwargs)
            finally:
                self.kind = "type1"

        original_runs = runs.fourier_runs_reduce

        def shared(*args, **kwargs):
            if self.arm == "no-retry":
                kwargs["_retry_over_cap"] = False
            return original_runs(*args, **kwargs)

        replace(es, "_fine_size", lambda modes, width: self.sized(size, modes, width))
        replace(es, "_deconvolution", lambda *args: self.deconvolution(factor, *args))
        replace(cuda, "es_mode_evaluate", evaluate_type2)
        replace(runs, "fourier_runs_reduce", shared)
        replace(cuda, "cuda_positive_modes", self.wrap("positive_modes", cuda.cuda_positive_modes))
        replace(cuda, "_near_far_lines", self.wrap("near_far", cuda._near_far_lines))
        for name in ("fft", "ifft"):
            replace(self.cp.fft, name, self.wrap(name, getattr(self.cp.fft, name)))
        interp, gather = es._interp_kernel, es._gather_kernel
        replace(es, "_interp_kernel", lambda: self.wrap("interpolate", interp()))
        replace(es, "_gather_kernel", lambda name: self.wrap(name, gather(name)))

    def record(self):
        return {
            "synchronized_phase_s": dict(self.seconds),
            "synchronized_phase_calls": dict(self.calls),
            "geometry_type_modes_length_width_calls": [[*key, n] for key, n in self.meshes.items()],
            "factor_activity": [[*key, n] for key, n in self.stats.items()],
            "retained_factor_bytes": self.retained,
            "sampled_peak_bytes": dict(self.memory_peaks),
        }


def microbench(cp, probe, repeats):
    rng = np.random.default_rng(1541)
    phases = rng.uniform(-np.pi, np.pi, 512)
    strengths = rng.normal(size=(2, phases.size))
    x = rng.uniform(-np.pi, np.pi, 16)
    rows = []
    width = es.es_width(1e-12)
    z, q = np.polynomial.legendre.leggauss(es._QUADRATURE_NODES)
    weighted_phi = q * np.exp(es._BETA_PER_WIDTH * width * (np.sqrt(1.0 - z * z) - 1))
    for modes in (32, 4096, 4099, 131071):
        coeffs = rng.normal(size=modes) + 1j * rng.normal(size=modes)
        sample = np.unique(np.linspace(0, modes - 1, 24, dtype=int))
        ref1 = strengths @ np.exp(-1j * np.outer(phases, sample + 13))
        ref2 = np.exp(1j * np.outer(x, 13 + np.arange(modes))) @ coeffs
        for rep in range(repeats):
            probe.reset()
            probe.phase_enabled = True
            plans = {}
            got1 = es.es_mode_transform(
                cp.asarray(phases),
                cp.asarray(strengths),
                13,
                13 + modes,
                spread="gather",
                plans=plans,
            )
            ((_, _, length, _),) = probe.meshes
            centred = sample - modes // 2
            denominator = np.cos(np.outer(centred * (np.pi * width / length), z)) @ weighted_phi
            exact_factors = 2.0 / (width * denominator)
            factor_rel = peak_error(cp.asnumpy(plans[modes][sample]), exact_factors)
            got2 = cuda.es_mode_evaluate(cp.asarray(coeffs), 13, cp.asarray(x))
            rows.append(
                {
                    "modes": modes,
                    "rep": rep,
                    "factor_full_rule_peak_rel": factor_rel,
                    "type1_peak_rel": peak_error(cp.asnumpy(got1[:, sample]), ref1),
                    "type2_l1_rel": float(
                        np.max(np.abs(cp.asnumpy(got2) - ref2)) / np.abs(coeffs).sum()
                    ),
                    **probe.record(),
                }
            )
    return rows


def workloads(paths):
    rng = np.random.default_rng(1500)
    E = np.r_[rng.uniform(475.0, 1575.0, 16384), 975.0, 1000.0]
    widths = np.r_[rng.uniform(1.0, 8.0, E.size - 2), 4000.0, 0.001]
    w = rng.normal(size=E.size)
    yield (
        "retry",
        E,
        np.pi / widths,
        w,
        (500.0, 0.5, 2048),
        {"max_line_modes": 1 << 16, "broad_width_eV": None},
    )
    yield from frozen_inputs(paths)


def replay(cp, probe, paths, repeats):
    rows, spectra = [], {}
    for rep in range(repeats + 1):
        for case, E, a, w, axis, kwargs in workloads(paths):
            device_inputs = tuple(cp.asarray(v) for v in (E, a, w))
            for route in ("uniform", "shared"):
                probe.reset()
                probe.phase_enabled = rep == repeats
                probe.stream.synchronize()
                probe.sample_memory()
                start = perf_counter()
                if route == "uniform":
                    values = cuda.cuda_fourier_bin_mean_reduce(
                        *device_inputs, axis, _retry_over_cap=probe.arm != "no-retry", **kwargs
                    )
                else:
                    values = cp.concatenate(
                        cuda.cuda_fourier_runs_reduce(*device_inputs, shared_axes(axis), **kwargs)
                    )
                probe.stream.synchronize()
                wall = perf_counter() - start
                probe.sample_memory()
                row = {
                    "case": case,
                    "route": route,
                    "rep": rep,
                    "lines": E.size,
                    "axis": axis,
                    "kwargs": kwargs,
                    "wall_s": wall,
                    **probe.record(),
                }
                if rep in (0, repeats - 1):
                    result = cp.asnumpy(values)
                    spectra[f"{case}_{route}_{rep}"] = result
                    if rep == 0:
                        row["sampled_exact_peak_rel"] = exact_sample_error(
                            route, E, a, w, axis, result
                        )
                rows.append(row)
                del values
    return rows, spectra


def compare(output):
    rows = []
    with np.load(output / "base.npz", allow_pickle=False) as reference:
        for arm in ARMS[1:]:
            with np.load(output / f"{arm}.npz", allow_pickle=False) as candidate:
                if set(candidate.files) != set(reference.files):
                    raise ValueError(f"different workloads in {arm}")
                for name in reference.files:
                    want = reference[name]
                    got = candidate[name]
                    rows.append(
                        {
                            "arm": arm,
                            "input": name,
                            "peak_rel": peak_error(got, want),
                            "bitwise": bool(
                                np.array_equal(got.view(np.uint64), want.view(np.uint64))
                            ),
                        }
                    )
    (output / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    return int(any(not r["peak_rel"] <= 1e-9 for r in rows if r["arm"] != "no-retry"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "compare"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path, action="append", default=[])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache-mib", type=int, default=32)
    parser.add_argument("--micro-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 2 or args.cache_mib < 0:
        parser.error("at least two repetitions and a nonnegative cache budget required")
    if args.arm == "compare":
        return compare(args.output)
    import cupy as cp

    probe = Probe(cp, args.arm, args.cache_mib << 20)
    args.output.mkdir(parents=True, exist_ok=True)
    record = {
        **metadata(),
        "arm": args.arm,
        "budget_bytes": probe.budget,
        "backend": "rocm" if cp.cuda.runtime.is_hip else "cuda",
        "cupy": cp.__version__,
        "driver": cp.cuda.runtime.driverGetVersion(),
        "runtime": cp.cuda.runtime.runtimeGetVersion(),
        "device": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        "captures": [{"path": str(p), "sha256": digest(p)} for p in args.capture],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "memory_note": "Sampled at phase boundaries. Driver values include all users of the device.",
    }
    try:
        with ExitStack() as stack:
            probe.install(stack)
            if not args.micro_only:
                record["replay"], spectra = replay(cp, probe, args.capture, args.repeats)
                np.savez(args.output / f"{args.arm}.npz", **spectra)
            record["micro"] = microbench(cp, probe, args.repeats)
    except Exception as exc:
        record["error"] = repr(exc)
        raise
    finally:
        (args.output / f"{args.arm}.json").write_text(json.dumps(record, indent=2) + "\n")
    return int(
        any(
            not (
                r["factor_full_rule_peak_rel"] <= 1e-13
                and r["type1_peak_rel"] <= 1e-9
                and r["type2_l1_rel"] <= 1e-11
            )
            for r in record["micro"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
