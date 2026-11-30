"""Measurement-only host ES mesh/factor A/B for #1540 and #1543.

Run each arm in a fresh process. No production route or default is changed.
Frozen inputs use the flush-*.npz contract of fourier_driver_1481.py.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

import numba
import numpy as np
import scipy
import scipy.fft as sf

from pyrite.montecarlo.spectrum.cxr import _fourier_host as host
from pyrite.montecarlo.spectrum.cxr import _fourier_spread as spread

ARMS = ("base", "mesh", "factor", "both")
FACTOR_RTOL = 1e-13
MODE_RTOL = 1e-10
SPECTRUM_RTOL = 1e-9


def inplace_deconvolution(xp, modes, n_fine, width):
    """Same folded 128-node quadrature, with one in-place cosine workspace.

    This is a host-only candidate: no approximate cosines or smaller rule.
    The scale, mode ordering, contraction and reciprocal match production.
    """
    if xp is not np:
        raise ValueError("host-only diagnostic")
    z, phi = spread._rule_arrays(np, width)
    scale = np.pi * width / n_fine
    n_pos = modes // 2 + 1
    kernel_ft = np.empty(n_pos, dtype=np.float64)
    for lo in range(0, n_pos, spread._DECONV_BLOCK):
        m = np.arange(lo, min(lo + spread._DECONV_BLOCK, n_pos), dtype=np.float64)
        work = np.outer(m * scale, z)
        np.cos(work, out=work)
        kernel_ft[lo : lo + m.size] = work @ phi
    centred = np.abs(np.arange(-(modes // 2), modes - modes // 2))
    return 2.0 / (width * kernel_ft[centred])


class Probe:
    """Record inclusive phase times and geometry, including concurrent rectangles."""

    def __init__(self):
        self.lock = Lock()
        self.reset()

    def reset(self):
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.rectangles = []
        self.misses = []
        self.direct = []

    def timed(self, label, fn):
        def call(*args, **kwargs):
            start = perf_counter()
            result = fn(*args, **kwargs)
            elapsed = perf_counter() - start
            with self.lock:
                self.seconds[label] += elapsed
                self.calls[label] += 1
            return result

        return call

    def install(self, arm):
        original_size = host._fine_size
        original_factor = host._deconvolution
        if arm in ("mesh", "both"):
            host._fine_size = lambda modes, width: sf.next_fast_len(original_size(modes, width))
        factor = inplace_deconvolution if arm in ("factor", "both") else original_factor
        timed_factor = self.timed("factor_build", factor)

        def build(xp, modes, n_fine, width):
            result = timed_factor(xp, modes, n_fine, width)
            with self.lock:
                self.misses.append([int(modes), int(n_fine), int(width)])
            return result

        host._deconvolution = build
        host._cached_deconvolution = self.timed(
            "factor_lookup_inclusive", host._cached_deconvolution
        )
        host._es_spread = self.timed("spread", host._es_spread)
        host._es_interp = self.timed("interpolate", host._es_interp)
        # Replace only the host module's alias, not scipy.fft globally.
        host.sf = SimpleNamespace(
            fft=self.timed("fft_forward", sf.fft),
            ifft=self.timed("fft_inverse", sf.ifft),
            next_fast_len=sf.next_fast_len,
        )
        direct = self.timed("direct_rectangles", host._direct_rectangles)
        transform = self.timed("type1_inclusive", host.host_es_mode_transform)
        evaluate = self.timed("type2_inclusive", host.host_es_mode_evaluate)

        def record_direct(phase, constant, linear, rectangles, dt, out):
            with self.lock:
                self.direct.extend(rectangles.tolist())
            return direct(phase, constant, linear, rectangles, dt, out)

        def record_transform(phase, strengths, j0, j1, *, eps=1e-12):
            modes = int(j1 - j0)
            width = spread.es_width(eps)
            n_fine = int(host._fine_size(modes, width))
            with self.lock:
                self.rectangles.append(
                    {
                        "type": 1,
                        "modes": modes,
                        "mesh": n_fine,
                        "width": width,
                        "sources": int(phase.size),
                        "grid_bytes": 32 * n_fine,
                    }
                )
            return transform(phase, strengths, j0, j1, eps=eps)

        def record_evaluate(coeffs, j0, x, *, eps=1e-12, factors=None):
            width = spread.es_width(eps)
            modes = int(coeffs.size)
            n_fine = int(host._type2_fine_size(modes, width))
            with self.lock:
                self.rectangles.append(
                    {
                        "type": 2,
                        "modes": modes,
                        "mesh": n_fine,
                        "width": width,
                        "points": int(x.size),
                        "grid_bytes": 16 * n_fine,
                    }
                )
            return evaluate(coeffs, j0, x, eps=eps, factors=factors)

        host._direct_rectangles = record_direct
        host.host_es_mode_transform = record_transform
        host.host_es_mode_evaluate = record_evaluate
        host._positive_modes = self.timed("positive_modes_inclusive", host._positive_modes)

    def record(self):
        return {
            "phase_s": dict(self.seconds),
            "phase_calls": dict(self.calls),
            "rectangles": sorted(
                self.rectangles, key=lambda row: (row["type"], row["modes"], row["mesh"])
            ),
            "factor_build_keys": sorted(self.misses),
            "direct_rectangles": len(self.direct),
            "direct_pairs": sum((j1 - j0) * (hi - lo) for j0, j1, lo, hi in self.direct),
            "retained_factor_bytes": int(host._HOST_FACTOR_CACHE._bytes),
        }


def peak_error(got, reference):
    return float(np.max(np.abs(got - reference)) / max(float(np.max(np.abs(reference))), 1e-300))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def metadata():
    revision = os.environ.get("CODE_SHA")
    if not revision:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return {
        "revision": revision,
        "python": platform.python_version(),
        "host": platform.node(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "numba_threads": numba.get_num_threads(),
        "fft_workers": sf.get_workers(),
        "thread_env": {
            k: os.environ.get(k)
            for k in (
                "NUMBA_NUM_THREADS",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }


def microbench(probe, modes_list, repeats, arrays):
    rows = []
    rng = np.random.default_rng(1540)
    phase = rng.uniform(-30.0, 30.0, 512)
    strengths = rng.normal(size=(2, phase.size)) + 1j * rng.normal(size=(2, phase.size))
    j0 = 17
    for modes in modes_list:
        width = spread.es_width(1e-12)
        nf = host._fine_size(modes, width)
        # Hold geometry fixed for the factor comparison, even in the mesh arm.
        reference = spread._deconvolution(np, modes, nf, width)
        coeffs = rng.normal(size=modes) + 1j * rng.normal(size=modes)
        js = np.unique(np.linspace(0, modes - 1, min(32, modes), dtype=int))
        direct = strengths @ np.exp(-1j * np.outer(phase, j0 + js))
        x = rng.uniform(-30.0, 30.0, 16)
        direct2 = np.exp(1j * np.outer(x, j0 + np.arange(modes))) @ coeffs
        for rep in range(repeats):
            if rep == 0:
                host._HOST_FACTOR_CACHE = host._HostFactorCache(128 << 20)
            probe.reset()
            t0 = perf_counter()
            factors = host._deconvolution(np, modes, nf, width)
            factor_s = perf_counter() - t0
            err_factor = float(np.max(np.abs(factors / reference - 1.0)))
            probe.reset()
            t0 = perf_counter()
            got = host.host_es_mode_transform(phase, strengths, j0, j0 + modes)
            type1_s = perf_counter() - t0
            got2 = host.host_es_mode_evaluate(coeffs, j0, x)
            row = {
                "kind": "micro",
                "modes": modes,
                "rep": rep,
                "mesh": int(nf),
                "factor_s": factor_s,
                "factor_rel": err_factor,
                "type1_s": type1_s,
                "mode_peak_rel": peak_error(got[:, js], direct),
                "type2_l1_rel": float(np.max(np.abs(got2 - direct2)) / np.abs(coeffs).sum()),
                **probe.record(),
            }
            rows.append(row)
            arrays[f"micro_{modes}_{rep}"] = got
            arrays[f"type2_{modes}_{rep}"] = got2
    return rows


def factorbench(probe, modes_list, repeats):
    """Cold misses across varying sizes/widths; independent full-rule sample."""
    z, q = np.polynomial.legendre.leggauss(spread._QUADRATURE_NODES)
    rows = []
    for modes in modes_list:
        for width in (2, 6, 13, 16):
            nf = host._fine_size(modes, width)
            reference = spread._deconvolution(np, modes, nf, width)
            phi = q * np.exp(spread._BETA_PER_WIDTH * width * (np.sqrt(1 - z * z) - 1))
            sample = np.unique(np.linspace(0, modes - 1, min(17, modes), dtype=int))
            m = sample - modes // 2
            exact = 2.0 / (width * (np.cos(np.outer(m * (np.pi * width / nf), z)) @ phi))
            for rep in range(repeats):
                probe.reset()
                t0 = perf_counter()
                got = host._deconvolution(np, modes, nf, width)
                wall = perf_counter() - t0
                rows.append(
                    {
                        "kind": "factor",
                        "modes": modes,
                        "mesh": int(nf),
                        "width": width,
                        "rep": rep,
                        "factor_s": wall,
                        "factor_rel": float(np.max(np.abs(got / reference - 1.0))),
                        "full_rule_rel": float(np.max(np.abs(got[sample] / exact - 1.0))),
                    }
                )
    return rows


def frozen_inputs(paths):
    rng = np.random.default_rng(1543)
    E = np.r_[rng.uniform(1990.0, 2030.0, 256), 1900.0, 2100.0]
    a = np.pi / rng.uniform(2.0, 20.0, E.size)
    w = rng.normal(size=E.size)
    yield "synthetic", E, a, w, (2000.0, 0.25, 128), {"max_line_modes": 32768}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            c0, h, n = data["axis"].tolist()
            kwargs = json.loads(str(data["kwargs"])) if "kwargs" in data else {}
            allowed = {"residual_tol", "broad_width_eV", "eps", "max_line_modes"}
            unknown = set(kwargs) - allowed
            if unknown:
                raise ValueError(f"unsupported captured kwargs in {path}: {sorted(unknown)}")
            yield (
                digest(path),
                data["E_res"],
                data["a_width"],
                data["weight"],
                (c0, h, int(n)),
                kwargs,
            )


def shared_axes(axis):
    c0, h, n = axis
    # Derived diagnostic shared runs: same original interval, coarser second half.
    first = n // 2
    second = (n - first) // 2
    h2 = (n - first) * h / second
    return [(c0, h, first), (c0 + (first - 0.5) * h + 0.5 * h2, h2, second)]


def run_flush(route, E, a, w, axis, kwargs):
    if route == "uniform":
        return host.host_fourier_bin_mean_reduce(E, a, w, axis, **kwargs)
    return np.concatenate(host.host_fourier_runs_reduce(E, a, w, shared_axes(axis), **kwargs))


def exact_sample_error(route, E, a, w, axis, result):
    """Independent sampled bin means, with bounded line x bin workspace."""
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import _host_bin_mean

    axes = [axis] if route == "uniform" else shared_axes(axis)
    offset = 0
    got, want = [], []
    for c0, h, n in axes:
        count = min(8, n)
        start = (n - count) // 2
        edges = c0 + (start + np.arange(count + 1) - 0.5) * h
        exact = np.zeros(count)
        for lo in range(0, E.size, 4096):
            sl = slice(lo, lo + 4096)
            exact += w[sl] @ _host_bin_mean(a[sl], E[sl], edges, np.full(count, 1.0 / h))
        got.extend(result[offset + start : offset + start + count])
        want.extend(exact)
        offset += n
    return peak_error(np.asarray(got), np.asarray(want))


def flushbench(probe, captures, repeats, arrays):
    rows = []
    host._HOST_FACTOR_CACHE = host._HostFactorCache(128 << 20)
    for rep in range(repeats):
        for name, E, a, w, axis, kwargs in frozen_inputs(captures):
            routes = ("uniform", "shared") if axis[2] >= 4 else ("uniform",)
            for route in routes:
                probe.reset()
                start = perf_counter()
                result = run_flush(route, E, a, w, axis, kwargs)
                wall = perf_counter() - start
                key = f"flush_{name}_{route}_{rep}"
                arrays[key] = result
                rows.append(
                    {
                        "kind": "flush",
                        "input": name,
                        "route": route,
                        "rep": rep,
                        "lines": int(E.size),
                        "axis": list(axis),
                        "kwargs": kwargs,
                        "wall_s": wall,
                        **probe.record(),
                        "sampled_exact_peak_rel": (
                            exact_sample_error(route, E, a, w, axis, result) if rep == 0 else None
                        ),
                    }
                )
    return rows


def warm_jit():
    """Exclude compilation from measured warm arithmetic/cache experiments."""
    phase = np.linspace(0.0, 1.0, 128)
    host.host_es_mode_transform(phase, np.ones((2, 128)), 0, 32)
    host.host_es_mode_evaluate(np.ones(32), 0, phase)
    _, E, a, w, axis, kwargs = next(frozen_inputs([]))
    run_flush("uniform", E, a, w, axis, kwargs)
    run_flush("shared", E, a, w, axis, kwargs)
    host._HOST_FACTOR_CACHE = host._HostFactorCache(128 << 20)


def run(args):
    warm_jit()
    probe = Probe()
    probe.install(args.arm)
    paths = sorted(
        {
            p
            for entry in args.capture
            for p in (entry.glob("flush-*.npz") if entry.is_dir() else [entry])
        }
    )
    if args.capture and not paths:
        raise ValueError("capture inputs matched no flush files")
    arrays = {}
    rows = microbench(probe, args.modes, args.repeats, arrays)
    rows.extend(factorbench(probe, args.factor_modes, args.repeats))
    rows.extend(flushbench(probe, paths, args.repeats, arrays))
    record = {
        **metadata(),
        "arm": args.arm,
        "rows": rows,
        "captures": [{"path": str(p), "sha256": digest(p)} for p in paths],
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "phase_note": "Inclusive summed thread times overlap; do not sum as wall time.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.arm}.json").write_text(json.dumps(record, indent=2) + "\n")
    np.savez(args.output / f"{args.arm}.npz", **arrays)
    failed = any(
        not (
            r["factor_rel"] <= FACTOR_RTOL
            and r["mode_peak_rel"] <= MODE_RTOL
            and r["type2_l1_rel"] <= 1e-11
        )
        for r in rows
        if r["kind"] == "micro"
    )
    failed |= any(
        not (r["factor_rel"] <= FACTOR_RTOL and r["full_rule_rel"] <= FACTOR_RTOL)
        for r in rows
        if r["kind"] == "factor"
    )
    return int(failed or any(not np.isfinite(a).all() for a in arrays.values()))


def timing_summary(output):
    summary = {}
    for arm in ARMS:
        record = json.loads((output / f"{arm}.json").read_text())
        groups = defaultdict(list)
        for row in record["rows"]:
            key = (
                row["kind"],
                row.get("modes"),
                row.get("width"),
                row.get("input"),
                row.get("route"),
            )
            groups[key].append(row)
        timings = []
        for key, rows in groups.items():
            item = dict(zip(("kind", "modes", "width", "input", "route"), key, strict=True))
            for metric in ("factor_s", "type1_s", "wall_s"):
                if metric in rows[0]:
                    item[metric + "_first"] = rows[0][metric]
                    warm = [r[metric] for r in rows[1:]]
                    item[metric + "_warm_median"] = median(warm) if warm else None
            timings.append(item)
        summary[arm] = {"peak_rss_kib_linux": record["peak_rss_kib_linux"], "timings": timings}
    return summary


def compare(output):
    report = []
    failed = False
    with np.load(output / "base.npz", allow_pickle=False) as base:
        for arm in ARMS[1:]:
            with np.load(output / f"{arm}.npz", allow_pickle=False) as candidate:
                if set(base.files) != set(candidate.files):
                    raise ValueError(f"different workloads: {arm}")
                for key in base.files:
                    error = peak_error(candidate[key], base[key])
                    tolerance = SPECTRUM_RTOL if key.startswith("flush_") else MODE_RTOL
                    failed |= not error <= tolerance
                    report.append({"arm": arm, "key": key, "peak_rel": error, "limit": tolerance})
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "timing-summary.json").write_text(json.dumps(timing_summary(output), indent=2) + "\n")
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*ARMS, "compare"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path, action="append", default=[])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--modes", type=int, nargs="+", default=[4096, 4099, 32768, 32771])
    parser.add_argument("--factor-modes", type=int, nargs="+", default=[17, 4099, 131077])
    args = parser.parse_args()
    if args.repeats < 1 or min(args.modes + args.factor_modes) < 1:
        parser.error("positive repeat and mode counts required")
    return compare(args.output) if args.arm == "compare" else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
