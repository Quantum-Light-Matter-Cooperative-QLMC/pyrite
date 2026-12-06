"""CPU characteristic-scoring attribution and cache scaling (#1691).

Usage (CPU NumPy backend; one process per arm):
  characteristic_cpu_attribution_1691.py freeze FIXTURE DIR [--histories N] [--seed S]
  characteristic_cpu_attribution_1691.py frozen DIR OUT_JSON [--repeats R] [--headline-only]
      [--variants V ...] [--chunks C ...]
  characteristic_cpu_attribution_1691.py complete FIXTURE OUT_JSON [--histories N] [--seed S]
  characteristic_cpu_attribution_1691.py summary OUT_JSON IN_JSON...

Fixtures come from ``checks/characteristic_fixtures.py`` (shared with the GPU
band owner, #1692). ``freeze`` runs one transport and writes its scoring rows.

``frozen`` scores those rows through the production emission adapter:

- headline: per variant (``ionization:weights:mode``, e.g.
  ``eedl:none:spectrum``) one warm-up, then ``--repeats`` back-to-back pairs
  with variant order reversed on odd repeats; wall time only, no
  instrumentation. Rows/s is scored segment rows (after cutoff clipping and
  escape splitting, as the accumulator sees them) per wall second.
- memory (intrusive, separate pass): ``tracemalloc`` peak above the
  pre-call level for one call per variant (NumPy registers its data buffers),
  and the process ``ru_maxrss``.
- split (intrusive): one production call with ``_accumulate_line_yields``,
  ``_clip_segments_to_cutoff``, ``segment_escape_paths`` and
  ``_prepared_lines_cached`` timed; ``other`` is the rest of the call.
- stages (intrusive): the captured accumulator inputs of that call replayed
  through :func:`_grouped_stages`, a line-for-line copy of the NumPy grouped
  chain with a timer per stage (``interp``, ``weight``, ``path``, ``tau``,
  ``sigma``, ``transmission``, ``product``, ``reduce``); ``loop`` is the
  replay wall less the stages (Python dispatch, slicing, allocation). The
  replay must equal the production output bitwise.
- candidates: the captured inputs replayed through production
  ``_accumulate_line_yields`` at every ``--chunks`` size (default: the
  runner's CPU chunk plus a ladder) and through :func:`_lean_chain` (the same
  arithmetic with in-place temporaries and one stacked escape matmul) at the
  production chunk, in alternating warm pairs against the production chunk.
  Chunking regroups only the FP64 segment sum; each arm records its largest
  relative line-yield difference from production and whether it is bitwise.

``complete`` runs the fixture's whole ``run_case`` twice in one process (cold,
then warm) with ``mc_characteristic_spectrum`` timed, and records wall,
characteristic share and ``ru_maxrss``. ``PYRITE_MC_CHARACTERISTIC_CHUNK``
pins the characteristic chunk as in production.

``summary`` tabulates headline throughput (summing concurrent workers'
rows/s per node), splits, stage shares and candidate deltas.

Measurement record; no gate and no physics claim.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import characteristic_fixtures as fx

DEFAULT_VARIANTS = (
    "eedl:none:spectrum",
    "eedl:none:band",
    "bote-salvat:none:spectrum",
    "eedl:synthetic:spectrum",
)
CHUNK_LADDER = (2048, 8192, 32768, 131072, 524288)
STAGES = ("interp", "weight", "path", "tau", "sigma", "transmission", "product", "reduce")


def _environment():
    from pyrite._backend import BACKEND, REAL
    from pyrite.validation.check_records import current_revision

    threads = {
        k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    return dict(
        revision=os.environ.get("CODE_SHA") or current_revision(),
        backend=BACKEND.name,
        precision=np.dtype(REAL).name,
        numpy=np.__version__,
        threads=threads,
        slurm_job=os.environ.get("SLURM_JOB_ID"),
        worker=os.environ.get("C1691_WORKER"),
        workers=os.environ.get("C1691_WORKERS"),
        host=os.uname().nodename,
        characteristic_chunk_env=os.environ.get("PYRITE_MC_CHARACTERISTIC_CHUNK"),
    )


def _maxrss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _variant_call(frozen, variant):
    ionization, weights, mode = variant.split(":")
    call, case = fx.production_calls(frozen, ionization_model=ionization, mode=mode)
    if weights == "none":
        return call, case
    if weights != "synthetic":
        raise ValueError(f"unknown weights {weights!r}")

    def weighted():
        with fx.synthetic_shell_weights():
            return call()

    return weighted, case


class _Capture:
    """Time and record ``characteristic`` seams during one production call."""

    NAMES = ("_accumulate_line_yields", "_clip_segments_to_cutoff",
             "segment_escape_paths", "_prepared_lines_cached")  # fmt: skip

    def __init__(self):
        self.seconds = dict.fromkeys(self.NAMES, 0.0)
        self.inputs = []
        self.rows = 0

    def __enter__(self):
        from pyrite.montecarlo.spectrum import characteristic as char

        self._saved = {name: getattr(char, name) for name in self.NAMES}
        for name, fn in self._saved.items():
            setattr(char, name, self._wrap(name, fn))
        return self

    def __exit__(self, *exc):
        from pyrite.montecarlo.spectrum import characteristic as char

        for name, fn in self._saved.items():
            setattr(char, name, fn)

    def _wrap(self, name, fn):
        def timed(*args, **kwargs):
            start = time.perf_counter()
            out = fn(*args, **kwargs)
            self.seconds[name] += time.perf_counter() - start
            if name == "_accumulate_line_yields":
                self.rows += int(args[3].size)
                self.inputs.append((args, dict(kwargs), np.array(out, copy=True)))
            return out

        return timed


def _scored_rows(call):
    with _Capture() as capture:
        call()
    return capture.rows


def _fresh_kwargs(kwargs):
    """Copy accumulator kwargs with a zeroed band accumulator."""
    kwargs = dict(kwargs)
    band = kwargs.get("history_band")
    if band is not None:
        ids, mass, totals = band
        kwargs["history_band"] = (ids, mass, np.zeros_like(totals))
    return kwargs


def _band_totals(kwargs):
    band = kwargs.get("history_band")
    return None if band is None else band[2]


def _grouped_stages(args, kwargs):
    """The NumPy grouped chain of ``_accumulate_line_yields`` with stage timers."""
    from pyrite.montecarlo.spectrum import characteristic as char
    from pyrite.montecarlo.spectrum._ordered_bincount import ordered_bincount
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission

    table, response, mu_by_line, seg_E, seg_L, path_start, path_end = args
    chunk = kwargs["chunk"]
    density = kwargs["number_density_ang3"]
    shell_tables, packed = kwargs.get("shell_tables"), kwargs.get("packed_shells")
    shell_weight, history_band = kwargs.get("shell_weight"), kwargs.get("history_band")
    seconds = dict.fromkeys(STAGES, 0.0)
    clock = time.perf_counter
    total_start = clock()
    n_lines = int(response.shape[1])
    line_yields = np.zeros(n_lines, dtype=np.float64)
    for start in range(0, int(seg_E.size), chunk):
        sl = slice(start, min(start + chunk, int(seg_E.size)))
        rows = int(sl.stop - sl.start)
        t = clock()
        shell_sigma_cm2 = char._interpolate_shell_cross_sections(
            table, seg_E[sl], shell_tables, packed
        )
        seconds["interp"] += clock() - t
        if shell_weight is not None:
            t = clock()
            shell_sigma_cm2 = shell_sigma_cm2 * shell_weight[sl]
            seconds["weight"] += clock() - t
        t = clock()
        path_cm = density * 1.0e24 * (seg_L[sl] * 1.0e-8)
        seconds["path"] += clock() - t
        group = max(1, char._LINE_BATCH_ELEMENTS // max(rows, 1))
        for first in range(0, n_lines, group):
            lines = slice(first, min(first + group, n_lines))
            t = clock()
            mu = mu_by_line[:, lines]
            tau_start, tau_end = path_start[sl] @ mu, path_end[sl] @ mu
            t2 = clock()
            effective = shell_sigma_cm2 @ response[:, lines]
            t3 = clock()
            transmission = mean_transmission(tau_start, tau_end, xp=np)
            t4 = clock()
            weighted = path_cm[:, None] * effective * transmission
            t5 = clock()
            if history_band is None:
                line_yields[lines] += np.sum(weighted, axis=0)
            else:
                ids, mass, totals = history_band
                row_mass = np.sum(weighted * mass[None, lines], axis=1, dtype=np.float64)
                totals += ordered_bincount(ids[sl], row_mass, minlength=totals.size)
            t6 = clock()
            seconds["tau"] += t2 - t
            seconds["sigma"] += t3 - t2
            seconds["transmission"] += t4 - t3
            seconds["product"] += t5 - t4
            seconds["reduce"] += t6 - t5
    wall = clock() - total_start
    seconds["loop"] = wall - sum(seconds.values())
    return line_yields, seconds, wall


def _lean_chain(table, response, mu_by_line, seg_E, seg_L, path_start, path_end, *,
                chunk, number_density_ang3, shell_tables=None, packed_shells=None,
                shell_weight=None, history_band=None):  # fmt: skip
    """Grouped chain with fewer temporaries (candidate; same elementwise arithmetic).

    One matmul over stacked escape endpoints replaces two, and the
    transmission and weighting run in place. ``mean_transmission``'s
    expression is reproduced operation for operation.
    """
    from pyrite.montecarlo.spectrum import characteristic as char
    from pyrite.montecarlo.spectrum._ordered_bincount import ordered_bincount

    n_lines = int(response.shape[1])
    line_yields = np.zeros(n_lines, dtype=np.float64)
    for start in range(0, int(seg_E.size), chunk):
        sl = slice(start, min(start + chunk, int(seg_E.size)))
        rows = int(sl.stop - sl.start)
        sigma = char._interpolate_shell_cross_sections(
            table, seg_E[sl], shell_tables, packed_shells
        )
        if shell_weight is not None:
            sigma *= shell_weight[sl]
        path_cm = number_density_ang3 * 1.0e24 * (seg_L[sl] * 1.0e-8)
        ends = np.concatenate((path_start[sl], path_end[sl]))
        group = max(1, char._LINE_BATCH_ELEMENTS // max(rows, 1))
        for first in range(0, n_lines, group):
            lines = slice(first, min(first + group, n_lines))
            tau = ends @ mu_by_line[:, lines]
            a, b = tau[:rows], tau[rows:]
            lo = np.minimum(a, b)
            d = np.subtract(b, a, out=b)
            np.abs(d, out=d)
            small = d <= 1.0e-4
            safe = np.where(small, 1.0, d)
            ratio = np.negative(safe, out=safe)
            np.expm1(ratio, out=ratio)
            np.negative(ratio, out=ratio)
            ratio /= np.where(small, 1.0, d)
            if small.any():
                ds = d[small]
                ratio[small] = 1.0 - 0.5 * ds + ds * ds / 6.0
            np.negative(lo, out=lo)
            np.exp(lo, out=lo)
            lo *= ratio
            weighted = sigma @ response[:, lines]
            np.multiply(path_cm[:, None], weighted, out=weighted)
            weighted *= lo
            if history_band is None:
                line_yields[lines] += np.sum(weighted, axis=0)
            else:
                ids, mass, totals = history_band
                weighted *= mass[None, lines]
                row_mass = np.sum(weighted, axis=1, dtype=np.float64)
                totals += ordered_bincount(ids[sl], row_mass, minlength=totals.size)
    return line_yields


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = max(float(np.max(np.abs(b), initial=0.0)), np.finfo(float).tiny)
    return float(np.max(np.abs(a - b), initial=0.0)) / scale


def _replay(fn, inputs, chunk=None):
    """Replay captured accumulator calls; returns (outputs, seconds)."""
    outs = []
    start = time.perf_counter()
    for args, kwargs, _ref in inputs:
        kwargs = _fresh_kwargs(kwargs)
        if chunk is not None:
            kwargs["chunk"] = int(chunk)
        out = fn(*args, **kwargs)
        totals = _band_totals(kwargs)
        outs.append(np.array(out if totals is None else totals, copy=True))
    return outs, time.perf_counter() - start


def _reference(inputs):
    """Production outputs of the captured calls at the production chunk."""
    from pyrite.montecarlo.spectrum import characteristic as char

    outs, _ = _replay(char._accumulate_line_yields, inputs)
    return outs


def _stats(times):
    t = np.asarray(times, float)
    mid = float(np.median(t))
    return dict(median_s=mid, min_s=float(t.min()), max_s=float(t.max()), calls=int(t.size),
                relative_range=float((t.max() - t.min()) / mid),
                relative_mad=float(np.median(np.abs(t - mid)) / mid))  # fmt: skip


def _headline(calls, repeats):
    for call in calls.values():
        call()  # warm-up: tables, caches, allocator
    samples = {name: [] for name in calls}
    order = list(calls)
    for rep in range(repeats):
        for name in order if rep % 2 == 0 else order[::-1]:
            for _ in range(2):
                start = time.perf_counter()
                calls[name]()
                samples[name].append(time.perf_counter() - start)
    return samples


def _memory(call):
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    call()
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    return peak / 2**20


def _candidates(inputs, production_chunk, chunks, repeats):
    from pyrite.montecarlo.spectrum import characteristic as char

    reference = _reference(inputs)
    arms = {f"chunk:{production_chunk}": (char._accumulate_line_yields, production_chunk)}
    for c in chunks:
        arms.setdefault(f"chunk:{c}", (char._accumulate_line_yields, c))
    arms[f"lean:{production_chunk}"] = (_lean_chain, production_chunk)
    base_name = f"chunk:{production_chunk}"
    records = {}
    for name, (fn, chunk) in arms.items():
        outs, _ = _replay(fn, inputs, chunk)  # warm-up and agreement
        rel = max((_rel(o, r) for o, r in zip(outs, reference, strict=True)), default=0.0)
        bitwise = all(np.array_equal(o, r) for o, r in zip(outs, reference, strict=True))
        pairs = []
        for rep in range(repeats):
            pair = {}
            for arm in (base_name, name) if rep % 2 == 0 else (name, base_name):
                fn_, chunk_ = arms[arm]
                pair[arm] = _replay(fn_, inputs, chunk_)[1]
            pairs.append((pair[base_name], pair[name]))
        ratios = [arm / base for base, arm in pairs]
        records[name] = dict(
            chunk=int(chunk),
            max_rel_vs_production=rel,
            bitwise=bitwise,
            base_s=[b for b, _ in pairs],
            arm_s=[a for _, a in pairs],
            median_ratio=float(np.median(ratios)),
            ratio_range=[float(min(ratios)), float(max(ratios))],
            transient_peak_MiB=_memory(lambda fn=fn, chunk=chunk: _replay(fn, inputs, chunk)),
        )
        print(name, json.dumps({k: records[name][k] for k in ("median_ratio", "max_rel_vs_production", "bitwise")}), flush=True)  # fmt: skip
    return records


def frozen(args):
    from pyrite.montecarlo import runner

    frozen_rows = fx.load_rows(args.dir)
    meta = frozen_rows["meta"]
    calls, cases = {}, {}
    for variant in args.variants:
        calls[variant], cases[variant] = _variant_call(frozen_rows, variant)
    report = dict(issue=1691, procedure="checks/characteristic_cpu_attribution_1691.py frozen",
                  **_environment(), fixture=meta, variants=list(args.variants),
                  repeats=args.repeats)  # fmt: skip
    first = cases[args.variants[0]]
    grid = frozen_rows["E_grid"]
    report["production_chunk"] = int(runner._characteristic_chunk(first, grid.size))
    report["scored_rows"] = {v: _scored_rows(c) for v, c in calls.items()}
    samples = _headline(calls, args.repeats)
    report["headline"] = {
        v: dict(_stats(s), samples=s, rows_per_s=report["scored_rows"][v] / float(np.median(s)))
        for v, s in samples.items()
    }
    report["maxrss_after_headline_MiB"] = _maxrss_mib()
    print(json.dumps({v: round(h["median_s"], 4) for v, h in report["headline"].items()}), flush=True)  # fmt: skip
    if not args.headline_only:
        report["transient_peak_MiB"] = {v: _memory(c) for v, c in calls.items()}
        report["split"], report["stages"], report["candidates"] = {}, {}, {}
        for variant, call in calls.items():
            start = time.perf_counter()
            with _Capture() as capture:
                call()
            wall = time.perf_counter() - start
            split = dict(capture.seconds)
            split["other"] = wall - sum(split.values())
            report["split"][variant] = dict(wall_s=wall, seconds=split)
            from pyrite.montecarlo.spectrum import characteristic as char

            stage_walls, stage_sums, identical = [], dict.fromkeys((*STAGES, "loop"), 0.0), True
            for args_, kwargs, ref in capture.inputs:
                kwargs = _fresh_kwargs(kwargs)
                out, seconds, w = _grouped_stages(args_, kwargs)
                totals = _band_totals(kwargs)
                identical &= bool(np.array_equal(out if totals is None else totals,
                                                 _replay(char._accumulate_line_yields, [(args_, kwargs, ref)])[0][0]))  # fmt: skip
                stage_walls.append(w)
                for k, v in seconds.items():
                    stage_sums[k] += v
            report["stages"][variant] = dict(
                wall_s=sum(stage_walls), seconds=stage_sums, bitwise_vs_production=identical,
                calls=len(capture.inputs),
                shapes=[dict(rows=int(a[3].size), shells=int(a[1].shape[0]), lines=int(a[1].shape[1]),
                             layers=int(a[2].shape[0])) for a, _k, _r in capture.inputs],
            )  # fmt: skip
            if variant in args.candidate_variants:
                report["candidates"][variant] = _candidates(
                    capture.inputs, report["production_chunk"], args.chunks, args.repeats
                )
            print(variant, json.dumps(report["split"][variant]["seconds"]), flush=True)
    report["maxrss_MiB"] = _maxrss_mib()
    report["complete"] = True
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=str) + "\n")


def complete(args):
    from pyrite.montecarlo import runner

    case, info = fx.build_case(args.fixture, args.histories, args.seed)
    timers = {"characteristic": 0.0, "calls": 0}
    real = runner.mc_characteristic_spectrum

    def timed(*a, **k):
        start = time.perf_counter()
        try:
            return real(*a, **k)
        finally:
            timers["characteristic"] += time.perf_counter() - start
            timers["calls"] += 1

    runner.mc_characteristic_spectrum = timed
    runs = []
    for label in ("cold", "warm"):
        timers.update(characteristic=0.0, calls=0)
        start = time.perf_counter()
        result = runner.run_case(case, transport_core=fx.TRANSPORT_CORE)
        wall = time.perf_counter() - start
        spectrum = np.asarray(result.get("spec_characteristic"), float)
        runs.append(dict(run=label, wall_s=wall, characteristic_s=timers["characteristic"],
                         characteristic_calls=timers["calls"],
                         characteristic_share=timers["characteristic"] / wall,
                         characteristic_total=float(spectrum.sum()),
                         maxrss_MiB=_maxrss_mib()))  # fmt: skip
        print(json.dumps(runs[-1]), flush=True)
    report = dict(issue=1691, procedure="checks/characteristic_cpu_attribution_1691.py complete",
                  **_environment(), workload=info,
                            runs=runs)  # fmt: skip
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=str) + "\n")


def summary(args):
    rows = []
    nodes = {}
    for path in args.inputs:
        rec = json.loads(Path(path).read_text())
        if "headline" not in rec:
            continue
        fixture = rec["fixture"]["fixture"]
        worker = rec.get("worker")
        workers = int(rec.get("workers") or 1)
        chunk = rec.get("characteristic_chunk_env") or "production"
        job = rec.get("slurm_job") or ""
        for variant, h in rec["headline"].items():
            if worker is not None:
                key = (job, fixture, variant, chunk, workers)
                rates = nodes.setdefault(key, {})
                worker_index = int(worker)
                if worker_index in rates or not 0 <= worker_index < workers:
                    raise ValueError(f"invalid or duplicate worker {worker} for {key}")
                rates[worker_index] = h["rows_per_s"]
            if rec.get("stages", {}).get(variant):
                st = rec["stages"][variant]
                share = {k: v / st["wall_s"] for k, v in st["seconds"].items()}
            else:
                share = None
            rows.append(dict(file=path, fixture=fixture, variant=variant, chunk=chunk,
                             workers=workers,
                             median_s=h["median_s"], rows_per_s=h["rows_per_s"],
                             relative_range=h["relative_range"], stage_share=share,
                             split=rec.get("split", {}).get(variant),
                             candidates={k: dict(median_ratio=c["median_ratio"],
                                                 max_rel=c["max_rel_vs_production"],
                                                 peak_MiB=c["transient_peak_MiB"])
                                         for k, c in rec.get("candidates", {}).get(variant, {}).items()},
                             maxrss_MiB=rec.get("maxrss_MiB") or rec.get("maxrss_after_headline_MiB")))  # fmt: skip
    node = []
    for (job, fixture, variant, chunk, workers), rates in sorted(nodes.items()):
        values = list(rates.values())
        node.append(dict(slurm_job=job, fixture=fixture, variant=variant, chunk=chunk,
                         workers=workers, processes=len(values),
                         node_rows_per_s=sum(values) if len(values) == workers else None,
                         per_worker_rows_per_s=float(np.median(values))))  # fmt: skip
    out = dict(records=rows, node_throughput=node)
    Path(args.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    for n in node:
        rate = n["node_rows_per_s"]
        throughput = f"{rate:.3e} rows/s" if rate is not None else "incomplete"
        print(
            f"{n['fixture']:>12} {n['variant']:<28} chunk={n['chunk']:>10} "
            f"workers={n['processes']}/{n['workers']}  node {throughput}  "
            f"per-worker {n['per_worker_rows_per_s']:.3e}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("fixture", choices=fx.WORKLOADS)
    p.add_argument("dir", type=Path)
    p.add_argument("--histories", type=int, default=fx.DEFAULT_HISTORIES)
    p.add_argument("--seed", type=int, default=fx.DEFAULT_SEED)
    p.set_defaults(func=lambda a: print(json.dumps(fx.freeze(a.fixture, a.dir, a.histories, a.seed), default=str)))  # fmt: skip
    p = sub.add_parser("frozen")
    p.add_argument("dir", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--headline-only", action="store_true")
    p.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    p.add_argument("--candidate-variants", nargs="*", default=["eedl:none:spectrum", "eedl:none:band"])  # fmt: skip
    p.add_argument("--chunks", nargs="*", type=int, default=list(CHUNK_LADDER))
    p.set_defaults(func=frozen)
    p = sub.add_parser("complete")
    p.add_argument("fixture", choices=fx.WORKLOADS)
    p.add_argument("out", type=Path)
    p.add_argument("--histories", type=int, default=fx.DEFAULT_HISTORIES)
    p.add_argument("--seed", type=int, default=fx.DEFAULT_SEED)
    p.set_defaults(func=complete)
    p = sub.add_parser("summary")
    p.add_argument("out", type=Path)
    p.add_argument("inputs", nargs="+")
    p.set_defaults(func=summary)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
