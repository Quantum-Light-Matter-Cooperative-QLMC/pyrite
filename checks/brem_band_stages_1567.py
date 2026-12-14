"""Stage profile and cell census of CUDA FP32 BremsLib band scoring (#1567).

Usage (from a frozen-batch probe): ``run_stages(fixture, out_json, reps=3)``.
``fixture`` supplies ``score`` (zero-argument callable returning the complete
per-primary band vector), ``synchronize`` (device fence) and ``metadata``.

Three passes over identical frozen inputs, each after one warm-up call:

* ``unfenced``: wall time of ``reps`` production calls (the headline cost).
* ``fenced``: the same calls with a device fence around each instrumented
  stage, giving inclusive stage wall times. Fencing serializes the stream, so
  its total exceeds ``unfenced``; the overhead is reported, not hidden.
* ``census``: one untimed call recording, per band launch, the cell population
  that could be skipped: kinematically forbidden cells (``k > T`` or
  ``k <= 0``), rows on the EEDL/BH fallback, the row-to-primary contention of
  the grouping atomics, and (reported separately) strongly absorbed cells.

With ``nvtx=True`` one extra unfenced call is bracketed by
``cudaProfilerStart/Stop`` with NVTX stage ranges, for
``nsys profile --capture-range=cudaProfilerApi``. With ``trim=True`` an
interleaved pass compares full-range launches with the production trailing
zero-weight trim on identical inputs (timing and bitwise equality).
Measurement record only; it changes no production path.
"""

import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

# Inclusive stages: (label, module, attribute). Element reductions recurse
# over row batches; only the outermost call is counted as ``element``.
STAGES = (
    ("element", "pyrite.montecarlo.spectrum.brem_jit_kernel", "run_bremslib_element_reduction"),
    ("segment_state", "pyrite.montecarlo.spectrum.brem_bremslib", "bremslib_segment_state"),
    ("bracketing", "pyrite.montecarlo.spectrum.brem_bremslib", "_angular_brackets"),
    ("angular_gather", "pyrite.montecarlo.spectrum._brem_angular_gather", "gather_angular_values"),
    (
        "reduction_launch",
        "pyrite.montecarlo.spectrum.brem_jit_kernel",
        "run_bremslib_brem_reduction_kernel",
    ),
    ("group_rows", "pyrite.montecarlo.spectrum.brem_band_jit", "_group_primary_rows"),
)
ABSORBED = (1e-3, 1e-6)
CENSUS_CHUNK = 16384


def _module(name):
    import importlib

    return importlib.import_module(name)


class _Fenced:
    """Callable proxy timing ``target`` between device fences."""

    def __init__(self, label, target, fence, totals, depth):
        self.label, self.target, self.fence = label, target, fence
        self.totals, self.depth = totals, depth

    def __getitem__(self, launch):  # raw-kernel launch syntax: kernel[grid, block]
        return _Fenced(self.label, self.target[launch], self.fence, self.totals, self.depth)

    def __call__(self, *args, **kwargs):
        outer = self.depth[self.label] == 0
        self.depth[self.label] += 1
        try:
            if outer:
                self.fence()
                start = perf_counter()
            result = self.target(*args, **kwargs)
            if outer:
                self.fence()
                self.totals[self.label]["seconds"] += perf_counter() - start
                self.totals[self.label]["calls"] += 1
            return result
        finally:
            self.depth[self.label] -= 1


class _Ranged:
    """Callable proxy marking ``target`` with an NVTX range (no fence)."""

    def __init__(self, label, target):
        self.label, self.target = label, target

    def __getitem__(self, launch):
        return _Ranged(self.label, self.target[launch])

    def __call__(self, *args, **kwargs):
        from cupyx.profiler import time_range

        with time_range(self.label):
            return self.target(*args, **kwargs)


@contextmanager
def _instrumented(wrap):
    with ExitStack() as stack:
        for label, module, attribute in STAGES:
            owner = _module(module)
            stack.enter_context(
                patch.object(owner, attribute, wrap(label, getattr(owner, attribute)))
            )
        # _band_kernel is a cached factory (dtype, evaluate_absorbed); wrap the
        # kernel it returns.
        band = _module("pyrite.montecarlo.spectrum.brem_band_jit")
        factory = band._band_kernel
        stack.enter_context(
            patch.object(
                band,
                "_band_kernel",
                lambda *args, **kwargs: wrap("band_kernel", factory(*args, **kwargs)),
            )
        )
        yield


def fenced_pass(fixture, reps):
    fence = fixture["synchronize"]
    totals = defaultdict(lambda: {"seconds": 0.0, "calls": 0})
    depth = defaultdict(int)
    walls = []
    with _instrumented(lambda label, target: _Fenced(label, target, fence, totals, depth)):
        for _ in range(reps):
            fence()
            start = perf_counter()
            fixture["score"]()
            fence()
            walls.append(perf_counter() - start)
    stages = {key: {"seconds": value["seconds"] / reps, "calls": value["calls"] / reps}
              for key, value in totals.items()}  # fmt: skip
    total = float(np.mean(walls))
    get = lambda key: stages.get(key, {}).get("seconds", 0.0)  # noqa: E731
    derived = {
        # Casts, gathers and allocations between segment state and launch.
        "per_call_staging": get("element") - get("segment_state") - get("reduction_launch"),
        "segment_state_other": get("segment_state") - get("bracketing") - get("angular_gather"),
        "launch_other": get("reduction_launch") - get("band_kernel") - get("group_rows"),
        # Row gathers, incident state, layer paths and the host transfer.
        "outside_element": total - get("element"),
    }
    return {"wall_s": walls, "mean_wall_s": total, "stages": stages, "derived_s": derived}


def unfenced_pass(fixture, reps):
    fence = fixture["synchronize"]
    walls = []
    for _ in range(reps):
        fence()
        start = perf_counter()
        fixture["score"]()
        fence()
        walls.append(perf_counter() - start)
    return {"wall_s": walls, "mean_wall_s": float(np.mean(walls))}


def nvtx_capture(fixture):
    import cupy as cp

    fence = fixture["synchronize"]
    with _instrumented(_Ranged):
        fence()
        cp.cuda.profiler.start()
        try:
            fixture["score"]()
            fence()
        finally:
            cp.cuda.profiler.stop()


def _launch_census(arguments, band_weights, row_electron):
    """Count skippable cells for one band launch (separate, untimed pass)."""
    import cupy as cp

    T_keV, path_flat, mu_flat, energies = arguments[0], arguments[7], arguments[8], arguments[9]
    available = arguments[15]
    n_layers = int(arguments[24])
    if isinstance(band_weights, tuple):
        band_weights, offsets = band_weights[:2]  # packed launches add route flags
        offsets = cp.asnumpy(offsets).astype(np.int64)
    else:
        offsets = np.array([0, band_weights.size])
    n_rows, n_energies = int(T_keV.size), int(energies.size)
    nodes = np.concatenate(
        [np.arange(a, b) for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    )
    nodes_dev = cp.asarray(nodes)
    k = energies[nodes_dev].astype(cp.float64)
    mu = mu_flat.reshape(n_layers, n_energies)[:, nodes_dev].astype(cp.float64)
    paths = path_flat.reshape(n_rows, 2, n_layers).astype(cp.float64)
    weights = band_weights[nodes_dev]
    counts = {"forbidden": 0, "allowed": 0, "fallback_rows": int((available <= 0).sum())}
    # Nodes inside the launched ranges that carry zero band weight.
    counts["zero_weight_nodes"] = int((weights == 0).sum())
    counts.update({f"absorbed_below_{floor:g}": 0 for floor in ABSORBED})
    for first in range(0, n_rows, CENSUS_CHUNK):
        rows = slice(first, first + CENSUS_CHUNK)
        allowed = (k[None, :] > 0) & (k[None, :] <= T_keV[rows, None].astype(cp.float64) * 1e3)
        tau0 = paths[rows, 0, :] @ mu
        tau1 = paths[rows, 1, :] @ mu
        delta = cp.abs(tau1 - tau0)
        mean = cp.where(delta > 1e-3, -cp.expm1(-delta) / cp.maximum(delta, 1e-30), 1 - delta / 2)
        transmission = cp.exp(-cp.minimum(tau0, tau1)) * mean
        counts["allowed"] += int(allowed.sum())
        counts["forbidden"] += int((~allowed).sum())
        for floor in ABSORBED:
            counts[f"absorbed_below_{floor:g}"] += int((allowed & (transmission < floor)).sum())
    per_primary = cp.asnumpy(cp.bincount(row_electron))
    per_primary = per_primary[per_primary > 0]
    # Adjacent rows hitting the same output address serialize the atomics.
    host = cp.asnumpy(row_electron)
    runs = np.diff(np.flatnonzero(np.diff(host, prepend=-1, append=-1) != 0))
    counts.update(
        rows=n_rows,
        band_nodes=int(nodes.size),
        bands=int(offsets.size - 1),
        cells=n_rows * int(nodes.size),
        primaries=int(per_primary.size),
        rows_per_primary_max=int(per_primary.max(initial=0)),
        rows_per_primary_mean=float(per_primary.mean()) if per_primary.size else 0.0,
        same_primary_run_mean=float(runs.mean()) if runs.size else 0.0,
        T_keV_min=float(T_keV.min()),
        T_keV_max=float(T_keV.max()),
        k_eV_min=float(k.min()),
        k_eV_max=float(k.max()),
    )
    return counts


def census_pass(fixture):
    band = _module("pyrite.montecarlo.spectrum.brem_band_jit")
    original = band.run_bremslib_band_kernel
    launches = []

    def observed(arguments, band_weights, row_electron, out, n_threads):
        launches.append(_launch_census(arguments, band_weights, row_electron))
        launches[-1]["threads"] = int(n_threads)
        return original(arguments, band_weights, row_electron, out, n_threads)

    with patch.object(band, "run_bremslib_band_kernel", observed):
        fixture["score"]()
    totals = {key: sum(item[key] for item in launches)
              for key in ("rows", "cells", "forbidden", "allowed", "fallback_rows",
                          *(f"absorbed_below_{floor:g}" for floor in ABSORBED))}  # fmt: skip
    cells = totals["cells"] or 1
    totals["forbidden_share"] = totals["forbidden"] / cells
    for floor in ABSORBED:
        totals[f"absorbed_below_{floor:g}_share"] = totals[f"absorbed_below_{floor:g}"] / cells
    return {"launches": launches, "totals": totals}


@contextmanager
def full_band_launch():
    """Reference arm: launch every node, as before the trailing-zero trim."""
    band = _module("pyrite.montecarlo.spectrum.brem_band_jit")
    original = band.run_bremslib_band_kernel

    def launch(arguments, band_weights, row_electron, out, n_threads):
        if isinstance(band_weights, tuple) and int(band_weights[1].size) == 2:
            values = band_weights[0]
            band_weights = (values, band.xp.asarray([0, values.size], dtype=np.uint32))
        return original(arguments, band_weights, row_electron, out, n_threads)

    with patch.object(band, "run_bremslib_band_kernel", launch):
        yield


def trim_pass(fixture, reps):
    """Interleaved full-range vs trimmed launches on identical frozen inputs.

    FP64 primary atomics make repeated calls of one arm differ in the last
    bits, so each arm's own spread is the floor the cross-arm gap is read
    against; peak-normalized differences are reported for both.
    """
    from pyrite._backend import _to_cpu

    fence = fixture["synchronize"]
    arms = {"full": [], "trimmed": []}
    vectors = {"full": [], "trimmed": []}
    for rep in range(reps):
        for arm in ("full", "trimmed") if rep % 2 == 0 else ("trimmed", "full"):
            scope = full_band_launch() if arm == "full" else nullcontext()
            with scope:
                fence()
                start = perf_counter()
                values = fixture["score"]()
                fence()
            arms[arm].append(perf_counter() - start)
            vectors[arm].append(np.array(_to_cpu(values), dtype=np.float64))
    reference = vectors["full"][0]
    peak = float(np.max(np.abs(reference))) or 1.0

    def spread(group):
        return max(float(np.max(np.abs(v - w))) for v in group for w in group)

    cross = max(float(np.max(np.abs(v - w))) for v in vectors["full"] for w in vectors["trimmed"])
    return {
        "wall_s": arms,
        "speedup": float(np.mean(arms["full"]) / np.mean(arms["trimmed"])),
        "bitwise_equal": all(np.array_equal(reference, v) for v in vectors["trimmed"]),
        "peak": peak,
        "max_abs_full_vs_trimmed": cross,
        "max_abs_within_full": spread(vectors["full"]),
        "max_abs_within_trimmed": spread(vectors["trimmed"]),
        "peak_normalized_full_vs_trimmed": cross / peak,
        "primaries": int(reference.size),
    }


def run_stages(fixture, output, *, reps=3, nvtx=False, trim=False):
    output = Path(output)
    record = {"metadata": fixture.get("metadata"), "reps": reps}

    def save():
        output.write_text(json.dumps(record, indent=2, default=str))

    fixture["score"]()  # warm JIT, pools and caches before any timed pass
    record["unfenced"] = unfenced_pass(fixture, reps)
    save()
    record["fenced"] = fenced_pass(fixture, reps)
    record["fence_overhead"] = record["fenced"]["mean_wall_s"] / record["unfenced"]["mean_wall_s"]
    save()
    record["census"] = census_pass(fixture)
    save()
    if trim:
        record["trim"] = trim_pass(fixture, reps)
        save()
    if nvtx:
        nvtx_capture(fixture)
        record["nvtx_capture"] = True
        save()
    return record


if __name__ == "__main__":
    raise SystemExit(__doc__)
