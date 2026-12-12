"""Replay fixed-grid CXR with and without the fused prism query for #2008."""

import argparse
import cProfile
import json
from contextlib import nullcontext
from dataclasses import replace
from functools import wraps
from pathlib import Path
from runpy import run_path
from time import perf_counter_ns

import numpy as np
from pyrite.execution.history_gpu import HistoryGPUExecutor

from checks.gpu_feeding_probe import _digest, _spectrum_bins
from checks.streamed_scoring_memory import _case
from pyrite._backend import BACKEND, REAL
from pyrite._gpu_phases import phase
from pyrite._math_mode import math_mode_scope
from pyrite.campaign.realization import prepare_executor_case
from pyrite.montecarlo import runner
from pyrite.montecarlo.realization import core_pin_override
from pyrite.montecarlo.runner.shard_scoring import (
    merge_shard_spectra,
    resolve_shard_plan,
    score_history_shard,
    scoring_scope,
)
from pyrite.montecarlo.spectrum import segment_escape
from pyrite.montecarlo.spectrum.cxr import _batched, _setup, _spectrum
from pyrite.montecarlo.transport.precision import precision_from_env

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["plain", "device", "memory", "cprofile"])
parser.add_argument("output", type=Path)
args = parser.parse_args()
if precision_from_env() != "fp64" or np.dtype(REAL) != np.dtype(np.float32):
    parser.error("requires FP64 transport and FP32 scoring")
cp = BACKEND.cp
sync = cp.cuda.Device().synchronize
total, width = 40_000, 5000
case = _case("hopg", total, 30, 1e4, 0, point_spot=True, fixed_reflections=True)
with core_pin_override("cuda"):
    transport = runner._transport_case(case, transport_core="cuda", keep_segments_on_device=True)
block_case = prepare_executor_case(HistoryGPUExecutor(block_electrons=width, eager=True), case)
rows = transport["segs"]
ids = rows["electron_id"].get()
if not np.all(ids[:-1] <= ids[1:]):
    raise RuntimeError("rows must be in electron-major order")
edges = np.searchsorted(ids, np.arange(0, total + 1, width))
if edges[0] != 0 or edges[-1] != ids.size:
    raise RuntimeError("history partitions do not cover all resident rows")
blocks = []
for start, stop in zip(edges, edges[1:], strict=False):
    block = {
        key: value[start:stop]
        if isinstance(value, cp.ndarray) and value.ndim and value.shape[0] == ids.size
        else value
        for key, value in rows.items()
    }
    block["Ne"] = width
    if "n_segments" in block:
        block["n_segments"] = int(stop - start)
    blocks.append(block)


def resident():
    return runner._spectrum_case(case, transport)


def blocked():
    with scoring_scope(block_case):
        plan = resolve_shard_plan(block_case, lambda: ())
        partials = []
        for rows in blocks:
            partials.append(score_history_shard(block_case, rows, plan))
            sync()
        return merge_shard_spectra(block_case, plan, partials)


# Use the first seven 5k blocks plus a final 4k and 1k block, covering
# the same resident rows. Avoid a separate transport for the tail control.
def resident_slice(first, last):
    start, stop = np.searchsorted(ids, [first, last])
    block = {
        key: value[start:stop]
        if isinstance(value, cp.ndarray) and value.ndim and value.shape[0] == ids.size
        else value
        for key, value in rows.items()
    }
    block.update(Ne=last - first, n_segments=int(stop - start))
    return block


def score_blocks(parts):
    with scoring_scope(block_case):
        plan = resolve_shard_plan(block_case, lambda: ())
        partials = []
        for part in parts:
            partials.append(score_history_shard(block_case, part, plan))
            sync()
        return merge_shard_spectra(block_case, plan, partials)


def short_tail():
    return score_blocks(tail_parts)


tail_parts = [*blocks[:7], resident_slice(35000, 39000), resident_slice(39000, 40000)]
whole = dict(joined=resident, blocks=blocked, tail=short_tail)
recorded = None
recorded_requests = {}
score = _spectrum._mc_spectrum
pool = cp.get_default_memory_pool()
peak = 0
allocation_calls = allocation_bytes = 0
prism = run_path(str(args.output.with_name("prism_candidate.py")))["PrismProbe"](cp, phase)
want_candidate = False


def measure_alloc(size):
    global peak, allocation_calls, allocation_bytes
    allocation_calls += 1
    allocation_bytes += size
    ptr = pool.malloc(size)
    peak = max(peak, pool.used_bytes())
    return ptr


@wraps(score)
def instrument(request):
    if recorded is not None:
        recorded.append(request)
    eligible = (
        want_candidate
        and not request.coherent
        and request.layers is None
        and request.groove is None
        and request.truncation_audit is None
        and request.coefficient_capture is None
        and request.temporal is None
        and request.segments.get("_stream_escape_recovery") is None
    )
    with phase("cxr.score"), prism.active() if eligible else nullcontext():
        original = segment_escape.first_prism_exit
        try:
            segment_escape.first_prism_exit = prism.evaluate
            return score(request)
        finally:
            segment_escape.first_prism_exit = original


_spectrum._mc_spectrum = instrument


def tag(owner, name, label):
    fn = getattr(owner, name)

    @wraps(fn)
    def wrapped(*args, **kwargs):
        with phase("cxr." + label):
            return fn(*args, **kwargs)

    setattr(owner, name, wrapped)


for owner, name, label in (
    (_spectrum, "_prepare_spectrum", "prepare"),
    (_setup, "_clip_segments_to_cutoff", "cutoff"),
    (_setup, "_flight_groups", "flight-groups"),
    (_setup, "expand_escape_pieces", "escape-expand"),
    (_setup, "segment_escape_gradient", "escape-gradient"),
    (_setup, "segment_escape_pieces", "escape-pieces"),
    (_setup, "_line_tabulation_grid", "table-grid"),
    (_spectrum, "_accumulate_batched", "batched"),
    (_batched, "_batched_tables", "reflection-tables"),
    (_spectrum, "_finalize_spectrum", "finalize"),
):
    tag(owner, name, label)


def cxr_only(requests):
    with math_mode_scope("reproducible"):
        return [instrument(req) for req in requests]


arms = {}
first = {}
expected = {}


def timed(fn):
    start = perf_counter_ns()
    output = fn()
    sync()
    return output, perf_counter_ns() - start


for name, fn in whole.items():
    recorded = []
    result, first["whole." + name] = timed(fn)
    requests, recorded = tuple(recorded), None
    recorded_requests[name] = requests
    assert len(requests) == {"joined": 1, "blocks": 8, "tail": 9}[name], (name, len(requests))
    assert all(not req.coherent and req.truncation_audit is None for req in requests)
    assert all(
        np.array_equal(req.E_grid_eV, requests[0].E_grid_eV)
        and req.hkl_list == requests[0].hkl_list
        for req in requests
    )
    ref = _spectrum_bins(result)
    arms["whole." + name] = (fn, _spectrum_bins)
    expected["whole." + name] = ref
    # Keep the same production request plus its fixed inputs. Use fresh
    # per-request caches so replay retains the original setup work.

    def only(reqs=requests):
        return cxr_only(
            [
                replace(req, _table_cache={} if req._table_cache is not None else None)
                for req in reqs
            ]
        )

    def bins(output):
        return [np.asarray(part).tolist() for part in output]

    arms["cxr." + name] = (only, bins)
    output, first["cxr." + name] = timed(only)
    expected["cxr." + name] = bins(output)
    summed = np.add.accumulate(np.stack(output), axis=0)[-1]
    assert np.array_equal(summed, ref["spec"]), (name, np.max(abs(summed - ref["spec"])))


def fused(fn):
    global want_candidate
    want_candidate = True
    try:
        return fn()
    finally:
        want_candidate = False


def same_bits(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        return all(same_bits(actual[key], expected[key]) for key in expected)
    a, b = np.asarray(actual), np.asarray(expected)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


for name, (fn, convert) in tuple(arms.items()):
    candidate = "fused." + name

    def candidate_fn(base=fn):
        return fused(base)

    arms[candidate] = (candidate_fn, convert)
    expected[candidate] = expected[name]
    output, first[candidate] = timed(candidate_fn)
    assert same_bits(convert(output), expected[name]), candidate

# Check every face/distance result across the actual workload in one
# separate pass, plus ties, zero-direction axes and unsupported routes.
if args.mode == "plain":
    prism.exercise_boundaries()

    recovery_calls = []

    def recovery(segments, index, n_hat, **kwargs):
        recovery_calls.append(index.size)
        return segment_escape._segment_escape_paths(segments, index, n_hat, **kwargs)

    tail_request = recorded_requests["tail"][-1]
    recovery_request = replace(
        tail_request,
        segments={**tail_request.segments, "_stream_escape_recovery": recovery},
    )
    before = dict(prism.calls)
    fallback = fused(lambda: cxr_only([recovery_request]))
    assert recovery_calls and prism.calls == before
    assert same_bits(fallback[0], expected["cxr.tail"][-1]), "recovery fallback changed bins"

    # A separate ordinary fixed-grid score runs before and after opting into
    # the experiment. The default path never submits the fused chain.
    default_output = cxr_only([tail_request])
    assert prism.calls == before
    assert same_bits(default_output[0], expected["cxr.tail"][-1])
    prism.check = True
    for name, (fn, convert) in arms.items():
        if name.startswith("fused.cxr"):
            assert same_bits(convert(fn()), expected[name]), name
    prism.check = False

profile = {name: cProfile.Profile() for name in arms} if args.mode == "cprofile" else {}
if args.mode == "device":
    cp.cuda.runtime.profilerStart()
trials = []
try:
    for i in range(12 if args.mode == "plain" else 2):
        names = tuple(arms)
        offset = i % len(names)
        names = names[offset:] + names[:offset]
        if i % 2:
            names = names[::-1]
        for name in names:
            fn, convert = arms[name]
            before = pool.used_bytes()
            peak = before
            allocation_calls = allocation_bytes = 0
            if args.mode == "memory":
                cp.cuda.set_allocator(measure_alloc)
            try:
                with phase("trial." + name):
                    output, elapsed = timed(
                        lambda name=name, fn=fn: profile[name].runcall(fn) if profile else fn()
                    )
            finally:
                if args.mode == "memory":
                    cp.cuda.set_allocator(pool.malloc)
            data = convert(output)
            if not same_bits(data, expected[name]):
                raise RuntimeError(f"changed spectrum in {name} replay")
            trials.append(
                dict(
                    arm=name,
                    wall_ns=elapsed,
                    digest=_digest(data),
                    peak_live_bytes=peak,
                    baseline_live_bytes=before,
                    reserved_bytes=pool.total_bytes(),
                    allocation_calls=allocation_calls,
                    allocation_bytes=allocation_bytes,
                )
            )
finally:
    if args.mode == "device":
        cp.cuda.runtime.profilerStop()
for name, prof in profile.items():
    prof.dump_stats(str(args.output.with_suffix("." + name + ".pstats")))
args.output.write_text(
    json.dumps(
        dict(
            histories=total,
            block=width,
            rows=int(ids.size),
            block_rows=[int(v) for v in np.diff(edges)],
            tail_rows=int(tail_parts[-1]["n_segments"]),
            first_ns=first,
            transport_precision=precision_from_env(),
            scoring_dtype=np.dtype(REAL).name,
            prism_calls=prism.calls,
            prism_first_ns=prism.first_ns,
            prism_fallbacks=prism.fallbacks,
            trials=trials,
        ),
        indent=2,
    )
    + "\n"
)
