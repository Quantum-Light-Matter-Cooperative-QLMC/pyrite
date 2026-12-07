"""Measure FP64 continuum allocations and time on one frozen trajectory (#1577).

Run in a pinned CUDA or ROCm allocation with PYRITE_FP64=1 and the
deployment's catalog exports. Each score command is one independent arm.
Save JSON and NumPy vectors in ~/dev/pyrite-benches/issue-1577.

    python checks/continuum_device_memory_1577.py freeze tungsten rows.h5
    python checks/continuum_device_memory_1577.py score rows.h5 fused fused.json
    python checks/continuum_device_memory_1577.py score rows.h5 portable portable.json

Use --nodes to select a fixed prefix of the native photon axis, --photon-block
to score it in contiguous blocks, and --stream-rows to stream whole histories.
Use --band for a per-history integral over the selected photon grid. Use
the auto route to observe the vendor's dispatch decisions without forcing fusion.
"""

import argparse
import importlib
import json
import os
import runpy
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import fields, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).parent


def freeze(args):
    from pyrite.energy_grid.bandwidth_check import build_case
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.trajectories import write_trajectory_artifact

    case = build_case(
        args.material,
        args.energy,
        dict(
            thickness_ang=args.thickness,
            n_electrons=args.primaries,
            tilt_deg=10.0,
            tilt_azim_deg=100.0,
        ),
        seed=args.seed,
        resolution="local",
        inelastic_model="shell-soft-hard",
    )
    tp = runner._transport_case(case, transport_core="per-electron")
    write_trajectory_artifact(
        args.output, tp.pop("segs"), case=case, spectrum_inputs=tp, storage_policy="throughput"
    )


def replay(args):
    from pyrite._backend import _to_cpu
    from pyrite.montecarlo.runner.adaptive import band_weights
    from pyrite.montecarlo.runner.artifacts import _checked_case_and_inputs
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
    from pyrite.montecarlo.runner.streamed_recovery import stage_continuum_rows
    from pyrite.montecarlo.trajectories import iter_electron_row_blocks, read_trajectory_artifact

    artifact = read_trajectory_artifact(args.artifact, load_transport=not args.stream_rows)
    case, inputs = _checked_case_and_inputs(artifact, None)
    if case["bremsstrahlung_model"] != "bremslib":
        raise ValueError("requires a frozen BremsLib case")
    # Replay the same rows with the production no-CXR emission option, which
    # also disables subtraction of the reflection-dependent lattice share.
    case = dict(case, cxr_source="none", reflection_selection=None)
    grid = np.asarray(inputs["E_brem"])[: args.nodes]
    weights = band_weights(grid, grid[0], grid[-1]) if args.band else None
    ne = int(inputs["Ne_brem"])
    batch = EmissionBatch(
        {}, grid, case, inputs["n_hat"], case.get("abs_layers"), inputs.get("groove"),
        electron_limit=ne, electron_band_weights=weights,
    )  # fmt: skip
    emission = select_emission(case).continuum

    def score(span):
        blocks = (
            iter_electron_row_blocks(args.artifact, args.stream_rows)
            if args.stream_rows
            else (artifact.transport,)
        )
        total = np.zeros(ne if args.band else grid.size, dtype=np.float64)
        for block in blocks:
            with span("stage_continuum_rows"):
                staged = stage_continuum_rows(block, ne)
            try:
                with span("continuum"):
                    total += _to_cpu(
                        emission.evaluate(replace(batch, segments=staged), "brem_wide").values
                    )
            finally:
                del staged
        return total

    return score, {
        "rows": int(artifact.attrs["segment_count"]),
        "primaries": ne,
        "nodes": grid.size,
    }


def retry_replay(args):
    """Exercise the production whole-spectrum transaction on the frozen rows."""
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.artifacts import _checked_case_and_inputs
    from pyrite.montecarlo.runner.recovery import _spectrum_case_retry
    from pyrite.montecarlo.trajectories import read_trajectory_artifact

    artifact = read_trajectory_artifact(args.artifact)
    case, inputs = _checked_case_and_inputs(artifact, None)
    case = dict(case, cxr_source="none", reflection_selection=None)

    def score(span):
        with span("spectrum_retry"):
            result = _spectrum_case_retry(
                case, dict(inputs, segs=runner._segments_on_device(artifact.transport))
            )
        return result["brem_wide"], {
            key: result[key]
            for key in ("_recovery_events", "_attempted_brem_chunk", "_effective_brem_chunk")
        }

    return score, {
        "rows": int(artifact.attrs["segment_count"]),
        "primaries": int(inputs["Ne_brem"]),
        "nodes": len(inputs["E_brem"]),
    }


def scope(args, stack):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe, fp64_fused_trial

    stack.enter_context(
        patch.dict(
            os.environ, {"PYRITE_BREM_FP64_FUSED": "fp64" if args.route == "fused" else args.route}
        )
    )
    if args.photon_block:
        stack.enter_context(
            patch.object(
                runner, "_brem_photon_block", lambda nodes, *_a, **_k: min(nodes, args.photon_block)
            )
        )
    if args.route == "fused":
        return stack.enter_context(
            fp64_fused_trial(min_cells=0, row_tile=args.row_tile, node_split=args.node_split)
        )
    return stack.enter_context(fp64_fused_observe())


def instrument(cp, trace, stack):
    from pyrite.montecarlo.spectrum import brem_bremslib

    for name in ("brem_bremslib", "_brem_fp64_fused", "_brem_cuda_p0"):
        mod = importlib.import_module(f"pyrite.montecarlo.spectrum.{name}")
        stack.enter_context(patch.object(mod, "phase", trace.span))
    original = brem_bremslib.stage_bremslib_table
    payload = {"calls": 0, "max_table_bytes": 0}

    def stage(*args, **kwargs):
        table = original(*args, **kwargs)
        size = sum(
            value.nbytes
            for field in fields(table)
            if isinstance(value := getattr(table, field.name), cp.ndarray)
        )
        payload["calls"] += 1
        payload["max_table_bytes"] = max(payload["max_table_bytes"], size)
        return table

    stack.enter_context(patch.object(brem_bremslib, "stage_bremslib_table", stage))
    stack.enter_context(trace.track())
    return payload


@contextmanager
def oom_after_first_block(cp, pool_limit):
    """Cause one allocator OOM after one committed block and one fused tile."""
    from pyrite.montecarlo.runner import electron_blocks
    from pyrite.montecarlo.spectrum import _brem_fp64_fused

    pool = cp.get_default_memory_pool()
    original_blocks = electron_blocks.iter_electron_blocks
    original_launch = _brem_fp64_fused._launch_tile
    audit = {"block_counts": [], "block_index": 0, "request_bytes": None}

    def blocks(segments, count):
        audit["block_counts"].append(count)
        for index, block in enumerate(original_blocks(segments, count), start=1):
            audit["block_index"] = index
            yield block

    def launch(*args, **kwargs):
        original_launch(*args, **kwargs)
        if audit["block_index"] == 2 and audit["request_bytes"] is None:
            # Free cached blocks so the request needs a reservation, while
            # leaving every live allocation from the completed tile intact.
            pool.free_all_blocks()
            request = pool.total_bytes() - pool.used_bytes() + (1 << 20)
            audit["request_bytes"] = int(request)
            with pool_limit(cp, pool.used_bytes() + 512):
                cp.empty(request, dtype=cp.uint8)
            raise RuntimeError("expected the deliberately capped request to fail")

    with (
        patch.object(electron_blocks, "electron_block_count", return_value=2),
        patch.object(electron_blocks, "iter_electron_blocks", blocks),
        patch.object(_brem_fp64_fused, "_launch_tile", launch),
    ):
        yield audit


def audit_scalars(audit):
    return {
        k: dict(v) if isinstance(v, dict) else v
        for k, v in audit.items()
        if isinstance(v, (dict, int, str, float, bool, type(None)))
    }


def measure(args, score, record, cp):
    device = cp.cuda.Device()
    pool = cp.get_default_memory_pool()
    helper = runpy.run_path(str(HERE / "characteristic_device_memory_1455.py"))
    for _ in range(0 if args.pool_limit_mib or args.oom_after_first_block else args.reps):
        with ExitStack() as stack:
            audit = scope(args, stack)
            start = perf_counter()
            score(lambda name: nullcontext())
            device.synchronize()
            record["untraced_seconds"].append(perf_counter() - start)
        record["dispatch"] = audit_scalars(audit)

    # Empty the reserved free blocks after warm-up. Retained device payload is
    # still live and is visible independently in the entry snapshot.
    pool.free_all_blocks()
    trace = helper["AllocationPeak"](cp)
    memory = record["memory"] = {
        "entry": trace.snapshot(),
        "spans": trace.spans,
        "allocation_failures": trace.failures,
        "device_at_reservation_high_water": trace.device_high_water,
    }
    limit = args.pool_limit_mib
    pool_cap = runpy.run_path(str(HERE / "brem_band_profile_1567.py"))["pool_limit"]
    try:
        with ExitStack() as stack:
            audit = scope(args, stack)
            if limit:
                stack.enter_context(pool_cap(cp, limit << 20))
            memory["table_payload"] = instrument(cp, trace, stack)
            if args.band:
                from pyrite.montecarlo.spectrum._brem_band_batch import (
                    DEFAULT_BAND_ROWS,
                    band_batch_override,
                )

                record["band_launch_samples"] = stack.enter_context(
                    band_batch_override(DEFAULT_BAND_ROWS, pool_bytes=pool.used_bytes)
                )
            if args.oom_after_first_block:
                record["injected_oom"] = stack.enter_context(oom_after_first_block(cp, pool_cap))
            with trace.span("scoring"):
                start = perf_counter()
                values = score(trace.span)
                device.synchronize()
                record["traced_seconds"] = perf_counter() - start
        record["dispatch"] = audit_scalars(audit)
        if args.oom_after_first_block:
            probe = record["injected_oom"]
            if probe["block_counts"] != [2, 4] or len(trace.failures) != 1:
                raise RuntimeError("the allocator OOM did not restart the reduction at four blocks")
        if args.route == "fused" and not audit["launches"]:
            raise RuntimeError("forced fused route never launched")
    finally:
        memory["exit"] = trace.snapshot()
    return values


def run(args):
    from pyrite._backend import REAL, xp
    from pyrite._util.hashing import file_sha256
    from pyrite.validation.check_records import current_revision

    if xp.__name__ != "cupy" or np.dtype(REAL) != np.float64:
        raise ValueError("requires a CuPy FP64 backend")
    if xp.get_default_memory_pool().used_bytes():
        raise RuntimeError("start scoring in a fresh process with an empty CuPy pool")
    record = {
        # The pinned launcher verifies and exports its manifest revision.
        # Git discovery from a deployment can see the enclosing checkout.
        "revision": os.environ.get("CODE_SHA") or current_revision(),
        "artifact_sha256": file_sha256(args.artifact),
        "backend": "rocm" if xp.cuda.runtime.is_hip else "cuda",
        "cupy": xp.__version__,
        "settings": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "action"
        },
        "cxr_source": "none",
        "untraced_seconds": [],
        "status": "failed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        score, record["workload"] = (retry_replay if args.retry_spectrum else replay)(args)
        values = measure(args, score, record, xp)
        if args.retry_spectrum:
            values, record["recovery"] = values
        np.save(args.output.with_suffix(".npy"), values)
        record["status"] = "complete"
    except Exception as error:
        record["error"] = repr(error)
        if hasattr(error, "_pyrite_recovery"):
            record["recovery"] = error._pyrite_recovery
        raise
    finally:
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    capture = actions.add_parser("freeze")
    capture.add_argument("material")
    capture.add_argument("output", type=Path)
    capture.add_argument("--energy", type=float, default=1000)
    capture.add_argument("--thickness", type=float, default=1e7)
    capture.add_argument("--primaries", type=int, default=32)
    capture.add_argument("--seed", type=int, default=11)
    capture.set_defaults(action=freeze)
    scorer = actions.add_parser("score")
    scorer.add_argument("artifact", type=Path)
    scorer.add_argument("route", choices=("portable", "fused", "auto"))
    scorer.add_argument("output", type=Path)
    scorer.add_argument("--row-tile", type=int, default=65536)
    scorer.add_argument("--node-split", type=int, default=4)
    scorer.add_argument("--nodes", type=int)
    scorer.add_argument("--photon-block", type=int)
    scorer.add_argument("--stream-rows", type=int)
    scorer.add_argument("--band", action="store_true")
    scorer.add_argument("--pool-limit-mib", type=int)
    scorer.add_argument("--reps", type=int, default=3)
    scorer.add_argument("--retry-spectrum", action="store_true")
    scorer.add_argument("--oom-after-first-block", action="store_true")
    scorer.set_defaults(action=run)
    args = parser.parse_args()
    for name in (
        "primaries",
        "row_tile",
        "node_split",
        "nodes",
        "photon_block",
        "stream_rows",
        "reps",
    ):
        value = getattr(args, name, None)
        if value is not None and value < (2 if name == "nodes" else 1):
            parser.error(f"invalid {name}: {value}")
    if getattr(args, "retry_spectrum", False) and (args.stream_rows or args.nodes or args.band):
        parser.error("--retry-spectrum requires a retained full-grid spectrum")
    if getattr(args, "oom_after_first_block", False) and (
        args.route != "fused" or args.retry_spectrum or args.stream_rows or args.pool_limit_mib
    ):
        parser.error("--oom-after-first-block requires retained fused continuum scoring")
    args.action(args)


if __name__ == "__main__":
    main()
