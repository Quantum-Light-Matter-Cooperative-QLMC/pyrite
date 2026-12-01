"""Matched frozen-input scoring sweeps for #1567/#1568 (GPU or CPU).

Usage: python checks/score_qualification_1567_1568.py band fixture.py out.json
       python checks/score_qualification_1567_1568.py escape fixture.py out.json

The fixture module exports prepare(), called exactly once. For band mode it
returns a dict with score (zero-argument callable returning the complete
per-primary band vector), metadata (JSON-serializable frozen input identity),
and optionally synchronize (zero-argument device fence), memory (snapshot
callback), diagnostics (OOM/retry/fallback snapshot callback), pool_bytes
(zero-argument device-pool used bytes, sampled at every band launch) and
pool_limit (context manager factory capping the device pool at its byte
argument, for --oom-rows).
For escape mode it additionally supplies energy_eV, weights (integration
weights of the *actual* quadrature), route, affine_escape=True and optional
bands (mapping name -> [lo, hi] in eV) or band_weights (name -> quadrature vector). score must call only final additive
scoring, never a full case, monitor, grid certification or selection.
Each call must allocate/reset its output and reuse identical frozen inputs.
No fixture may return the same mutable accumulator without resetting it.

This is a qualification harness, not a production policy or accuracy gate.
Use a bounded allocation; an OOM aborts the arm and records the failure.
No guessed peak GPU memory: snapshots are explicitly labeled as such.
"""

import argparse
import json
import runpy
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

ROW_LIMITS = (32768, 65536, 131072, 262144, 524288, 1048576)


def adaptive_case(case, spec, max_histories):
    """Return ``case`` with adaptive stopping, or unchanged when ``spec`` is None.

    ``spec`` holds :class:`~pyrite._precision.Precision` keyword arguments
    (public ``*_histories`` names) as JSON text or a JSON file path; an
    omitted ``max_histories`` is the case population.
    Transport then stops at the policy's realized population and frozen
    replays score exactly those trajectories. Its monitors run before any
    scoring scope here, so pruning trials never reach them.
    """
    if spec is None:
        return case
    from pyrite._precision import Precision

    text = spec if spec.lstrip().startswith("{") else Path(spec).read_text()
    values = json.loads(text)
    if not isinstance(values, dict):
        raise ValueError("adaptive policy must be a JSON object")
    values = {key: tuple(v) if isinstance(v, list) else v for key, v in values.items()}
    policy = Precision(**{"max_histories": int(max_histories), **values})
    return {
        **case,
        "adaptive_precision": policy.to_dict(),
        "Ne": policy.max_histories,
        "Ne_brem": policy.brem_max_histories or policy.max_histories,
    }


def realized_transport(transport):
    """Adaptive statistics of a retained transport; refuse the streamed route."""
    from pyrite.montecarlo.runner.adaptive import STREAMED_ROUTE_KEY

    if STREAMED_ROUTE_KEY in transport:
        raise RuntimeError(
            "adaptive stopping selected streamed transport; frozen replay needs "
            "retained trajectories (lower max_histories or use a smaller case)"
        )
    return transport.get("adaptive_sampling")


def vector(values):
    from pyrite._backend import _to_cpu

    result = np.array(_to_cpu(values), dtype=np.float64, copy=True)
    if result.ndim != 1 or not result.size or not np.all(np.isfinite(result)):
        raise ValueError("score must return a finite nonempty vector")
    return result


def errors(reference, candidate):
    if reference.shape != candidate.shape:
        raise ValueError("score vector changed shape")
    delta = np.abs(candidate - reference)
    peak = float(np.max(np.abs(reference)))
    scale = float(np.sum(np.abs(reference)))
    result = {
        "max_abs": float(delta.max()),
        "peak_normalized_abs": float(delta.max() / peak) if peak else None,
        "relative_l1": float(delta.sum() / scale) if scale else None,
    }
    for floor in (1e-3, 1e-6, 1e-9):
        mask = (np.abs(reference) >= peak * floor) & (reference != 0)
        result[f"max_relative_above_{floor:g}_peak"] = (
            float(np.max(delta[mask] / np.abs(reference[mask]))) if mask.any() else None
        )
    return result


def moments(scores):
    if scores.size < 2:
        return {"rse": None, "ess": None}
    total = float(scores.sum())
    squares = float(scores @ scores)
    return {
        "rse": float(scores.std(ddof=1) / np.sqrt(scores.size) / abs(scores.mean()))
        if total
        else None,
        "ess": total * total / squares if squares else None,
    }


def spectrum_errors(reference, candidate, energy, weights, bands, band_weights):
    if energy.shape != reference.shape or weights.shape != reference.shape:
        raise ValueError("grid and quadrature weights must match scores")
    result = errors(reference, candidate)
    result["integrated"] = {
        "reference": float(reference @ weights),
        "candidate": float(candidate @ weights),
    }
    result["peak"] = {
        "reference_eV": float(energy[reference.argmax()]),
        "candidate_eV": float(energy[candidate.argmax()]),
        "reference_height": float(reference.max()),
        "candidate_height": float(candidate.max()),
    }
    result["bands"] = {}
    for name, (lo, hi) in bands.items():
        mask = (energy >= lo) & (energy < hi)
        result["bands"][name] = {
            "reference": float(reference[mask] @ weights[mask]),
            "candidate": float(candidate[mask] @ weights[mask]),
        }
    for name, quadrature in band_weights.items():
        q = np.asarray(quadrature)
        if q.shape != reference.shape:
            raise ValueError("band quadrature weights must match scores")
        result["bands"][name] = {
            "reference": float(reference @ q),
            "candidate": float(candidate @ q),
        }
    return result


def score_once(fixture, scope):
    sync = fixture.get("synchronize", lambda: None)
    memory = fixture.get("memory", lambda: None)
    diagnostics = fixture.get("diagnostics", lambda: None)
    sync()
    before = memory()
    diagnostic_before = diagnostics()
    with scope as audit:
        start = perf_counter()
        values = fixture["score"]()
        sync()
        seconds = perf_counter() - start
        after = memory()
        diagnostic_after = diagnostics()
        values = vector(values)
    return values, {
        "seconds": seconds,
        "memory_before": before,
        "memory_after": after,
        "diagnostics_before": diagnostic_before,
        "diagnostics_after": diagnostic_after,
        "audit": audit,
    }


def band_scope(rows, fused, pool_bytes=None):
    from pyrite.montecarlo.spectrum._brem_angular_gather import angular_gather_override
    from pyrite.montecarlo.spectrum._brem_band_batch import band_batch_override

    @contextmanager
    def scope():
        with ExitStack() as stack:
            batch = stack.enter_context(band_batch_override(rows, pool_bytes=pool_bytes))
            gather = stack.enter_context(angular_gather_override() if fused else nullcontext())
            yield {"batch": batch, "gather": gather}

    return scope()


def stopping_policies(spec, histories):
    """Brem-only :class:`~pyrite._precision.Precision` list from JSON keyword text.

    ``spec`` is one JSON object of Precision keywords or a list of them; a
    list sweeps targets so some policies stop inside the population.
    """
    from pyrite._precision import Precision

    items = _stopping_items(spec)
    defaults = {"target_rse": 0.1, "observables": ("brem",), "max_histories": int(histories)}
    return [Precision(**{**defaults, **_keywords(item)}) for item in items]


def _stopping_items(spec):
    """Parsed ``--stopping`` objects; raises on malformed JSON or shape."""
    values = json.loads(spec)
    items = values if isinstance(values, list) else [values]
    if not items or not all(isinstance(item, dict) for item in items):
        raise ValueError("stopping policy must be a JSON object or a list of objects")
    return items


def _finite(value):
    """JSON-safe, NaN-aware copy: non-finite floats become their text form."""
    if isinstance(value, float) and not np.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _keywords(item):
    return {key: tuple(v) if isinstance(v, list) else v for key, v in item.items()}


def stopping_equivalence(reference, candidate, policy):
    """Apply the adaptive stopping rule to both frozen per-primary vectors.

    The monitor's brem observable is exactly this per-primary band vector, so
    its decisions are a function of the vector and the policy alone. The
    frozen vectors share one normalization; RSE is scale-free, so decisions
    match those of block-normalized monitor input.
    """
    from pyrite.montecarlo.runner.adaptive import run_stopping_rule, without_wall_clock

    records = []
    for values in (reference, candidate):

        def measure(start, stop, _block, values=values):
            return {"brem": values[start:stop]}

        records.append(without_wall_clock(run_stopping_rule(policy, measure)))
    ref, cand = (_finite(record) for record in records)
    decisions = ("realized_electrons", "stop_reason", "checks", "pilot")
    worst = 0.0
    for key, value in ref["statistics"]["brem"].items():
        other = cand["statistics"]["brem"][key]
        if isinstance(value, float) and isinstance(other, float) and np.isfinite(value):
            worst = max(worst, abs(other - value) / max(abs(value), np.finfo(float).tiny))
    return {
        "target_rse": policy.target_rse,
        "identical_decisions": all(ref[key] == cand[key] for key in decisions),
        "reference": {key: ref[key] for key in decisions},
        "candidate": {key: cand[key] for key in decisions},
        "reference_relative_se": ref["statistics"]["brem"]["relative_se"],
        "statistics_identical": ref["statistics"] == cand["statistics"],
        "max_statistic_relative_difference": worst,
    }


OOM_CAP_FRACTIONS = (0.96, 0.5, 0.25, 0.1)


def capped_score(fixture, rows, limit, reference_values):
    """Score the ``rows`` arm under a pool cap, counting OOMs caught inside.

    Every runner retry path classifies errors through ``runner._is_gpu_oom``;
    wrapping it counts device OOMs that the scoring path recovered from.
    """
    from unittest.mock import patch

    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum._brem_band_batch import DEFAULT_BAND_ROWS, band_batch_rows

    classify = runner._is_gpu_oom
    caught = []

    def counted(error):
        oom = classify(error)
        caught.append(bool(oom))
        return oom

    result = {"rows": rows, "limit_bytes": int(limit)}
    try:
        with patch.object(runner, "_is_gpu_oom", counted), fixture["pool_limit"](limit):
            values, stats = score_once(fixture, band_scope(rows, False, fixture["pool_bytes"]))
        result.update(completed=True, batch=stats["audit"]["batch"])
        result["errors"] = errors(reference_values, values)
    except Exception as exc:
        result.update(completed=False, error=repr(exc), retry_route_recognizes=bool(classify(exc)))
    result["ooms_recovered_inside"] = sum(caught)
    result["override_unwound"] = band_batch_rows() == DEFAULT_BAND_ROWS
    return result


def oom_probe(fixture, rows, reference_values, reference_peak):
    """Bounded failure of the ``rows`` and default arms under shrinking pool caps.

    An uncapped ``rows`` run gives that arm's sampled launch peak; each cap is
    a fraction of it (``OOM_CAP_FRACTIONS``), applied after the pool's cached
    blocks are dropped. For each cap and arm the record says whether scoring
    completed (then how many device OOMs were recovered inside and how far the
    vector is from the uncapped default reference: atomics make repeats differ
    only by reduction-order round-off) or failed with an allocator OOM that the
    runner's retry route recognizes, and that the override unwound.
    """
    from pyrite.montecarlo.spectrum._brem_band_batch import DEFAULT_BAND_ROWS

    _, uncapped = score_once(fixture, band_scope(rows, False, fixture["pool_bytes"]))
    peak = uncapped["audit"]["batch"]["peak_pool_bytes"]
    return {
        "rows": rows,
        "default_peak_bytes": reference_peak,
        "candidate_peak_bytes": peak,
        "caps": [
            capped_score(fixture, arm, fraction * peak, reference_values)
            | {"fraction_of_candidate_peak": fraction}
            for fraction in OOM_CAP_FRACTIONS
            for arm in (rows, DEFAULT_BAND_ROWS)
        ],
    }


def escape_scope(fixture, policy):
    from dataclasses import asdict

    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe
    from pyrite.montecarlo.spectrum._escape_pruning_policy import qualification_scope

    @contextmanager
    def scope():
        audit = {}
        with (
            fp64_fused_observe() as dispatch,
            qualification_scope(
                policy,
                route=fixture["route"],
                purpose="final-spectrum",
                affine_escape=fixture["affine_escape"],
            ) as state,
        ):
            yield audit
            if state is not None:
                audit.update(asdict(state))
            if fixture["route"] == "bremslib":
                audit["fp64_dispatch"] = dispatch

    return scope()


def compare(mode, fixture, reference, candidate):
    if mode == "band":
        return {
            **errors(reference, candidate),
            "reference_moments": moments(reference),
            "candidate_moments": moments(candidate),
        }
    return spectrum_errors(
        reference,
        candidate,
        np.asarray(fixture["energy_eV"]),
        np.asarray(fixture["weights"]),
        fixture.get("bands", {}),
        fixture.get("band_weights", {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("band", "escape"))
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=1e-8)
    parser.add_argument("--stopping", help="band: Precision keywords (JSON) for stopping checks")
    parser.add_argument("--oom-rows", type=int, help="band: force an OOM at this row cap")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    fixture = runpy.run_path(str(args.fixture))["prepare"]()
    run_sweep(
        args.mode,
        fixture,
        args.output,
        reps=args.reps,
        threshold=args.threshold,
        stopping=args.stopping,
        oom_rows=args.oom_rows,
    )


def run_sweep(
    mode, fixture, output, *, reps=3, threshold=1e-8, policy=None, stopping=None, oom_rows=None
):
    report = {"mode": mode, "metadata": fixture["metadata"], "arms": []}
    stopping_rule = None
    if oom_rows is not None and oom_rows < 1:
        raise ValueError("--oom-rows must be positive")
    if stopping is not None:
        _stopping_items(stopping)
    if mode == "band":
        pool_bytes = fixture.get("pool_bytes")
        reference_scope = partial(band_scope, 65536, False, pool_bytes)
        arms = [
            (
                f"{rows}-{'fused' if fused else 'array'}",
                partial(band_scope, rows, fused, pool_bytes),
            )
            for rows in ROW_LIMITS
            for fused in (False, True)
        ]
        if oom_rows is not None and not {"pool_bytes", "pool_limit"} <= set(fixture):
            raise ValueError("--oom-rows needs fixture pool_bytes and pool_limit")
    elif stopping is not None or oom_rows is not None:
        raise ValueError("--stopping and --oom-rows apply to band mode only")
    else:
        from pyrite.montecarlo.spectrum._escape_pruning_policy import EscapePruningPolicy

        policy = policy if policy is not None else EscapePruningPolicy(threshold)
        report["policy"] = policy.to_dict()
        reference_scope = partial(escape_scope, fixture, None)
        arms = [("pruned", partial(escape_scope, fixture, policy))]
        if policy.admission:
            from dataclasses import replace

            raw = replace(policy, admission=False)
            arms = [
                ("pruned", partial(escape_scope, fixture, raw)),
                ("admitted", partial(escape_scope, fixture, policy)),
            ]
    # Warm each arm and interleave matched references. Reverse order on odd
    # repeats to expose thermal/allocator drift. Persist each completed pair.
    warm, warm_stats = score_once(fixture, reference_scope())
    if stopping is not None:
        stopping_rule = stopping_policies(stopping, warm.size)
        report["stopping_policies"] = [rule.to_dict() for rule in stopping_rule]
    for name, scope in arms:
        try:
            score_once(fixture, scope())
            for rep in range(reps):
                order = (("reference", reference_scope), ("candidate", scope))
                if rep % 2:
                    order = order[::-1]
                scores = {label: score_once(fixture, create()) for label, create in order}
                reference, reference_stats = scores["reference"]
                candidate, candidate_stats = scores["candidate"]
                report["arms"].append(
                    {
                        "name": name,
                        "rep": rep,
                        "reference": reference_stats,
                        "candidate": candidate_stats,
                        "errors": compare(mode, fixture, reference, candidate),
                        **(
                            {}
                            if stopping_rule is None
                            else {
                                "stopping": [
                                    stopping_equivalence(reference, candidate, rule)
                                    for rule in stopping_rule
                                ]
                            }
                        ),
                    }
                )
                output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        except Exception as exc:
            report["arms"].append({"name": name, "error": repr(exc)})
            output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            raise
    if oom_rows is not None:
        peak = warm_stats["audit"]["batch"]["peak_pool_bytes"]
        report["oom_probe"] = oom_probe(fixture, oom_rows, warm, peak)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
