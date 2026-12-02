"""Profile batched CXR line construction for earlier absorption rejection (#1569).

On one frozen production trajectory this reports, for incoherent CXR scoring:

* warm stage times (synchronized, so they measure shares, not overlap) of
  table setup, the Snell/coupling block (steps 1-4), amplitudes (step 5),
  escape weights (steps 6-7) and the line reduction;
* a census of the (row, reflection) pairs: in the grid (``keep`` after
  step 3), scored (``good`` after step 7), and below the transmission
  threshold. The threshold test uses the same ``T_abs >= threshold * f``
  rule as the late ``cxr_batched_keep``. ``T_abs`` does not depend on the
  amplitude, so the same test could run right after step 3. The census also
  counts rows whose every in-grid pair is rejected, which could be compacted
  away before amplitudes, and splits rejected pairs by resonance-energy band;
* matched warm totals for analog scoring, the existing late rejection and
  late rejection plus row compaction before amplitudes
  (``cxr._row_compaction``), with the compacted spectrum's difference from
  late rejection and its row census.

With --whole-case, also time the native joined case and two trial workflows
that retain the full native analog line pass and replay only final CXR scoring.
Separate passes measure CuPy pool peaks and isolated compaction indexing costs.

The stage wrappers synchronize the device, so their totals exceed an
unwrapped run. Use the matched totals for speed and the stages for shares.
"""

import argparse
import json
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from escape_pruning_profile_1568 import prepare

BANDS_EV = (0.0, 2e3, 5e3, 1e4, 2e4, 4e4, 1e5, 1e7)


def _sync(xp):
    if xp.__name__ == "cupy":
        xp.cuda.Device().synchronize()


@contextmanager
def _patched(module, name, wrapper):
    original = getattr(module, name)
    setattr(module, name, wrapper(original))
    try:
        yield
    finally:
        setattr(module, name, original)


def _timed(xp, totals, key):
    def wrap(function):
        def call(*args, **kwargs):
            _sync(xp)
            start = perf_counter()
            out = function(*args, **kwargs)
            _sync(xp)
            totals[key] = totals.get(key, 0.0) + perf_counter() - start
            return out

        return call

    return wrap


@contextmanager
def stage_timers(xp, totals):
    from pyrite.montecarlo.spectrum.cxr import _batched

    names = {
        "_batched_tables": "tables",
        "_batched_block": "snell_couplings",
        "_line_amplitudes": "amplitudes",
        "_escape_weights": "escape_weights",
        "_batched_incoherent_block": "incoherent_block",
    }
    with (
        _patched(_batched, "_batched_tables", _timed(xp, totals, names["_batched_tables"])),
        _patched(_batched, "_batched_block", _timed(xp, totals, names["_batched_block"])),
        _patched(_batched, "_line_amplitudes", _timed(xp, totals, names["_line_amplitudes"])),
        _patched(_batched, "_escape_weights", _timed(xp, totals, names["_escape_weights"])),
        _patched(
            _batched,
            "_batched_incoherent_block",
            _timed(xp, totals, names["_batched_incoherent_block"]),
        ),
        _patched(_batched._CxrBatch, "flush", _timed(xp, totals, "reduction_flush")),
    ):
        yield


def _census_row():
    return {
        "blocks": 0,
        "pairs": 0,
        "in_grid_pairs": 0,
        "scored_pairs": 0,
        "rejected_in_grid_pairs": 0,
        "rejected_scored_pairs": 0,
        "rows": 0,
        "rows_with_in_grid": 0,
        "rows_all_in_grid_rejected": 0,
        "rejected_scored_by_band": {},
        "scored_by_band": {},
    }


@contextmanager
def census(xp, threshold, out):
    from pyrite.montecarlo.spectrum.cxr import _batched

    def wrap(function):
        def call(st, blk, A2, WM, mu_tables=None, T_abs=None):
            result = function(st, blk, A2, WM, mu_tables, T_abs)
            T_abs, good = result[0], result[4]
            f = st.piece_fraction[blk.sb][:, None]
            t = T_abs.astype(xp.float64)
            valid = xp.isfinite(t) & (f > 0)
            # Same rule as _escape_pruning._line_keep, without its 1e-5 slack.
            reject = valid & (t < threshold * f)
            in_grid = blk.keep
            out["blocks"] += 1
            out["pairs"] += int(t.size)
            out["in_grid_pairs"] += int(xp.count_nonzero(in_grid))
            out["scored_pairs"] += int(xp.count_nonzero(good))
            out["rejected_in_grid_pairs"] += int(xp.count_nonzero(in_grid & reject))
            out["rejected_scored_pairs"] += int(xp.count_nonzero(good & reject))
            rows_in = xp.any(in_grid, axis=1)
            rows_survive = xp.any(in_grid & ~reject, axis=1)
            out["rows"] += int(t.shape[0])
            out["rows_with_in_grid"] += int(xp.count_nonzero(rows_in))
            out["rows_all_in_grid_rejected"] += int(xp.count_nonzero(rows_in & ~rows_survive))
            energy = blk.E_res.astype(xp.float64)
            for lo, hi in zip(BANDS_EV[:-1], BANDS_EV[1:], strict=True):
                band = (energy >= lo) & (energy < hi)
                key = f"{lo:g}-{hi:g} eV"
                for name, mask in (
                    ("scored_by_band", good & band),
                    ("rejected_scored_by_band", good & band & reject),
                ):
                    out[name][key] = out[name].get(key, 0) + int(xp.count_nonzero(mask))
            return result

        return call

    with _patched(_batched, "_escape_weights", wrap):
        yield


def _timed_score(xp, score, scope=None):
    _sync(xp)
    start = perf_counter()
    if scope is None:
        values = score()
    else:
        with scope():
            values = score()
    _sync(xp)
    return perf_counter() - start, values


def _whole_case(case, scope):
    """Time a joined run, with a second final line pass for the trial arms."""
    from pyrite.montecarlo.runner import case_driver, reflection_cutoff

    original = case_driver._line_phase
    selected_spectrum = reflection_cutoff._selected_spectrum

    def line_phase(case, emission, batch, grid, *args):
        selected = []

        def capture(part, evaluate, axis):
            selected.append(part)
            return selected_spectrum(part, evaluate, axis)

        # Native analog selection and certification precede the final replay.
        with patch.object(reflection_cutoff, "_selected_spectrum", capture):
            analog = original(case, emission, batch, grid, *args)
        if case.get("reflection_selection") is not None and len(selected) != 1:
            raise ValueError("whole-case trial requires separate final reflection scoring")

        def evaluate(part):
            replay = replace(batch, case=part, truncation_audit=None, table_cache={})
            return emission.cxr.evaluate(replay, "spec").values

        with scope():
            final = selected_spectrum(selected[0], evaluate, grid) if selected else evaluate(case)
        return (final, *analog[1:])

    context = patch.object(case_driver, "_line_phase", line_phase) if scope else nullcontext()
    with context:
        return case_driver.run_case(case, transport_core="per-electron")


def _pool_peak(xp, score, scope):
    """Count peak live and reserved CuPy pool bytes at allocation time."""
    pool = xp.get_default_memory_pool()
    _sync(xp)
    pool.free_all_blocks()
    baseline = pool.used_bytes()
    peak_used, peak_reserved = baseline, pool.total_bytes()

    def allocate(size):
        nonlocal peak_used, peak_reserved
        pointer = pool.malloc(size)
        peak_used = max(peak_used, pool.used_bytes())
        peak_reserved = max(peak_reserved, pool.total_bytes())
        return pointer

    with xp.cuda.using_allocator(allocate):
        _timed_score(xp, score, scope)
    return dict(baseline_live=baseline, peak_live=peak_used, peak_reserved=peak_reserved)


def _index_costs(xp, score, scope):
    from pyrite.montecarlo.spectrum.cxr import _row_compaction as compaction

    totals = {}

    def timed(name):
        def wrap(function):
            def call(*args):
                _sync(xp)
                start = perf_counter()
                result = function(*args)
                submitted = perf_counter()
                _sync(xp)
                end = perf_counter()
                row = totals.setdefault(name, dict(calls=0, call_seconds=0.0, drain_seconds=0.0))
                row["calls"] += 1
                row["call_seconds"] += submitted - start
                row["drain_seconds"] += end - submitted
                return result

            return call

        return wrap

    with ExitStack() as stack:
        for name in ("_surviving_rows", "_gather_rows", "_to_cpu"):
            stack.enter_context(_patched(compaction, name, timed(name)))
        _timed_score(xp, score, scope)
    return totals


def _whole_case_trials(xp, fixture, score, late, compacted, reps):
    arms = {"analog": None, "late_rejection": late, "row_compaction": compacted}
    whole = {name: partial(_whole_case, fixture["case"], scope) for name, scope in arms.items()}
    host = xp.asnumpy if xp.__name__ == "cupy" else np.asarray
    warm = {name: _timed_score(xp, run)[1] for name, run in whole.items()}
    for out in warm.values():
        if out["n_segments"] != fixture["metadata"]["rows"]:
            raise ValueError("whole-case trajectory row count differs from frozen score")
        for key in ("E_grid", "E_grid_brem"):
            np.testing.assert_array_equal(host(out[key]), host(warm["analog"][key]))
    reference = host(warm["late_rejection"]["spec"])
    peak = max(float(np.max(np.abs(reference))), np.finfo(float).tiny)
    delta = float(np.max(np.abs(host(warm["row_compaction"]["spec"]) - reference)) / peak)
    del warm
    seconds = {name: [] for name in arms}
    for rep in range(reps):
        order = list(whole)
        for name in order if rep % 2 == 0 else order[::-1]:
            seconds[name].append(_timed_score(xp, whole[name])[0])
    result = {
        "whole_case_seconds": seconds,
        "whole_compact_vs_late_over_peak": delta,
        "whole_case_trial": "native analog case with an additional final CXR replay",
    }
    if xp.__name__ == "cupy":
        result["frozen_score_pool_bytes"] = {
            name: _pool_peak(xp, score, scope) for name, scope in arms.items()
        }
        result["whole_case_pool_bytes"] = {
            name: _pool_peak(xp, run, None) for name, run in whole.items()
        }
        result["compaction_index_seconds"] = [
            _index_costs(xp, score, compacted) for _ in range(reps)
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("energy", type=float, help="incident energy in keV")
    parser.add_argument("thickness", type=float, help="target thickness in angstrom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument("--primaries", type=int, default=32)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--inelastic-model", choices=("shell-soft-hard", "continuous"), default="shell-soft-hard"
    )
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--whole-case", action="store_true", help="also time joined runs")
    parser.add_argument("--threshold", type=float, default=1e-8)
    args = parser.parse_args()
    if min(args.reps, args.primaries) < 1:
        parser.error("reps and primaries must be positive")
    args.route, args.adaptive = "cxr-incoherent", None
    args.photon_block = args.characteristic_group = None
    from pyrite._backend import xp
    from pyrite.montecarlo.spectrum._escape_pruning import escape_pruning_override

    fixture = prepare(args)

    def score():
        return fixture["score"](audit_lines=False)

    # Preserve the case's unpruned audit, when configured, in a separate pass.
    audit_pass_seconds, _ = _timed_score(xp, fixture["score"])

    report = {
        "issue": 1569,
        "metadata": fixture["metadata"],
        "threshold": args.threshold,
        "analog_score_with_case_audit_seconds": audit_pass_seconds,
        "note": "stage seconds are synchronized per call; compare shares, not totals",
    }

    def late():
        return escape_pruning_override(args.threshold, route="cxr-incoherent")

    @contextmanager
    def compacted():
        from pyrite.montecarlo.spectrum.cxr._row_compaction import row_compaction_override

        with late(), row_compaction_override():
            yield

    reference = np.asarray(xp.asnumpy(score()) if xp.__name__ == "cupy" else score())
    from pyrite.montecarlo.spectrum.cxr._row_compaction import STATS

    _, late_values = _timed_score(xp, score, late)  # warm every arm
    stats_before = dict(STATS)
    _, compact_values = _timed_score(xp, score, compacted)
    host = xp.asnumpy if xp.__name__ == "cupy" else np.asarray
    _, late_again = _timed_score(xp, score, late)
    report["compaction_rows"] = {k: STATS[k] - stats_before[k] for k in STATS}
    late_host, peak = host(late_values), float(np.max(np.abs(host(late_values)))) or 1.0
    report["compaction_bit_identical_to_late"] = bool(
        np.array_equal(host(compact_values), late_host)
    )
    # GPU atomic line reductions are not run-to-run deterministic: compare against
    # the late arm's own repeat, peak-normalized.
    report["late_repeat_bit_identical"] = bool(np.array_equal(host(late_again), late_host))
    report["late_repeat_max_abs_over_peak"] = float(
        np.max(np.abs(host(late_again) - late_host)) / peak
    )
    report["compaction_max_abs_over_peak"] = float(
        np.max(np.abs(host(compact_values) - late_host)) / peak
    )
    analog, pruned, compact = [], [], []
    for rep in range(args.reps):
        arms = [("analog", None, analog), ("late", late, pruned), ("compact", compacted, compact)]
        for _name, scope, sink in arms if rep % 2 == 0 else arms[::-1]:
            sink.append(_timed_score(xp, score, scope)[0])
    report["matched_seconds"] = {
        "analog": analog,
        "late_rejection": pruned,
        "row_compaction": compact,
    }
    report["late_speedup"] = float(np.median(analog) / np.median(pruned))
    report["compaction_speedup"] = float(np.median(analog) / np.median(compact))
    report["compaction_over_late"] = float(np.median(pruned) / np.median(compact))

    if args.whole_case:
        report.update(_whole_case_trials(xp, fixture, score, late, compacted, args.reps))

    stages = []
    for _ in range(args.reps):
        totals = {}
        with stage_timers(xp, totals):
            totals["total"] = _timed_score(xp, score)[0]
        stages.append(totals)
    report["stage_seconds"] = stages
    median = {key: float(np.median([row.get(key, 0.0) for row in stages])) for key in stages[0]}
    report["stage_share_of_total"] = {
        key: value / median["total"] for key, value in median.items() if key != "total"
    }

    counts = _census_row()
    with census(xp, args.threshold, counts):
        values = score()
    candidate = np.asarray(xp.asnumpy(values) if xp.__name__ == "cupy" else values)
    if not np.array_equal(candidate, reference):
        counts["warning"] = "census pass changed the spectrum"
    report["census"] = counts
    in_grid = max(counts["in_grid_pairs"], 1)
    report["census_fractions"] = {
        "rejected_of_in_grid_pairs": counts["rejected_in_grid_pairs"] / in_grid,
        "rejected_of_scored_pairs": counts["rejected_scored_pairs"]
        / max(counts["scored_pairs"], 1),
        "rows_all_rejected_of_rows_with_in_grid": counts["rows_all_in_grid_rejected"]
        / max(counts["rows_with_in_grid"], 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))
    keys = ("late_speedup", "compaction_speedup", "compaction_over_late", "census_fractions")
    print(json.dumps({k: report[k] for k in keys}, indent=2))
    print(json.dumps(report["stage_share_of_total"], indent=2))


if __name__ == "__main__":
    main()
