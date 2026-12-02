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
  (``cxr._row_compaction``), with the compacted spectrum's bit identity to
  late rejection and its row census.

The stage wrappers synchronize the device, so their totals exceed an
unwrapped run. Use the matched totals for speed and the stages for shares.
"""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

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
