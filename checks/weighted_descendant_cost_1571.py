"""Cost of per-weight-stratum descendant scoring versus one native pass (#1571).

Detector-cone copies carry power-of-two weights, and every production scorer
folds them one weight stratum at a time (:mod:`pyrite.montecarlo.runner.
cone_split_strata`). This check measures preparation and scoring together on
one frozen transport and uses a unit-weight pass as a timing proxy for native
per-row weights:

``strata``
    The production spectrum phase on the split transport (primaries plus
    stratum-folded copies).
``merged``
    The same phase on primaries and all copy rows joined as one unit-weight
    population (no ``cone_split`` record). It scores exactly the rows the
    ``strata`` arm scores, on the same grids, in one pass per component: the
    timing proxy for preparing and scoring one combined population. Copies
    count at weight one, which can change reflection selection and line
    reduction work.
``shared``
    The ``strata`` arm with the internal ``_shared_strata_lines`` prototype:
    the strata's host bin-mean CXR lines reduce in one shared Fourier flush at
    their stratum weights (same estimator; only the Fourier grouping changes).
    Its spectra are compared with ``strata`` as the #1564 peak error.
``primaries``
    The phase without copies, for the copy share of the cost.

Each arm is warmed once (JIT, tables), then replayed ``--reps`` times in
rotating order. Times are medians of synchronized walls. Nested
emission-adapter calls per slot count stratum calls and include shell trials
during automatic reflection selection. Each run records its selected set.
The summary reports the unit-weight timing delta only when the selected
sets agree across all repeats. Measurement only; no ledger verdict.

    python checks/weighted_descendant_cost_1571.py capture --out cap.pkl \\
        --energy-keV 5000 --thickness-ang 1e7 --ne 512 --target-weight 1.25e-4
    python checks/weighted_descendant_cost_1571.py replay --capture cap.pkl \\
        --out report.json --reps 3
"""

import argparse
import json
import pickle
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ARMS = ("strata", "shared", "merged", "primaries")
SLOTS = ("spec", "spec_characteristic", "brem_wide")
SPECTRA = ("spec", "spec_characteristic", "brem_wide")


def capture(args):
    from detector_cone_variance_reduction import _host, build, split_case

    from pyrite.montecarlo import runner

    case = build(
        args.energy_keV, args.thickness_ang, args.tilt, args.azimuth, args.ne, args.seed,
        args.material,
    )  # fmt: skip
    case = split_case(
        case, args.cone_factor, args.target_weight,
        min_energy_fraction=args.min_energy_fraction, angle_scale=args.angle_scale,
        max_copies_per_electron=args.max_copies_per_electron,
    )  # fmt: skip
    started = time.perf_counter()
    tp = runner._transport_case(case, transport_core=args.transport_core)
    transport_s = time.perf_counter() - started
    tp = _to_host(tp, _host)
    record = tp["segs"]["cone_split"]
    if record is None or record.get("copies") is None:
        raise SystemExit("capture produced no copies; widen the cone or raise --ne")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        pickle.dump(
            {"case": case, "tp": tp, "args": vars(args), "transport_s": transport_s}, handle
        )
    print(json.dumps({"transport_s": transport_s, **population(tp)}), flush=True)


def _to_host(value, host):
    if isinstance(value, dict):
        return {k: _to_host(v, host) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_to_host(v, host) for v in value)
    if hasattr(value, "__cuda_array_interface__") or type(value).__module__.startswith("cupy"):
        return host(value)
    return value


def population(tp):
    """Rows, copies and the power-of-two weight strata of a split capture."""
    segs = tp["segs"]
    record = segs["cone_split"]
    weight = np.asarray(record["weight"], dtype=np.float64)
    values, counts = np.unique(weight, return_counts=True)
    copies = record["copies"]
    ids = np.asarray(copies["elec_id"], dtype=np.int64)
    rows = np.bincount(np.searchsorted(values, weight[ids]), minlength=values.size)
    return {
        "primaries": int(segs["Ne"]),
        "primary_rows": int(segs["L_ang"].shape[0]),
        "copies": int(weight.size),
        "copy_rows": int(copies["L_ang"].shape[0]),
        "strata": [
            {"weight": float(w), "copies": int(c), "rows": int(r)}
            for w, c, r in zip(values, counts, rows, strict=True)
        ],
    }


def merged_transport(tp):
    """``tp`` with copies joined to primaries as unit-weight electrons."""
    from pyrite.montecarlo.runner.block_transport import _ADDITIVE_COUNTS, _ELECTRON_INDEX_FIELDS

    segs = tp["segs"]
    copies = segs["cone_split"]["copies"]
    n_prim, n_copy = int(segs["Ne"]), int(copies["Ne"])
    rows_prim = int(segs["L_ang"].shape[0])
    rows_copy = int(copies["L_ang"].shape[0])
    merged = {}
    for key, value in segs.items():
        if key == "cone_split":
            continue
        if key in _ADDITIVE_COUNTS or key == "Ne":
            merged[key] = int(value) + int(copies.get(key, 0))
            continue
        if not isinstance(value, np.ndarray) or value.ndim == 0:
            merged[key] = value
            continue
        lead = value.shape[0]
        other = copies.get(key)
        if lead == rows_prim and other is not None and other.shape[0] == rows_copy:
            other = np.asarray(other)
        elif lead == n_prim and (other is None or other.shape[0] == n_copy):
            other = np.repeat(value[:1], n_copy, axis=0) if other is None else np.asarray(other)
        else:
            merged[key] = value
            continue
        if key in _ELECTRON_INDEX_FIELDS:
            other = other + n_prim
        merged[key] = np.concatenate([value, other.astype(value.dtype, copy=False)])
    total = n_prim + n_copy
    return {**tp, "segs": merged, "Ne_lines": total, "Ne_brem": total}, total


def arm_inputs(name, case, tp):
    if name == "strata":
        return case, tp
    if name == "shared":
        return {**case, "_shared_strata_lines": True}, tp
    if name == "primaries":
        segs = {k: v for k, v in tp["segs"].items() if k != "cone_split"}
        return {k: v for k, v in case.items() if k != "cone_split"}, {**tp, "segs": segs}
    merged, total = merged_transport(tp)
    plain = {k: v for k, v in case.items() if k != "cone_split"}
    return {**plain, "Ne": total, "Ne_brem": total}, merged


@contextmanager
def slot_timer(log):
    """Time top-level adapter calls per slot and count nested (stratum) calls."""
    from pyrite._backend import BACKEND
    from pyrite._cxr_grid_policy import CxrGridToleranceError
    from pyrite.montecarlo.runner import case_driver
    from pyrite.montecarlo.runner.emission_adapters import EmissionAdapter

    check_truncation = case_driver.check_cxr_truncation
    original = EmissionAdapter.evaluate
    depth = [0]

    def evaluate(self, batch, slot, *, native=False):
        depth[0] += 1
        top = depth[0] == 1
        try:
            if not top:
                log["nested"][slot] = log["nested"].get(slot, 0) + 1
                return original(self, batch, slot, native=native)
            BACKEND.synchronize()
            started = time.perf_counter()
            result = original(self, batch, slot, native=native)
            BACKEND.synchronize()
            log["wall"][slot] = log["wall"].get(slot, 0.0) + time.perf_counter() - started
            return result
        finally:
            depth[0] -= 1

    def check(case, audit):
        # Scoring and audit sums already ran; a refusal here would only stop
        # the replay (the merged arm's unit copy weights move the line shares).
        try:
            return check_truncation(case, audit)
        except CxrGridToleranceError as error:
            log["truncation_refusal"] = str(error)
            return None

    EmissionAdapter.evaluate = evaluate
    case_driver.check_cxr_truncation = check
    try:
        yield
    finally:
        EmissionAdapter.evaluate = original
        case_driver.check_cxr_truncation = check_truncation


def replay_once(name, case, tp):
    from pyrite._backend import BACKEND, _to_cpu
    from pyrite.montecarlo import runner

    case, tp = arm_inputs(name, case, tp)
    log = {"wall": {}, "nested": {}}
    BACKEND.release_memory()
    with slot_timer(log):
        BACKEND.synchronize()
        started = time.perf_counter()
        out = runner._spectrum_with_recovery(case, tp, record_timing=True)
        BACKEND.synchronize()
        log["total_s"] = time.perf_counter() - started
    log["counters"] = {
        k: (v if np.isscalar(v) else None)
        for k, v in out.items()
        if k.startswith("_") and np.isscalar(v)
    }
    # Arms compare only if automatic selection kept the same reflections.
    log["selection"] = json.loads(json.dumps(out.get("reflection_selection"), default=str))
    spectra = {k: np.asarray(_to_cpu(out[k]), dtype=np.float64) for k in SPECTRA}
    log["sums"] = {k: float(v.sum()) for k, v in spectra.items()}
    BACKEND.release_memory()
    return log, spectra


def peak_differences(spectra, reference):
    """``max |x - ref| / max |ref|`` per spectrum (the #1564 peak error)."""
    out = {}
    for key, ref in reference.items():
        peak = float(np.max(np.abs(ref)))
        out[key] = float(np.max(np.abs(spectra[key] - ref)) / peak) if peak else None
    return out


def replay(args):
    from pyrite._backend import BACKEND

    with Path(args.capture).open("rb") as handle:
        frozen = pickle.load(handle)
    case, tp = frozen["case"], frozen["tp"]
    report = {
        "args": vars(args),
        "capture_args": frozen["args"],
        "capture_transport_s": frozen["transport_s"],
        "device": BACKEND.device.name,
        "backend": BACKEND.name,
        "population": population(tp),
        "runs": {name: [] for name in ARMS},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reference = None
    for name in ARMS:  # warm JIT, tables and pools
        log, spectra = replay_once(name, case, tp)
        reference = spectra if name == "strata" else reference
        report.setdefault("warm", {})[name] = log
    for rep in range(args.reps):
        shift = rep % len(ARMS)
        for name in ARMS[shift:] + ARMS[:shift]:
            log, spectra = replay_once(name, case, tp)
            log["peak_difference_vs_strata"] = peak_differences(spectra, reference)
            report["runs"][name].append(log)
        out.write_text(json.dumps(report, indent=2, default=float))
    report["summary"] = summarize(report["runs"])
    out.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report["summary"], indent=2), flush=True)


def summarize(runs):
    def median(name, pick):
        return statistics.median(pick(run) for run in runs[name])

    selected_sets = {
        name: sorted({_selected_set(run) for run in runs[name]}, key=str) for name in ARMS
    }
    merged_matches_selection = (
        len(selected_sets["strata"]) == 1 and selected_sets["strata"] == selected_sets["merged"]
    )
    summary = {"merged_matches_selection": merged_matches_selection}
    for slot in (*SLOTS, "total"):
        if slot == "total":
            pick = lambda run: run["total_s"]  # noqa: E731
        else:
            pick = lambda run, slot=slot: run["wall"].get(slot, 0.0)  # noqa: E731
        times = {name: median(name, pick) for name in ARMS}
        summary[slot] = {
            **{f"{name}_s": t for name, t in times.items()},
            "unit_weight_proxy_delta_s": (
                times["strata"] - times["merged"] if merged_matches_selection else None
            ),
            "shared_saving_s": times["strata"] - times["shared"],
            "stratum_calls": runs["strata"][0]["nested"].get(slot, 0) if slot != "total" else None,
        }
    summary["peak_difference_vs_strata"] = {
        name: {
            key: max(run["peak_difference_vs_strata"][key] or 0.0 for run in runs[name])
            for key in SPECTRA
        }
        for name in ("strata", "shared")
    }
    summary["selected_sets"] = selected_sets
    summary["allocator_process_peak_mib"] = max(
        (
            run["counters"]["_allocator_peak_mib"]
            for arm in runs.values()
            for run in arm
            if "_allocator_peak_mib" in run["counters"]
        ),
        default=None,
    )
    summary["allocator_reserved_end_mib"] = {
        name: median(name, lambda run: run["counters"]["_allocator_reserved_mib"])
        for name in ARMS
        if all("_allocator_reserved_mib" in run["counters"] for run in runs[name])
    }
    return summary


def _selected_set(run):
    record = run.get("selection") or {}
    return tuple(r.get("selected_set_sha256") for r in record.get("radiators", ())) or None


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--out", required=True)
    cap.add_argument("--material", default="hbn")
    cap.add_argument("--energy-keV", type=float, default=5000.0)
    cap.add_argument("--thickness-ang", type=float, default=1e7)
    cap.add_argument("--tilt", type=float, default=10.0)
    cap.add_argument("--azimuth", type=float, default=100.0)
    cap.add_argument("--ne", type=int, default=512)
    cap.add_argument("--seed", type=int, default=0)
    cap.add_argument("--cone-factor", type=float, default=2.0)
    cap.add_argument("--target-weight", type=float, default=1.25e-4)
    cap.add_argument("--min-energy-fraction", type=float, default=0.4)
    cap.add_argument("--angle-scale", type=float, default=1.0)
    cap.add_argument("--max-copies-per-electron", type=int, default=1024)
    cap.add_argument("--transport-core", default="per-electron")
    rep = sub.add_parser("replay")
    rep.add_argument("--capture", required=True)
    rep.add_argument("--out", required=True)
    rep.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if args.command == "replay" and args.reps < 1:
        rep.error("--reps must be positive")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    {"capture": capture, "replay": replay}[arguments.command](arguments)
