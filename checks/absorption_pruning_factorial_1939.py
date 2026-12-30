"""Screen public final-score pruning and scoped continuum setup reuse (#1939).

One frozen transport per fixture; two balanced four-arm warm timing cycles.
Separate FP64 reference, synchronized attribution and exact continuum certificate.

Validation: absorption-pruning-escape-bound
"""

import argparse
import json
import os
import pickle
import warnings
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from unittest.mock import patch

import numpy as np
from absorption_pruning_budget_1570 import compare, dropped_unattenuated
from absorption_pruning_production_1568 import _host, _timed, continuum_timer, line_timer
from brem_band_profile_1567 import memory_snapshot

ARMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
FIXTURES = {
    # Material, incident keV, thickness in angstrom, small/large primaries, edge keV.
    "w-1mev": ("tungsten", 1000.0, 1e7, (2, 128), (10.21, 69.53)),
    "w-100": ("tungsten", 100.0, 2e6, (2, 128), (10.21, 69.53)),
    "mose2": ("mose2", 300.0, 1e7, (2, 32), (12.66, 20.0)),
    "layered": ("mos2", 300.0, 1e6, (2, 32), (20.0,)),
    "hopg": ("hopg", 30.0, 1e4, (2, 4096), ()),
    "hbn": ("hbn", 30.0, 1e4, (2, 1024), ()),
}
THRESHOLD = 1e-8
RELATIVE_ALLOWANCE = 1e-6
PEAK_FLOOR = 1e-9
ROUNDING_ALLOWANCE = 1e-12
COMPONENTS = ("brem_wide", "spec", "spec_characteristic")


def build_case(name, size, lines):
    import pyrite as pr
    from pyrite.api import build_case as lower_case

    material, energy, thickness, populations, _ = FIXTURES[name]
    count = populations[0 if size == "small" else 1]
    geometry = dict(tilt_deg=10.0, tilt_azim_deg=100.0, footprint=pr.geometry.Footprint(5, 5))
    if name == "layered":
        target = pr.geometry.Stack.on_substrate(material, thickness, "silicon", 1e6, **geometry)
    else:
        target = pr.geometry.Slab(material, thickness, **geometry)
    scene = pr.Scene(
        pr.Beam(energy, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        target,
        pr.Detector(),
    )
    numerics = pr.Numerics(sampling=pr.config.FixedSampling(count, count), seed=11)
    return dict(
        lower_case(scene, numerics, physics=pr.Physics(cxr_source="mc" if lines else "none"))
    )


def host_tree(value, device_array):
    if isinstance(value, dict):
        return {key: host_tree(child, device_array) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(host_tree(child, device_array) for child in value)
    if isinstance(value, list):
        return [host_tree(child, device_array) for child in value]
    return value.get() if isinstance(value, device_array) else value


def digest(value):
    return sha256(_host(value).tobytes()).hexdigest()


def fingerprints(output):
    arrays = (*COMPONENTS, "E_grid", "E_grid_brem")
    selection = output.get("reflection_selection")
    return {key: digest(output[key]) for key in arrays} | {
        "selection": sha256(pickle.dumps(selection, protocol=5)).hexdigest(),
    }


def weights(grid, edges_keV):
    width = np.gradient(grid)
    bands = {
        f"{edge:g} keV window": width * (np.abs(grid - 1e3 * edge) <= 2e3) for edge in edges_keV
    }
    bands["upper quintile of energy range"] = width * (grid >= grid[0] + 0.8 * np.ptp(grid))
    return width, bands


def errors(ref, candidate, grid, edges_keV):
    width, bands = weights(grid, edges_keV)
    peak = float(ref.max())
    delta = np.abs(ref - candidate)
    floor = PEAK_FLOOR * peak
    return {
        "integrated_abs_error": float(delta @ width),
        "integrated_yield": float(ref @ width),
        "max_abs_error": float(delta.max()),
        "reference_peak": peak,
        "max_relative_above_floor": float((delta[ref > floor] / ref[ref > floor]).max(initial=0)),
        "max_abs_below_floor": float(delta[ref <= floor].max(initial=0)),
        "support_changes": int(np.count_nonzero((ref == 0) != (candidate == 0))),
        "bands": {
            name: {"absolute_error": float(delta @ q), "reference_yield": float(ref @ q)}
            for name, q in bands.items()
        },
    }


def retained_call(case, transport, prune, reuse, *, lines, synchronize=None):
    from pyrite._absorption_pruning import AbsorptionPruning
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum._brem_block_setup import brem_setup_override

    if prune:
        policy = AbsorptionPruning(threshold=THRESHOLD, lines=lines)
        case = {**case, "absorption_pruning": policy.to_dict()}
    with (
        brem_setup_override(reuse=reuse, synchronize=synchronize)
        if reuse or synchronize is not None
        else nullcontext()
    ) as setup:
        output = runner._spectrum_case(case, transport)
    return output, setup


def profile(score, sync):
    from pyrite import _gpu_phases as gp
    from pyrite._backend import xp
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe

    continuum, line = [], []
    sync_calls = 0

    def counted_sync():
        nonlocal sync_calls
        sync_calls += 1
        sync()

    with (
        fp64_fused_observe() as routes,
        gp.phase_timing(capacity=8192) as phases,
        continuum_timer(counted_sync, continuum),
        line_timer(counted_sync, line),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        (output, setup), seconds = _timed(lambda: score(counted_sync), counted_sync)
        phase_summary = gp.PhaseRecorder.summary(phases.resolve())
    return output, {
        "instrumented_seconds": seconds,
        "instrumented_syncs": sync_calls,
        "continuum_seconds": continuum,
        "line_seconds": line,
        "setup": {"calls": setup.calls, "hits": setup.hits, "seconds": setup.seconds},
        "fused": routes,
        "pruning": output.get("absorption_pruning"),
        "phases": phase_summary,
        "phase_records_dropped": phases.dropped,
        "phase_launches": dict(phases.launches),
        "warnings": dict(Counter(f"{type(w.message).__name__}: {w.message}" for w in caught)),
        "memory_snapshot": memory_snapshot(xp) if xp.__name__ == "cupy" else None,
        "process_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
    }


def measure_arms(score, sync):
    outputs, replay = {}, {}
    for arm in ARMS:
        (outputs[arm], _), _ = _timed(lambda arm=arm: score(arm), sync)
        replay[arm] = fingerprints(outputs[arm])
    rows = []
    for order in ORDERS * 2:
        seconds = {}
        for arm in order:
            (output, _), seconds[arm] = _timed(lambda arm=arm: score(arm), sync)
            if fingerprints(output) != replay[arm]:
                raise RuntimeError(f"{arm} changed output across same-route repeats")
        rows.append({"order": order, "seconds": seconds})
    ratios = {
        f"{a}/{b}": [row["seconds"][a] / row["seconds"][b] for row in rows]
        for a, b in ("AB", "AC", "AD", "BD", "CD")
    }
    return outputs, {
        "pairs": rows,
        "speed_ratios": ratios,
        "median_speed_ratios": {key: median(value) for key, value in ratios.items()},
        "digests": replay,
        "attribution": {},
        "setup_bitwise": {f"{a}/{b}": replay[a] == replay[b] for a, b in ("AC", "BD")},
    }


def certificate(score, sync, ref, pruned, edges):
    grid = _host(ref["E_grid_brem"])
    width, bands = weights(grid, edges)
    left = _host(ref["brem_wide"])
    right = _host(pruned["brem_wide"])
    with dropped_unattenuated(depth_weighted=True):
        _timed(lambda: score("B"), sync)
        (dropped, _), seconds = _timed(lambda: score("B"), sync)
    bound = _host(dropped["brem_wide"])
    record = compare(left, right, bound, np.zeros_like(bound), width, bands)
    record["integrated"].pop("unattenuated_dropped_over_analog")
    allowance = RELATIVE_ALLOWANCE * np.maximum(right, left.max() * PEAK_FLOOR)
    return {
        "whole_certificate_score_seconds": seconds,
        "max_bound_excess_over_allowance": float((bound - allowance).max()),
        "certificate_covers_observed": bool(
            np.all(left - right <= bound + ROUNDING_ALLOWANCE * left.max())
        ),
        "certificate_within_node_allowance": bool(np.all(bound <= allowance)),
        "integrated_bound": float(bound @ width),
        "integrated_reference_yield": float(left @ width),
        "details": record,
    }


def run(args):
    from pyrite import _gpu_phases as gp
    from pyrite._backend import BACKEND, REAL, xp
    from pyrite._util.hashing import file_sha256
    from pyrite.montecarlo import runner
    from pyrite.validation.check_records import current_revision

    if args.cpu_smoke:
        if xp.__name__ != "numpy" or args.size != "small":
            raise SystemExit("CPU smoke requires NumPy and the small fixture")
    elif xp.__name__ != "cupy" or np.dtype(REAL) != np.float64:
        raise SystemExit("GPU screen requires FP64 CuPy")

    sync = BACKEND.synchronize
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fixture_id = (args.fixture, args.size, args.lines)
    capture_seconds = None
    if not args.frozen.exists():
        case = build_case(args.fixture, args.size, args.lines)
        transport, capture_seconds = _timed(
            lambda: runner._transport_case(case, transport_core="per-electron"), sync
        )
        args.frozen.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.frozen.with_name(f".{args.frozen.name}.{os.getpid()}.partial")
        with temporary.open("xb") as destination:
            pickle.dump(
                (
                    fixture_id,
                    case,
                    host_tree(transport, xp.ndarray if xp.__name__ == "cupy" else ()),
                ),
                destination,
                protocol=5,
            )
        temporary.replace(args.frozen)
    with args.frozen.open("rb") as source:
        captured_fixture, case, transport = pickle.load(source)
    if captured_fixture != fixture_id:
        raise ValueError(f"Frozen fixture mismatch: expected {fixture_id}, got {captured_fixture}")

    def score(arm, phase_sync=None):
        return retained_call(case, transport, *ARMS[arm], lines=args.lines, synchronize=phase_sync)

    with patch.dict(os.environ, {"PYRITE_BREM_FP64_FUSED": "auto", gp.PHASES_ENV: "0"}):
        gp.refresh_from_environment()
        outputs, report = measure_arms(score, sync)
    with patch.dict(os.environ, {"PYRITE_BREM_FP64_FUSED": "auto", gp.PHASES_ENV: "1"}):
        gp.refresh_from_environment()
        for arm in ARMS:
            output, report["attribution"][arm] = profile(
                lambda phase_sync, arm=arm: score(arm, phase_sync), sync
            )
            if fingerprints(output) != report["digests"][arm]:
                raise RuntimeError(f"{arm} changed output under profiling")
    gp.refresh_from_environment()
    report["setup_route_parity"] = {
        f"{a}/{b}": all(
            report["attribution"][a][key] == report["attribution"][b][key]
            for key in ("fused", "pruning", "warnings")
        )
        for a, b in ("AC", "BD")
    }
    edges = FIXTURES[args.fixture][-1]
    with patch.dict(os.environ, {"PYRITE_BREM_FP64_FUSED": "fp64"}):
        _timed(lambda: score("A"), sync)
        (ref, _), reference_s = _timed(lambda: score("A"), sync)
        replay, reference_route = profile(lambda phase_sync: score("A", phase_sync), sync)
        if fingerprints(ref) != fingerprints(replay):
            raise RuntimeError("FP64 reference changed under profiling")
        (pruned_ref, _), _ = _timed(lambda: score("B"), sync)
        report["certificate"] = certificate(score, sync, ref, pruned_ref, edges)
    report.update(
        revision=current_revision(),
        fixture=args.fixture,
        size=args.size,
        lines=args.lines,
        backend=BACKEND.name,
        precision=np.dtype(REAL).name,
        capture_seconds=capture_seconds,
        frozen_sha256=file_sha256(args.frozen),
        rows=int(transport["segs"]["L_ang"].size),
        realized_histories=int(transport["Ne_brem"]),
        nodes=int(transport["E_brem"].size),
        fp64_reference={
            "seconds": reference_s,
            "route": reference_route,
            "digests": fingerprints(ref),
        },
        errors={
            f"{name}/{baseline}": {
                key: errors(
                    _host(source[key]),
                    _host(outputs[name][key]),
                    _host(source["E_grid_brem" if key == "brem_wide" else "E_grid"]),
                    edges,
                )
                for key in COMPONENTS
            }
            for name in ARMS
            for baseline, source in (("A", outputs["A"]), ("FP64", ref))
        },
    )
    for name in outputs:
        for key in ("E_grid", "E_grid_brem", "selection"):
            if report["digests"][name][key] != report["digests"]["A"][key]:
                raise RuntimeError(f"{name} changed frozen grid or reflection selection: {key}")
    np.savez(
        args.output.with_suffix(".npz"),
        **{
            f"{arm}_{key}": _host(output[key])
            for arm, output in {**outputs, "FP64": ref, "FP64_pruned": pruned_ref}.items()
            for key in (*COMPONENTS, "E_grid", "E_grid_brem")
        },
    )
    args.output.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")
    if not all((*report["setup_bitwise"].values(), *report["setup_route_parity"].values())):
        raise RuntimeError("setup-only reuse changed bytes, route, pruning decisions or warnings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=FIXTURES)
    parser.add_argument("size", choices=("small", "large"))
    parser.add_argument("output", type=Path)
    parser.add_argument("frozen", type=Path, help="trusted local capture or replay pickle")
    parser.add_argument("--lines", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    run(parser.parse_args())
