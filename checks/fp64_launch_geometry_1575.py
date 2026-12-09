"""Sweep FP64 fused BremsLib launch geometry on one frozen trajectory (#1575).

Usage (allocated GPU, FP64):
    PYRITE_FP64=1 python checks/fp64_launch_geometry_1575.py spectrum hbn 1000 1e7 out.json
    PYRITE_FP64=1 python checks/fp64_launch_geometry_1575.py band tungsten 1000 1e7 out.json \
        --primaries 16 --band 10000 20000

Transport runs once. Every arm rescored the same frozen segments, native
BremsLib photon grid and selected continuum case through the production
adapter, under ``fp64_fused_trial`` with one block size, row tile, blocks per
photon node (spectrum) or node chunks per row (band). The reference arm is the
pre-#1575 fused geometry (128 threads, 65536-row tiles, no split, per-cell
divisions; production now uses eight band chunks and reciprocals); a portable
arm prices the original scorer. Arms alternate with matched reference calls,
reversing order on odd repeats. Each arm is also replayed once to check
bitwise same-route determinism. Measurement record only; no default verdict.
"""

import argparse
import json
import os
import runpy
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).parent
REFERENCE = dict(row_tile=65536, threads=128, node_split=1, band_chunks=1, reciprocal=False)


def prepare(args, *, revision=None, case=None, live_selection=False):
    from pyrite._backend import REAL, _to_cpu, xp
    from pyrite.campaign.profiles import case_content_key
    from pyrite.energy_grid.bandwidth_check import build_case
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.adaptive import band_weights
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
    from pyrite.montecarlo.runner.lattice_share import (
        _SCORED_HKLS_CASE_KEY,
        continuum_case,
        scored_reflections,
    )
    from pyrite.montecarlo.runner.reflection_cutoff import select_batch_reflections
    from pyrite.validation.check_records import current_revision

    if xp.__name__ != "cupy" or np.dtype(REAL) != np.float64:
        raise ValueError("this sweep requires a CuPy GPU backend with FP64")
    memory_snapshot = runpy.run_path(str(HERE / "brem_band_profile_1567.py"))["memory_snapshot"]
    if case is None:
        case = build_case(
            args.material,
            args.energy,
            dict(
                thickness_ang=args.thickness,
                tilt_deg=args.tilt,
                tilt_azim_deg=args.azimuth,
                n_electrons=args.primaries,
            ),
            seed=args.seed,
            resolution="local",
            inelastic_model=args.inelastic_model,
            straggling=False if args.inelastic_model == "continuous" else None,
        )
    if case.get("bremsstrahlung_model") != "bremslib":
        raise ValueError("the selected case must use BremsLib")
    device = xp.cuda.Device()
    start = perf_counter()
    transport = runner._transport_case(case, transport_core="per-electron")
    device.synchronize()
    transport_seconds = perf_counter() - start
    n_lines, n_brem = (int(transport[name]) for name in ("Ne_lines", "Ne_brem"))
    segments = runner._segments_on_device(transport["segs"])
    batch = EmissionBatch(
        segments, np.asarray(_to_cpu(transport["E_grid"])), case, transport["n_hat"],
        case.get("abs_layers"), transport.get("groove"), electron_limit=n_lines, table_cache={},
    )  # fmt: skip
    emission = select_emission(case)
    pruned_case = record = None
    if case.get("reflection_selection") is not None:
        pruned_case, record = select_batch_reflections(emission, batch, n_brem)
    grid = np.asarray(_to_cpu(transport["E_brem"]))
    minimum = getattr(args, "min_photon_eV", None)
    if minimum is not None:
        grid = grid[grid >= minimum]
        if grid.size < 2:
            raise ValueError("the restricted scoring grid requires at least two photon nodes")
    scoring_case = continuum_case(case, record, pruned_case=pruned_case if live_selection else None)
    reused = scoring_case.get(_SCORED_HKLS_CASE_KEY, {})
    if live_selection and record is not None:
        cutoff_case = continuum_case(case, record)
        for radiator in record["radiators"]:
            layer = radiator["layer"]
            if scored_reflections(scoring_case, layer) != scored_reflections(cutoff_case, layer):
                raise RuntimeError(f"live and cutoff reflection selections differ for {layer}")
    batch = replace(batch, case=scoring_case, energy_eV=grid)
    weights = band_weights(grid, grid[0], grid[-1])
    q = None
    if args.mode == "band":
        lo, hi = args.band if args.band else (grid[0], grid[-1])
        q = band_weights(grid, lo, hi)

    def score():
        loc = replace(batch, table_cache={}, electron_limit=n_brem, electron_band_weights=q)
        return emission.continuum.evaluate(loc, "brem_wide").values

    return {
        "score": score,
        "synchronize": device.synchronize,
        "memory": lambda: memory_snapshot(xp),
        "energy_eV": grid,
        "weights": weights,
        "metadata": {
            "revision": revision or current_revision(),
            "case_key": case_content_key(case),
            "reflection_layers_reused": list(reused),
            "reflection_selection": None if record is None else record["radiators"],
            "settings": {k: v for k, v in vars(args).items() if k != "output"},
            "rows": int(segments["L_ang"].size),
            "primaries": n_brem,
            "photon_nodes": int(grid.size),
            "active_band_nodes": None if q is None else int(np.count_nonzero(q)),
            "transport_and_grid_seconds": transport_seconds,
            "backend": "rocm" if xp.cuda.runtime.is_hip else "cuda",
            "device": device.id,
            "precision": np.dtype(REAL).name,
        },
    }


@contextmanager
def fused(geometry):
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_trial

    with fp64_fused_trial(min_cells=0, **geometry) as stats:
        yield stats


@contextmanager
def portable():
    previous = os.environ.get("PYRITE_BREM_FP64_FUSED")
    os.environ["PYRITE_BREM_FP64_FUSED"] = "portable"
    try:
        yield {"route": "portable"}
    finally:
        if previous is None:
            os.environ.pop("PYRITE_BREM_FP64_FUSED")
        else:
            os.environ["PYRITE_BREM_FP64_FUSED"] = previous


def arms(args):
    split = "node_split" if args.mode == "spectrum" else "band_chunks"
    result = [("portable", portable)]
    for threads, tile, parts, arithmetic in product(
        args.threads, args.tiles, args.parts, args.arithmetic
    ):
        geometry = {**REFERENCE, "threads": threads, "row_tile": tile, split: parts}
        geometry["reciprocal"] = arithmetic == "reciprocal"
        name = f"t{threads}-r{tile}-{split}{parts}" + ("-recip" if geometry["reciprocal"] else "")
        result.append((name, lambda g=geometry: fused(g)))
    return result


def run(args, fixture):
    helpers = runpy.run_path(str(HERE / "score_qualification_1567_1568.py"))
    score_once, errors, spectrum_errors = (
        helpers[name] for name in ("score_once", "errors", "spectrum_errors")
    )

    def compare(reference, candidate):
        if args.mode == "band":
            return errors(reference, candidate)
        energy, weights = fixture["energy_eV"], fixture["weights"]
        return spectrum_errors(reference, candidate, energy, weights, {}, {})

    report = {"mode": args.mode, "reference": REFERENCE, "metadata": fixture["metadata"]}
    report["arms"] = []
    reference_scope = lambda: fused(REFERENCE)  # noqa: E731
    score_once(fixture, reference_scope())
    for name, scope in arms(args):
        entry = {"name": name, "pairs": []}
        report["arms"].append(entry)
        try:
            first, _ = score_once(fixture, scope())
            replay, stats = score_once(fixture, scope())
            entry["replay_bitwise"] = bool(np.array_equal(first, replay))
            entry["audit"] = stats["audit"]
            for rep in range(args.reps):
                order = (("reference", reference_scope), ("candidate", scope))
                scores = {
                    label: score_once(fixture, make())
                    for label, make in order[:: 1 - 2 * (rep % 2)]
                }
                (reference, ref_stats), (candidate, cand_stats) = (
                    scores["reference"],
                    scores["candidate"],
                )
                entry["pairs"].append(
                    {
                        "reference_seconds": ref_stats["seconds"],
                        "candidate_seconds": cand_stats["seconds"],
                        "candidate_memory_after": cand_stats["memory_after"],
                        "errors": compare(reference, candidate),
                    }
                )
            ratios = [p["reference_seconds"] / p["candidate_seconds"] for p in entry["pairs"]]
            entry["median_speedup_vs_reference"] = float(np.median(ratios))
        except Exception as exc:  # record OOM/launch failures and keep sweeping
            entry["error"] = repr(exc)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, entry.get("median_speedup_vs_reference", entry.get("error")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("spectrum", "band"))
    parser.add_argument("material")
    parser.add_argument("energy", type=float, help="incident energy in keV")
    parser.add_argument("thickness", type=float, help="target thickness in angstrom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument("--primaries", type=int, default=128)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--inelastic-model", choices=("shell-soft-hard", "continuous"), default="shell-soft-hard"
    )
    parser.add_argument("--band", type=float, nargs=2, metavar=("LO_EV", "HI_EV"))
    parser.add_argument("--threads", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument(
        "--tiles", type=int, nargs="+", default=[32768, 65536, 131072, 262144, 524288, 1048576]
    )
    parser.add_argument(
        "--parts", type=int, nargs="+", help="node splits (spectrum) or band chunks (band)"
    )
    parser.add_argument(
        "--arithmetic",
        nargs="+",
        choices=("exact", "reciprocal"),
        default=["exact"],
        help="exact: per-cell divisions (pre-#1575 reference); reciprocal: production precomputed reciprocals",
    )
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    if args.parts is None:
        args.parts = [1, 4, 16, 64] if args.mode == "spectrum" else [1, 2, 4, 8]
    if min(args.reps, args.primaries) < 1:
        parser.error("reps and primaries must be positive")
    run(args, prepare(args))


if __name__ == "__main__":
    main()
