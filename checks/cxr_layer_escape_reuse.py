"""Pair transport-replay timings for the layered and grooved CXR escape trials."""

import argparse
import json
import os
import resource
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from defaults_spectral_gate_642 import layered_case

from pyrite._backend import BACKEND, REAL
from pyrite._device_constants import case_constants_scope
from pyrite.energy_grid.convergence_case import CaseLadder
from pyrite.montecarlo.spectrum.cxr import _batched, _escape_mu, _line_interp
from pyrite.validation.check_records import _stamped_revision, current_revision

ARMS = {
    "baseline": (False, False),
    "skip-slab": (True, False),
    "cache-exact": (False, True),
    "combined": (True, True),
}


def fixture(workload, primaries):
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.geometry import BlazedGrooves, Slab
    from pyrite.campaign.sweep import build_cases

    if workload == "mos2-si":
        case = layered_case(primaries, seed=11)
    else:
        entrance = BlazedGrooves(20_000.0) if workload == "groove" else None
        slab = Slab("hopg", 5000.0, 45.0, 180.0, entrance_face=entrance, width=None, height=None)
        sweep = material_sweep("hopg", target=slab, energy_keV=30.0)
        case = dict(
            build_cases(
                sweep,
                n_electrons=primaries,
                n_electrons_brem=primaries,
                inelastic_model="continuous",
                straggling=False,
                radiative_model="uncoupled",
            )[0]
        )
        case["seed"] = 11
    grid = np.arange(500.0, 12000.0, 5.0)
    case.pop("reflection_selection", None)
    case.pop("line_grid_policy", None)
    case["E_grid"] = grid
    return CaseLadder(case, transport_core="per-electron"), grid


@contextmanager
def trial(arm, counters=None):
    skip_slab, cache_exact = ARMS[arm]
    with ExitStack() as stack:
        stack.enter_context(patch.object(_line_interp, "_TRIAL_SKIP_SLAB_MU", skip_slab))
        stack.enter_context(patch.object(_escape_mu, "_USE_EXACT_MU_CACHE", cache_exact))
        if counters is not None:
            gather = _batched._gather_line_tables
            build = _escape_mu.exact_mu_table

            def count_gather(native, bracket, *tables):
                key = "couplings_only" if bracket[2] is None else "couplings_and_slab_mu"
                counters[key] += 1
                return gather(native, bracket, *tables)

            def count_build(composition):
                counters["exact_builds"] += 1
                return build(composition)

            stack.enter_context(patch.object(_batched, "_gather_line_tables", count_gather))
            stack.enter_context(patch.object(_escape_mu, "exact_mu_table", count_build))
        yield


def measure(arm, ladder, grid, blocks, *, diagnostic=False):
    counts = dict.fromkeys(("couplings_only", "couplings_and_slab_mu", "exact_builds"), 0)
    with trial(arm, counts if diagnostic else None), case_constants_scope() as cache:
        BACKEND.synchronize()
        start = perf_counter()
        for _ in range(blocks):
            density = ladder.lines(grid)
        BACKEND.synchronize()
        elapsed = perf_counter() - start
        cache_bytes = cache.nbytes
    sample = {
        "wall_s": elapsed,
        "memory": BACKEND.allocator_stats(),
        "host_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if diagnostic:
        sample.update(calls=counts, case_constants_bytes=cache_bytes)
    return density, sample


def check_spectrum(sample, density, reference):
    np.testing.assert_array_equal(np.isfinite(density), np.isfinite(reference))
    np.testing.assert_array_equal(density > 0, reference > 0)
    np.testing.assert_allclose(density, reference, rtol=8 * np.finfo(REAL).eps, atol=0)
    sample["exact_density"] = bool(np.array_equal(density, reference))
    sample["relative_l1"] = float(np.abs(density - reference).sum() / np.abs(reference).sum())


def run(args):
    if BACKEND.name not in ("cuda", "rocm"):
        raise RuntimeError("the layered GPU screen requires CuPy")
    revision = os.environ.get("CODE_SHA")
    if revision and revision != _stamped_revision(Path(__file__).resolve().parents[1]):
        raise RuntimeError("CODE_SHA does not match the deployment stamp")
    ladder, grid = fixture(args.workload, args.primaries)
    result = dict(
        revision=revision or current_revision(),
        backend=BACKEND.name,
        device=BACKEND.device.name,
        precision=np.dtype(REAL).name,
        workload=args.workload,
        primaries=args.primaries,
        seed=ladder.case["seed"],
        inelastic_model=ladder.case.get("inelastic_model"),
        rows=int(ladder.segments["L_ang"].size),
        photon_nodes=int(grid.size),
        axis_eV=[float(grid[0]), float(grid[-1])],
        repeated_scores=args.blocks,
        transport_s=ladder.transport_wall_s,
        warmup={},
        diagnostics={},
        pairs={},
        summary={},
    )

    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")

    ref, result["warmup"]["baseline"] = measure("baseline", ladder, grid, args.blocks)
    if not np.isfinite(ref).all() or not np.any(ref > 0):
        raise RuntimeError("the reference must have finite, positive line support")
    save()
    for arm in args.arms:
        density, warm = measure(arm, ladder, grid, args.blocks)
        check_spectrum(warm, density, ref)
        result["warmup"][arm] = warm
        pairs = result["pairs"][arm] = []
        for repeat in range(args.reps):
            order = ("baseline", arm) if repeat % 2 == 0 else (arm, "baseline")
            pair = {}
            for name in order:
                density, sample = measure(name, ladder, grid, args.blocks)
                check_spectrum(sample, density, ref)
                pair[name] = sample
            pairs.append(pair)
            save()
        ratios = [pair["baseline"]["wall_s"] / pair[arm]["wall_s"] for pair in pairs]
        result["summary"][arm] = {
            "baseline_s": median(pair["baseline"]["wall_s"] for pair in pairs),
            "candidate_s": median(pair[arm]["wall_s"] for pair in pairs),
            "ratio_median": median(ratios),
            "ratio_range": [min(ratios), max(ratios)],
            "max_relative_l1": max(value["relative_l1"] for p in pairs for value in p.values()),
        }
        save()
    for arm in ("baseline", *args.arms):
        density, diagnostic = measure(arm, ladder, grid, args.blocks, diagnostic=True)
        check_spectrum(diagnostic, density, ref)
        counts = diagnostic["calls"]
        skip_expected = ARMS[arm][0] and args.workload != "slab"
        if bool(counts["couplings_only"]) != skip_expected or not sum(
            counts[k] for k in ("couplings_only", "couplings_and_slab_mu")
        ):
            raise RuntimeError(f"{arm} ran unexpected CXR gathers: {counts}")
        if (
            ARMS[arm][1]
            and args.workload != "slab"
            and args.blocks > 1
            and counts["exact_builds"] >= result["diagnostics"]["baseline"]["calls"]["exact_builds"]
        ):
            raise RuntimeError(f"{arm} did not reuse exact attenuation tables: {counts}")
        result["diagnostics"][arm] = diagnostic
        save()
    result["complete"] = True
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=("mos2-si", "groove", "slab"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--primaries", type=int, default=4)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS)[1:], default=list(ARMS)[1:])
    args = parser.parse_args()
    if min(args.primaries, args.reps, args.blocks) < 1:
        parser.error("primaries, reps and blocks must be positive")
    run(args)


if __name__ == "__main__":
    main()
