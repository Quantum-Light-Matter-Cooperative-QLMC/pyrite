"""Paired CPU algorithm audit. Invoke as a module in a fresh process.

Both arms share the seed, coordinate cache policy and transport core. Standard
restores the earlier full spans in the baseline. Fast compares final scoring
in one math mode or, with --vs-reproducible, the two production math modes.
The controls intentionally exercise cases outside the fast scorer's scope.
"""

import argparse
import json
import os
import platform
import resource
import warnings
from dataclasses import replace
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numba
import numpy as np

from checks import streamed_scoring_memory as scenes
from checks.thread_pipeline_integration import _digest
from pyrite._backend import BACKEND, REAL
from pyrite._math_mode import case_math_mode
from pyrite._precision import Precision
from pyrite.api import build_configured_cases
from pyrite.campaign.config import default_settings, material_sweep
from pyrite.campaign.profiles import profile_run_settings
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import adaptive, cxr_grid
from pyrite.validation._spectral_error import relative_l1, relative_max_bin
from pyrite.validation.check_records import current_revision

WARMUPS = 2
# 1 µm target, 30° tilt, point source. Material, histories, beam keV, seed.
FIXED = {
    "hopg": ("hopg", 1000, 30, 272),
    "silicon": ("silicon", 512, 300, 274),
    "mos2": ("mos2", 512, 100, 273),
    "dense": ("hopg", 512, 30, 287),
    "selection": ("hopg", 256, 30, 282),
    "band": ("silicon", 512, 300, 885),
}
# Chosen after observing two pilot tail estimates, solely to stress the decision.
STRESS_TOLERANCE = 0.0001656234269953456


def make_case(name):
    if name == "quickstart":
        sweep = material_sweep("hopg", catalog_profile="quickstart")
        settings = profile_run_settings(default_settings(), "quickstart", sweep=sweep)
        (case,) = build_configured_cases(sweep, settings)
        return case
    key = {"boundary": "selection", "explicit": "hopg"}.get(name, name)
    material, n, kev, seed = FIXED[key]
    with (
        patch.object(scenes, "GRID", "policy" if key == "dense" else "final"),
        patch.object(scenes, "CXR_SOURCE", "mc"),
    ):
        case = scenes._case(
            material, n, kev, seed=seed, point_spot=True, fixed_reflections=key != "selection"
        )
    if name == "boundary":
        policy = dict(case["reflection_selection"], tolerance=STRESS_TOLERANCE)
        return replace(case, reflection_selection=policy)
    if name == "explicit":
        return replace(case, node_support_cutoff=100.0)
    if name == "band":
        cfg = Precision(
            target_rse=0.1,
            min_histories=100,
            max_histories=512,
            observables=("brem",),
            band_eV=(6000.25, 6900.5),
        )
        return replace(case, adaptive_precision=cfg.to_dict())
    return case


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="track", required=True)
    standard = modes.add_parser("standard", help="Compare production with full monitor spans")
    standard.add_argument("--case", choices=("band", "quickstart"), default="band")
    standard.add_argument("--math", choices=("reproducible", "fast"), default="reproducible")
    fast = modes.add_parser("fast", help="Approximate eligible final scores only")
    fast.add_argument(
        "--case", choices=(*FIXED, "quickstart", "explicit", "boundary"), default="hopg"
    )
    fast.add_argument(
        "--math",
        choices=("fast", "reproducible"),
        default="fast",
        help="Use reproducible for an off-switch control",
    )
    fast.add_argument(
        "--vs-reproducible",
        action="store_true",
        help="Use ordinary reproducible mode as the reference instead of the previous fast scorer",
    )
    fast.add_argument("--seed", type=int, help="Override the fixture seed in both arms")
    fast.add_argument(
        "--coarse", choices=("direct", "guarded", "plain", "short"), default="guarded"
    )
    fast.add_argument(
        "--order", choices=("tight", "medium_poly", "low_poly", "wide"), default="medium_poly"
    )
    fast.add_argument(
        "--continuum", choices=("original", "focus8", "focus16", "knots_focus16"), default="focus8"
    )
    for arm in (standard, fast):
        arm.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("need at least one pair")
    return args


def candidate(args):
    if args.track == "standard":
        from .standard import Standard

        return Standard()
    from .fast.scoring import FastMath

    return FastMath(
        coarse=args.coarse,
        order=args.order,
        continuum=args.continuum,
    )


def sample(case):
    out = runner.run_case(case, transport_core="per-electron")
    if "adaptive_sampling" in out:
        out = dict(out, adaptive_sampling=adaptive.without_wall_clock(out["adaptive_sampling"]))
    return out


def signature(result):
    for key in ("_recovery_events", "_backend_fallback_reason", "physics_fallbacks"):
        if result.get(key):
            raise RuntimeError(f"Unexpected recovery or fallback in {key}")
    for key, value in result.items():
        if (
            isinstance(value, np.ndarray)
            and value.dtype.kind in "fc"
            and not np.isfinite(value).all()
        ):
            raise ValueError(f"Nonfinite {key}")
    return _digest(result)


def paired(case, args):
    arms = ("base", "trial")
    times = {arm: [] for arm in arms}
    outputs = {}
    digests = {}
    trial = replace(case, math="fast") if args.math == "fast" else case
    reference = case if args.track == "fast" and args.vs_reproducible else trial
    work = {}
    for i in range(-WARMUPS, args.pairs):
        policy = candidate(args)
        for arm in arms if i % 2 == 0 else arms[::-1]:
            if args.track == "standard":
                scope = policy.scope(arm)
            else:
                scope = policy.scope(arm, observe=i == -WARMUPS, previous=not args.vs_reproducible)
            with scope:
                t = perf_counter()
                result = sample(reference if arm == "base" else trial)
                elapsed = 1e3 * (perf_counter() - t)
            sig = signature(result)
            if digests.setdefault(arm, sig) != sig:
                raise RuntimeError(f"Unstable {arm} output")
            if i >= 0:
                times[arm].append(elapsed)
            outputs[arm] = result
        if i == -WARMUPS:
            work = policy.work()
    return times, digests, outputs, work


def metrics(grid, ref, trial):
    """Report relative error over windows of reference intensity, before any blur."""
    if ref.max() <= 0:
        raise ValueError("Expected a positive reference peak")

    def worst(fraction):
        active = ref > fraction * ref.max()
        return float(np.max(np.abs((trial[active] - ref[active]) / ref[active])))

    return dict(
        l1=relative_l1(trial, ref),
        over_peak=relative_max_bin(trial, ref),
        active=worst(1e-6),
        strong=worst(1e-3),
        integral_bias=np.trapezoid(trial, grid) / np.trapezoid(ref, grid) - 1,
        peak_shift_eV=grid[np.argmax(trial)] - grid[np.argmax(ref)],
        negatives=int(np.count_nonzero(trial < 0)),
    )


def _same_selection(left, right):
    """Allow FMA rounding of scalar diagnostics only. Require identical decisions."""
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_selection(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_selection(x, y) for x, y in zip(left, right, strict=True)
        )
    if isinstance(left, float):
        return bool(np.isclose(left, right, rtol=5e-12, atol=0.0))
    return left == right


def _bypass_changes(args, a, b, changed):
    if args.math == "reproducible" or not args.vs_reproducible:
        return set()
    # The pre-existing FMA reducer still runs in fast mode. Check its
    # own spectrum tolerance and every recorded selection decision.
    if relative_max_bin(b["spec"], a["spec"]) > 5e-13:
        raise RuntimeError("Bypassed spectrum changed beyond the FMA tolerance")
    if not _same_selection(a.get("reflection_selection"), b.get("reflection_selection")):
        raise RuntimeError("Reflection selection changed across modes")
    return set(changed) & {"spec", "reflection_selection"}


def validate(args, outputs, work):
    a, b = outputs["base"], outputs["trial"]
    if a.keys() != b.keys():
        raise RuntimeError("Result fields changed")
    changed = sorted(k for k in a if _digest({k: a[k]}) != _digest({k: b[k]}))
    if args.track == "standard":
        limited = any(stop < requested for requested, stop in work["first_blocks"])
        trimmed = any(right - left < size for size, left, right in work["band_windows"])
        if not limited or (args.case == "band" and not trimmed):
            raise RuntimeError("Expected structural work was not exercised")
        expected = set()
    elif args.math == "reproducible" or args.case in ("selection", "boundary", "explicit"):
        if any(work.values()):
            raise RuntimeError("Fast scoring was not bypassed")
        expected = _bypass_changes(args, a, b, changed)
    else:
        lines = "dense" if args.case in ("dense", "quickstart") else "coarse"
        if not work[lines]:
            raise RuntimeError(f"Expected {lines} scorer was not exercised")
        expected = {"spec"}
        if args.case == "quickstart" and args.continuum != "original":
            if not work["continuum"]:
                raise RuntimeError("No continuum replay")
            expected.update(("brem", "brem_wide"))
    if set(changed) != expected:
        raise RuntimeError(f"Expected changes to {sorted(expected)}, got {changed}")
    if not expected and signature(a) != signature(b):
        raise RuntimeError("Expected identical scientific digests")

    def total(x):
        return x["spec"] + x["spec_characteristic"] + x["brem"]

    return dict(
        changed=changed,
        lines=metrics(a["E_grid"], a["spec"], b["spec"]),
        continuum=metrics(a["E_grid_brem"], a["brem_wide"], b["brem_wide"]),
        combined=metrics(a["E_grid"], total(a), total(b)),
    )


def main():
    args = arguments()
    if BACKEND.name != "cpu" or np.dtype(REAL) != np.dtype("float64"):
        raise SystemExit("This experiment requires CPU FP64.")
    case = make_case(args.case)
    if case_math_mode(case) != "reproducible":
        raise SystemExit("Set PYRITE_MATH=reproducible before launching the benchmark.")
    if args.track == "fast" and args.seed is not None:
        case = replace(case, seed=args.seed)
    with (
        patch.object(cxr_grid, "cached_coordinates", return_value=None),
        patch.object(cxr_grid, "store_coordinates", return_value=None),
        warnings.catch_warnings(record=True) as log,
    ):
        warnings.simplefilter("once")
        times, digests, outputs, work = paired(case, args)
    comparison = validate(args, outputs, work)
    result = outputs["base"]
    report = dict(
        revision=current_revision(),
        settings=vars(args),
        warmups=WARMUPS,
        seed=case["seed"],
        python=platform.python_version(),
        numpy=np.__version__,
        numba=numba.__version__,
        threads=numba.get_num_threads(),
        affinity=sorted(os.sched_getaffinity(0)),
        rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        times_ms=times,
        ratio=median(times["base"]) / median(times["trial"]),
        signatures=digests,
        work=work,
        comparison=comparison,
        segments=result["n_segments"],
        line_nodes=len(result["E_grid"]),
        continuum_nodes=len(result["E_grid_brem"]),
        adaptive_sampling=result.get("adaptive_sampling"),
        reflection_selection=result.get("reflection_selection"),
        warnings=list(dict.fromkeys(str(w.message) for w in log)),
    )
    print(json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
