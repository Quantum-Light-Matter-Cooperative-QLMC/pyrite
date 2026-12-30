"""Pair PyRITE math modes on #2087's sealed CUDA scorer using development seeds.

Run this file on the science deployment with the original tier-a/score_root_spectra.py
and a new output directory. Compare modes *within* a revision only. The profiler
and warm-ups are outside the comparison. This measures fixed work, never admission.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pyrite._util.hashing import canonical_json_digest, file_sha256

SCORER = "16f253b5dd08ea94753cd803e7ac4eaea28e33d4746854943bbcee7757cfd7fe"
GRID = "093aec06a8944961457d0b848b10e5684f4c8eb4d246b02d9fd3968b785642c5"
# Reuse only development prefixes of 25757 and 25495. Never draw held-out streams.
SEEDS = (20872001, 30872001, 40872001, 190242)
MODES = ("reproducible", "fast")
ROOTS = 4096
BLOCK = 512


def load_scorer(path):
    """Use the unmodified worker from the archive, including its output checks."""
    if file_sha256(path) != SCORER:
        raise ValueError("unexpected #2087 development scorer")
    spec = importlib.util.spec_from_file_location("score_root_spectra", path)
    if spec is None or spec.loader is None:
        raise ValueError("expected a Python scorer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scores(folder, row):
    path = folder / row["mode"] / "whole-roots.npz"
    if file_sha256(path) != row["root_scores_sha256"]:
        raise ValueError("root score digest mismatch")
    with np.load(path, allow_pickle=False) as data:
        band, bins = data["integrated"], data["resolved"]
        if canonical_json_digest(data["scorer_grid_eV"].tolist()) != GRID:
            raise ValueError("unexpected archived grid")
    if band.shape != (ROOTS,) or bins.shape != (ROOTS, 3):
        raise ValueError("incomplete incident families")
    for scores in (band, bins):
        if scores.dtype != np.float64 or not np.isfinite(scores).all() or np.any(scores < 0):
            raise ValueError("expected finite nonnegative FP64 scores")
    if not np.allclose(bins.sum(axis=1), band, rtol=1e-8, atol=1e-24):
        raise ValueError("inconsistent whole-family band and bins")
    return np.column_stack((band, bins))


def compare(folder, base, fast):
    """Withhold the ratio on any mismatch, even if pooled means agree."""
    for row, mode in zip((base, fast), MODES, strict=True):
        elapsed = row["process_through_write_s"]
        if (
            row["mode"] != mode
            or row["arm"] != "cone"
            or row["backend"] != "cuda"
            or row["real_dtype"] != "float64"
            or row["fast_model"] != base["fast_model"]
            or row["seed"] != base["seed"]
            or row["revision"] != base["revision"]
            or row["grid_sha256"] != GRID
            or row["block"] != BLOCK
            or row["roots"] != ROOTS
            or min(row["counts"][k] for k in ("primary_rows", "copy_rows", "copies")) <= 0
            or not np.isfinite(elapsed)
            or not 0 < row["scoring_s"] < elapsed
        ):
            raise ValueError("unmatched math-mode workload or invalid timing")
    delta = np.abs(_scores(folder, base) - _scores(folder, fast))
    changed = int(np.count_nonzero(delta.any(axis=1)))
    counts_match = base["counts"] == fast["counts"]
    ratio = base["process_through_write_s"] / fast["process_through_write_s"]
    return dict(
        seed=base["seed"],
        counts_match=counts_match,
        changed_families=changed,
        max_abs_delta=delta.max(axis=0).tolist(),
        speedup=ratio if counts_match and not changed else None,
    )


def measure(scorer, folder, mode, seed, roots):
    from pyrite._math_mode import MATH_FAST_MODEL, active_math_mode, math_mode_scope
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe

    build = scorer.hard_brem_case
    make_measure = scorer.case_measure
    seconds = {}
    copy_rows = 0

    def build_case(*args):
        case = build(*args)
        if mode == "fast":
            case["math"] = mode
        return case

    def timed(case, settings, *, characteristic=False):
        score = make_measure(case, settings, characteristic=characteristic)
        band = "-".join(str(int(e / 1e6)) for e in settings.band_eV)

        def capture(first, last, block):
            nonlocal copy_rows
            if active_math_mode() != mode:
                raise RuntimeError("wrong math mode inside the transport monitor")
            if characteristic and (record := block.get("cone_split")) is not None:
                if record["copies"] is not None:
                    copy_rows += record["copies"]["L_ang"].size
            start = perf_counter()
            values = score(first, last, block)
            seconds[band] = seconds.get(band, 0.0) + perf_counter() - start
            return values

        return capture

    # The archived worker constructs three bin monitors and intercepts the
    # runner's separate integral (which also measures characteristic emission).
    with (
        math_mode_scope(mode),
        patch.object(scorer, "hard_brem_case", build_case),
        patch.object(scorer, "case_measure", timed),
        patch.object(scorer.independent, "case_measure", timed),
        fp64_fused_observe() as dispatch,
    ):
        scorer.run(
            SimpleNamespace(
                arm="cone", core="cuda", seed=seed, looks=[roots], block=BLOCK, output=folder
            )
        )
    report = json.loads((folder / "report.json").read_text())
    if set(seconds) != {"5-20", "5-10", "10-15", "15-20"} or not copy_rows:
        raise RuntimeError("missing band timing or split copy transport")
    report["counts"]["copy_rows"] = copy_rows
    report.update(
        mode=mode,
        fast_model=MATH_FAST_MODEL,
        scoring_s=sum(seconds.values()),
        band_seconds=seconds,
        dispatch=dispatch,
    )
    (folder / "measurement.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def _order(index):
    return MODES[::-1] if index % 2 else MODES


def summarize(output):
    pairs = []
    revision = None
    for index, seed in enumerate(SEEDS):
        folder = output / str(seed)
        rows = [json.loads((folder / mode / "measurement.json").read_text()) for mode in MODES]
        if rows[0]["seed"] != seed or not rows[0]["revision"]:
            raise ValueError("mismatched development pair")
        if index == 0:
            revision = rows[0]["revision"]
        if rows[0]["revision"] != revision:
            raise ValueError("cannot pool science revisions")
        pair = compare(folder, *rows)
        pair["order"] = list(_order(index))
        for row in rows:
            pair[row["mode"]] = {
                key: row[key] for key in ("process_through_write_s", "scoring_s", "band_seconds")
            }
        pairs.append(pair)
    ratios = [row["speedup"] for row in pairs]
    return dict(
        revision=revision,
        scorer_sha256=SCORER,
        roots_per_pair=ROOTS,
        median_speedup=median(ratios) if None not in ratios else None,
        pairs=pairs,
    )


def run(path, output):
    from pyrite._backend import BACKEND, REAL
    from pyrite._gpu_phases import phase_timing

    if (
        BACKEND.name != "cuda"
        or np.dtype(REAL) != np.float64
        or os.environ.get("PYRITE_MC_TRANSPORT_PRECISION") != "fp64"
        or not os.environ.get("CODE_SHA")
    ):
        raise RuntimeError("a pinned CUDA FP64 deployment is required")
    scorer = load_scorer(path)
    output.mkdir()
    for mode in MODES:
        measure(scorer, output / f"warm-{mode}", mode, 1938105, BLOCK)
    for index, seed in enumerate(SEEDS):
        for mode in _order(index):
            measure(scorer, output / str(seed) / mode, mode, seed, ROOTS)
    # A separate block avoids charging GPU event instrumentation to either arm.
    with phase_timing(capacity=8192) as recorder:
        measure(scorer, output / "profile", MODES[0], SEEDS[0], BLOCK)
    profile = recorder.summary(recorder.resolve())
    profile["dropped"] = recorder.dropped
    (output / "phases.json").write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--scorer", type=Path, help="Acquire using this sealed scorer. Omit to replay."
    )
    args = parser.parse_args()
    if args.scorer is not None:
        run(args.scorer, args.output)
    print(json.dumps(summarize(args.output), indent=2, allow_nan=False))
