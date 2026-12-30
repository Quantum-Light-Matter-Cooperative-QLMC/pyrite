"""Pair PyRITE math modes on #2087's sealed CUDA scorer using development seeds.

Run this file on the science deployment with the original tier-a/score_root_spectra.py
and a new output directory. Compare modes *within* a revision only. The profiler
and warm-ups are outside the comparison. This measures fixed work, never admission.
"""

import argparse
import importlib.util
import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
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
DIAGNOSTICS = ("reproducible", "nvrtc", "resident", "resident-2048")
ROOTS = 4096
BLOCK = 512


def _settings(variant):
    mode = "fast" if variant == "fast" else "reproducible"
    block = 2048 if variant == "resident-2048" else BLOCK
    return mode, block, variant in ("resident", "resident-2048")


@dataclass(frozen=True)
class _FastBand:
    """Separate factory and cache key for the compound band kernel only."""

    backend: object

    def RawKernel(self, source, name, *, options):
        return self.backend.RawKernel(source, name, options=(*options, "--use_fast_math"))


def band_compiler_trial():
    from pyrite.montecarlo.spectrum import _brem_compound_shared as compound

    original = compound._kernel

    def kernel(xp, name, *args):
        return original(_FastBand(xp) if name == "compound_band" else xp, name, *args)

    return patch.object(compound, "_kernel", kernel)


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
    path = folder / row.get("variant", row["mode"]) / "whole-roots.npz"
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


def compare(folder, base, candidate, variant="fast"):
    """Withhold the ratio on any mismatch, even if pooled means agree."""
    if variant not in ("fast", *DIAGNOSTICS[1:]):
        raise ValueError("unknown diagnostic variant")
    for row, arm in ((base, "reproducible"), (candidate, variant)):
        mode, block, resident = _settings(arm)
        elapsed = row["process_through_write_s"]
        if (
            row["mode"] != mode
            or row.get("variant", row["mode"]) != arm
            or row.get("resident_roots", 0) != (ROOTS if resident else 0)
            or row["arm"] != "cone"
            or row["backend"] != "cuda"
            or row["real_dtype"] != "float64"
            or row["fast_model"] != base["fast_model"]
            or row["seed"] != base["seed"]
            or row["revision"] != base["revision"]
            or row["grid_sha256"] != GRID
            or row["block"] != block
            or row["roots"] != ROOTS
            or min(row["counts"][k] for k in ("primary_rows", "copy_rows", "copies")) <= 0
            or not np.isfinite(elapsed)
            or not 0 < row["scoring_s"] < elapsed
        ):
            raise ValueError("unmatched math-mode workload or invalid timing")
    if variant == "nvrtc" and not candidate["dispatch"]["compound_launches"]:
        raise ValueError("the compound band trial was inactive")
    delta = np.abs(_scores(folder, base) - _scores(folder, candidate))
    changed = int(np.count_nonzero(delta.any(axis=1)))
    counts_match = base["counts"] == candidate["counts"]
    ratio = base["process_through_write_s"] / candidate["process_through_write_s"]
    return dict(
        seed=base["seed"],
        counts_match=counts_match,
        changed_families=changed,
        max_abs_delta=delta.max(axis=0).tolist(),
        speedup=ratio if counts_match and not changed else None,
    )


def measure(scorer, folder, variant, seed, roots):
    from pyrite._backend import xp
    from pyrite._math_mode import MATH_FAST_MODEL, active_math_mode, math_mode_scope
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe

    mode, block_size, resident = _settings(variant)
    transport = partial(scorer.transport_case_adaptive, keep_segments_on_device=resident)
    build = scorer.hard_brem_case
    make_measure = scorer.case_measure
    seconds = {}
    copy_rows = 0
    resident_roots = 0

    def build_case(*args):
        case = build(*args)
        if mode == "fast":
            case["math"] = mode
        return case

    def timed(case, settings, *, characteristic=False):
        score = make_measure(case, settings, characteristic=characteristic)
        band = "-".join(str(int(e / 1e6)) for e in settings.band_eV)

        def capture(first, last, block):
            nonlocal copy_rows, resident_roots
            if active_math_mode() != mode:
                raise RuntimeError("wrong math mode inside the transport monitor")
            if characteristic:
                if last - first != block_size:
                    raise RuntimeError("unexpected monitored block size")
                if isinstance(block["L_ang"], xp.ndarray):
                    resident_roots += last - first
                record = block.get("cone_split")
                if record is not None and record["copies"] is not None:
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
        band_compiler_trial() if variant == "nvrtc" else nullcontext(),
        patch.object(scorer, "transport_case_adaptive", transport),
        patch.object(scorer, "hard_brem_case", build_case),
        patch.object(scorer, "case_measure", timed),
        patch.object(scorer.independent, "case_measure", timed),
        fp64_fused_observe() as dispatch,
    ):
        scorer.run(
            SimpleNamespace(
                arm="cone", core="cuda", seed=seed, looks=[roots], block=block_size, output=folder
            )
        )
    report = json.loads((folder / "report.json").read_text())
    if set(seconds) != {"5-20", "5-10", "10-15", "15-20"} or not copy_rows:
        raise RuntimeError("missing band timing or split copy transport")
    report["counts"]["copy_rows"] = copy_rows
    report.update(
        variant=variant,
        resident_roots=resident_roots,
        mode=mode,
        fast_model=MATH_FAST_MODEL,
        scoring_s=sum(seconds.values()),
        band_seconds=seconds,
        dispatch=dispatch,
    )
    (folder / "measurement.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def _order(index, *, diagnostics=False):
    if diagnostics:
        return DIAGNOSTICS[index:] + DIAGNOSTICS[:index]
    return MODES[::-1] if index % 2 else MODES


def summarize(output, variant="fast"):
    pairs = []
    revision = None
    for index, seed in enumerate(SEEDS):
        folder = output / str(seed)
        arms = ("reproducible", variant)
        rows = [json.loads((folder / arm / "measurement.json").read_text()) for arm in arms]
        if rows[0]["seed"] != seed or not rows[0]["revision"]:
            raise ValueError("mismatched development pair")
        if index == 0:
            revision = rows[0]["revision"]
        if rows[0]["revision"] != revision:
            raise ValueError("cannot pool science revisions")
        pair = compare(folder, *rows, variant)
        pair["order"] = list(_order(index, diagnostics=variant != "fast"))
        for arm, row in zip(arms, rows, strict=True):
            pair[arm] = {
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


def run(path, output, *, diagnostics=False):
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
    for variant in _order(0, diagnostics=diagnostics):
        measure(scorer, output / f"warm-{variant}", variant, 1938105, _settings(variant)[1])
    for index, seed in enumerate(SEEDS):
        for variant in _order(index, diagnostics=diagnostics):
            measure(scorer, output / str(seed) / variant, variant, seed, ROOTS)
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
        "--diagnostics",
        action="store_true",
        help="Compare the CUDA band compiler flag and resident 512/2048-root blocks separately.",
    )
    parser.add_argument(
        "--scorer", type=Path, help="Acquire using this sealed scorer. Omit to replay."
    )
    args = parser.parse_args()
    if args.scorer is not None:
        run(args.scorer, args.output, diagnostics=args.diagnostics)
    if args.diagnostics:
        result = {name: summarize(args.output, name) for name in DIAGNOSTICS[1:]}
    else:
        result = summarize(args.output)
    print(json.dumps(result, indent=2, allow_nan=False))
