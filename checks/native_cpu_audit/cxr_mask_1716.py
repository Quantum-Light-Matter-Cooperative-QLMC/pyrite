"""Compare early CPU pair masking with dense batched CXR scoring (#1716)."""

import argparse
import json
import os
import resource
import runpy
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyrite._backend import REAL
from pyrite._jit_cache import NumbaCompileRecorder
from pyrite.montecarlo.spectrum.cxr import _batched, _pair_mask

ROOT = Path(__file__).resolve().parents[2]
AUDIT = runpy.run_path(str(ROOT / "checks/native_cpu_audit.py"))
PREP = runpy.run_path(str(Path(__file__).with_name("cxr_prep_1690.py")))
MAX_OCCUPANCY = 0.60
CUTOFF_OCCUPANCIES = (45, 50, 55, 60, 65, 70)
HKLS = [(0, 0, 2), (0, 0, 4), (1, 0, 1), (1, 1, 2)]
LAYERS = [
    (0.0, 900.0, [("Mo", 0.0213), ("S", 0.0426)]),
    (900.0, 1800.0, [("Si", 0.0499)]),
    (1800.0, 4000.0, [("C", 0.1136)]),
]
TILTED_N_HAT = np.array([1.0, 0.0, -0.3]) / np.linalg.norm([1.0, 0.0, -0.3])


@contextmanager
def scoring(arm, observations=None, limit=MAX_OCCUPANCY):
    prepare = _pair_mask.prepare

    def observed(st, bt, blk, bracket, native, limit):
        start = time.perf_counter()
        packed = prepare(st, bt, blk, bracket, native, limit)
        elapsed = time.perf_counter() - start
        supported = _pair_mask.eligible(st, bt, native)
        state = "unsupported"
        if supported:
            state = "dense" if packed and packed[0] is blk else "packed"
            if packed is None:
                state = "empty"
        observations.append(
            {
                "pairs": blk.keep.size,
                "keep": int(np.count_nonzero(blk.keep)) if supported else None,
                "path": state,
                "indexing_s": elapsed,
                "layered": bt.escape_mu is not None,
                "audit": st.request.truncation_audit is not None,
            }
        )
        return packed

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(_pair_mask, "MAX_KEEP_FRACTION", limit if arm == "masked" else None)
        )
        if observations is not None:
            stack.enter_context(patch.object(_pair_mask, "prepare", observed))
        yield


def _segments(count=48, thickness=4000.0, seed=3):
    """Fixed, varied straight rows through the whole depth: many distinct lines."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(count, 3)) * [0.25, 0.25, 1.0] + [0.0, 0.0, 2.0]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    r = np.column_stack(
        [
            rng.uniform(-2e4, 2e4, count),
            rng.uniform(-2e4, 2e4, count),
            rng.uniform(50.0, thickness - 50.0, count),
        ]
    )
    n_elec = 4
    return {
        "r_mid": r,
        "v_hat": v,
        "L_ang": rng.uniform(10.0, 60.0, count),
        "E_keV": rng.uniform(15.0, 30.0, count),
        "t_ang": np.zeros(count),
        "t0_ang": np.zeros(count),
        "elec_id": np.repeat(np.arange(n_elec), count // n_elec),
        "layer": np.zeros(count, dtype=np.int16),
        "Ne": n_elec,
        "thickness_ang": thickness,
        "n_backscattered": 0,
        "n_missed": 0,
    }


def scorer_fixture(*, control=False, audit=None, occupancy=100):
    from pyrite.montecarlo import mc_cxr_spectrum

    if control:
        count = 120_000
        segments = _segments(count=count)
        kept = count * occupancy // 100
        segments["v_hat"][:] = [0.0, 0.0, 1.0]
        # Negative g·v puts these rows outside the physical resonance window.
        segments["v_hat"][kept:, 2] = -1.0
        segments["E_keV"][:] = 25.0
        grid = np.linspace(10.0, 20_000.0, 400)

        orders = (2,) if occupancy == 100 else (2, 4, 6, 8, 10)
        kwargs = {"hkl_list": [(0, 0, order) for order in orders], "n_hat": TILTED_N_HAT}
    else:
        segments = _segments()
        grid = np.arange(500.0, 4000.0, 2.0)
        # Include both signs so the physical resonance predicate rejects many pairs.
        audit_hkls = HKLS + [tuple(-axis for axis in hkl) for hkl in HKLS]
        kwargs = {"hkl_list": audit_hkls, "layers": LAYERS, "n_hat": TILTED_N_HAT}

    def run():
        return mc_cxr_spectrum(
            segments, grid, crystal="hopg", B_ang2=0.8, truncation_audit=audit, **kwargs
        )

    return run, {
        "scenario": "HOPG node-grid scorer" if control else "layered edge audit",
        **({"occupancy_pct": occupancy} if control else {}),
        "segments": {
            k: AUDIT["digest"](v) for k, v in segments.items() if isinstance(v, np.ndarray)
        },
        "grid": AUDIT["digest"](grid),
        "hkl_list": kwargs["hkl_list"],
    }


def checked_audit():
    from pyrite.montecarlo.spectrum.cxr import _policy

    if not _policy._BATCH_LAYERED_ESCAPE:
        raise RuntimeError("expected batched layered escape")
    for edge in ("natural", "empty", "full"):
        outcomes = {}
        for arm in ("dense", "masked"):
            audit = {"start_eV": 500.0, "stop_eV": 3998.0, "n_electrons": 4}
            run, inputs = scorer_fixture(audit=audit)
            observations = []
            original = _batched.block_slope_keep
            original_tables = _batched._batched_tables

            def slope_keep(*args, edge=edge, original=original):
                slope, keep = original(*args)
                return slope, keep if edge == "natural" else np.full_like(keep, edge == "full")

            def small_units(*args, original_tables=original_tables):
                return replace(original_tables(*args), seg_block=7)

            with (
                patch.object(_batched, "_batched_tables", small_units),
                patch.object(_batched, "block_slope_keep", slope_keep),
                scoring(arm, observations),
                np.errstate(over="ignore", invalid="ignore", divide="ignore"),
            ):
                spectrum = AUDIT["digest"](run())
            record = {key: AUDIT["digest"](np.asarray(value)) for key, value in audit.items()}
            outcomes[arm] = {"spectrum": spectrum, "audit": record, "blocks": observations}
        for key in ("spectrum", "audit"):
            if outcomes["dense"][key] != outcomes["masked"][key]:
                raise RuntimeError(f"{edge} keep audit parity failed for {key}")
        expected = {"natural": "packed", "empty": "empty", "full": "dense"}[edge]
        if not any(
            row["path"] == expected and row["layered"] for row in outcomes["masked"]["blocks"]
        ):
            raise RuntimeError(f"{edge} layered case did not exercise {expected}")
        if edge == "natural" and "electron_mass" not in outcomes["masked"]["audit"]:
            raise RuntimeError("edge audit recorded no per-electron mass")
        yield edge, {"inputs": inputs, **outcomes}


def workload(name, occupancy=100):
    if name == "photon-case":
        return AUDIT["photon_case_workload"](record_selection=True)
    if name == "layered":
        return AUDIT["case_workload"]("layered", record_selection=True)
    score, params = scorer_fixture(control=True, occupancy=occupancy)

    def run():
        spectrum = score()
        if not np.any(spectrum > 0):
            raise RuntimeError("high-occupancy control scored no positive spectrum")
        return {"arrays": {"spec": AUDIT["digest"](spectrum)}}

    return run, params


def comparison_keys(result):
    return {key: result[key] for key in ("arrays", "selection") if key in result}


def measure(args):
    if not _batched._numpy_backend() or REAL != np.float64:
        raise RuntimeError("this experiment requires the FP64 NumPy backend")
    if args.case == "audit":
        PREP["save"](args.out, dict(checked_audit()))
        return
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 4:
        raise RuntimeError(f"expected four allocated logical CPUs, found {affinity}")
    start = time.perf_counter()
    run, parameters = workload(args.case, args.occupancy)
    record = {
        "case": args.case,
        "arm": args.arm,
        "max_packed_occupancy": args.limit,
        "parameters": parameters,
        "setup_s": time.perf_counter() - start,
        "samples": [],
    }
    with scoring(args.arm, limit=args.limit):
        for i in range(args.repeats + 1):
            start, cpu_start = time.perf_counter(), time.process_time()
            if i == 0:
                with NumbaCompileRecorder() as compiler:
                    result = run()
                record["warmup_compile_s"] = compiler.total_s
            else:
                result = run()
            wall = time.perf_counter() - start
            record["samples"].append(
                {"wall_s": wall, "cpu_s": time.process_time() - cpu_start, **result}
            )
            PREP["save"](args.out, record)
            print(f"{args.case} {args.arm} repetition={i} wall_s={wall:.3f}", flush=True)
    record["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    record["environment"] = AUDIT["environment"]()
    if code_sha := os.environ.get("CODE_SHA"):
        record["environment"]["revision"] = code_sha
    reference = comparison_keys(record["samples"][0])
    if any(comparison_keys(sample) != reference for sample in record["samples"]):
        raise RuntimeError("warm repetitions changed complete-case results")
    PREP["save"](args.out, record)
    PREP["STAGES"].setdefault(f"{PREP['CXR']}._row_compaction", {})["escape_mu"] = (
        "layered exact mu"
    )
    observations = []
    with scoring(args.arm, observations, limit=args.limit):
        result, record["stage_pass"] = PREP["stage_pass"](run)
    record["blocks"] = observations
    PREP["save"](args.out, record)
    if comparison_keys(result) != reference:
        raise RuntimeError("stage wrappers changed complete-case results")
    if args.case == "control":
        expected = (
            "packed" if args.arm == "masked" and args.occupancy / 100 <= args.limit else "dense"
        )
        if not observations or any(
            row["keep"] is None
            or row["keep"] * 100 != args.occupancy * row["pairs"]
            or row["path"] != expected
            for row in observations
        ):
            raise RuntimeError(
                f"control did not exercise {expected} at {args.occupancy}% occupancy"
            )
    if (
        args.case != "control"
        and args.arm == "masked"
        and not any(row["path"] == "packed" for row in observations)
    ):
        raise RuntimeError("complete case did not exercise packed pairs")


def compare(directory, names):
    for name in names:
        records = [json.loads(p.read_text()) for p in sorted(directory.glob(f"{name}-*.json"))]
        if len(records) != 8:
            raise RuntimeError(f"expected eight processes for {name}, got {len(records)}")
        reference = comparison_keys(records[0]["samples"][0])
        for record in records:
            if comparison_keys(record["samples"][0]) != reference:
                raise RuntimeError(f"complete-case parity failed for {name} {record['arm']}")
        print(f"{name} complete-case parity passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", choices=("photon-case", "layered", "control", "audit", "compare", "compare-cutoff")
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=("dense", "masked"), default="dense")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--occupancy", type=int, default=100)
    parser.add_argument("--limit", type=float, default=MAX_OCCUPANCY)
    args = parser.parse_args()
    if not 0 < args.occupancy <= 100 or not 0 < args.limit <= 1:
        parser.error("occupancy must be in (0, 100] and limit in (0, 1]")
    if args.case == "compare":
        compare(args.out, ("photon-case", "layered", "control"))
    elif args.case == "compare-cutoff":
        compare(args.out, (f"occupancy-{value}" for value in CUTOFF_OCCUPANCIES))
    else:
        measure(args)
