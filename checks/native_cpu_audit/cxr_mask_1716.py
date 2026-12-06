"""Compare early CPU pair masking with dense batched CXR scoring (#1716)."""

import argparse
import json
import os
import resource
import runpy
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyrite._backend import REAL
from pyrite._jit_cache import NumbaCompileRecorder
from pyrite.montecarlo.spectrum import _escape_pruning
from pyrite.montecarlo.spectrum.cxr import _batched, _row_compaction

ROOT = Path(__file__).resolve().parents[2]
AUDIT = runpy.run_path(str(ROOT / "checks/native_cpu_audit.py"))
PREP = runpy.run_path(str(Path(__file__).with_name("cxr_prep_1690.py")))
MAX_OCCUPANCY = 0.60
HKLS = [(0, 0, 2), (0, 0, 4), (1, 0, 1), (1, 1, 2)]
LAYERS = [
    (0.0, 900.0, [("Mo", 0.0213), ("S", 0.0426)]),
    (900.0, 1800.0, [("Si", 0.0499)]),
    (1800.0, 4000.0, [("C", 0.1136)]),
]
TILTED_N_HAT = np.array([1.0, 0.0, -0.3]) / np.linalg.norm([1.0, 0.0, -0.3])


@dataclass
class PackedPairs:
    block: object
    tables: object


def eligible(st, bt):
    req = st.request
    return (
        _batched._numpy_backend()
        and REAL == np.float64
        and not req.coherent
        and req.temporal is None
        and bt.ES.ndim == 2
        and st.bin_edges is None
        and "attribute" not in (req.truncation_audit or {})
        and _escape_pruning._policy_for("cxr-incoherent") is None
        and not _row_compaction._ENABLED.get()
    )


def pack_pairs(bt, blk, bracket):
    # C-order nonzero preserves the dense reducer's segment-major, reflection-minor order.
    rows, cols = np.nonzero(blk.keep)

    def column(values):
        return np.broadcast_to(values, blk.keep.shape)[rows, cols, None]

    packed = replace(
        blk,
        sb=blk.sb.start + rows,
        vx=column(blk.vx),
        vy=column(blk.vy),
        vz=column(blk.vz),
        slope=column(blk.slope),
        gamma=column(blk.gamma),
        t_L=column(blk.t_L),
        omega_res=column(blk.omega_res),
        detuning=column(blk.detuning),
        k_dot_g=column(blk.k_dot_g),
        k_dot_v=column(blk.k_dot_v),
        vdg=column(blk.vdg),
        k_mag=column(blk.k_mag),
        delta=column(blk.delta),
        E_res=column(blk.E_res),
        keep=np.ones((rows.size, 1), dtype=bool),
    )
    tables = replace(
        bt,
        N_g=1,
        g2=bt.g2[0, cols, None],
        WM=bt.WM[0, cols, None],
        ES=bt.ES[cols, None, :],
        EP=bt.EP[cols, None, :],
        G_DOT_ES=bt.G_DOT_ES[cols, None],
        G_DOT_EP=bt.G_DOT_EP[cols, None],
        ROW_TABLE=bt.ROW_TABLE[cols, None],
    )
    return packed, tables, tuple(column(a) for a in bracket)


@contextmanager
def scoring(arm, observations=None):
    gather = _batched._gather_block_couplings
    score = _batched._batched_incoherent_block

    def gather_pairs(st, bt, blk, bracket, native):
        supported = native is None and eligible(st, bt)
        count = None
        indexing_s = 0.0
        packed = None
        state = "unsupported" if not supported else "dense"
        if supported and (arm == "masked" or observations is not None):
            start = time.perf_counter() if observations is not None else 0.0
            count = int(np.count_nonzero(blk.keep))
            if arm == "masked" and count <= MAX_OCCUPANCY * blk.keep.size:
                state = "packed" if count else "empty"
                if count:
                    packed = pack_pairs(bt, blk, bracket)
            if observations is not None:
                indexing_s = time.perf_counter() - start
        if observations is not None:
            observations.append(
                {
                    "pairs": blk.keep.size,
                    "keep": count,
                    "path": state,
                    "indexing_s": indexing_s,
                    "layered": bt.escape_mu is not None,
                    "audit": st.request.truncation_audit is not None,
                }
            )
        if state == "empty":
            return PackedPairs(None, None)
        if packed is None:
            return gather(st, bt, blk, bracket, native)
        pair_block, tables, pair_bracket = packed
        return PackedPairs(gather(st, tables, pair_block, pair_bracket, native), tables)

    def score_pairs(st, bt, blk, cxr_batch):
        if not isinstance(blk, PackedPairs):
            return score(st, bt, blk, cxr_batch)
        if blk.block is None:
            return None
        if cxr_batch is not None:
            raise RuntimeError("packed pairs require one CPU reduction unit per launch")
        return score(st, blk.tables, blk.block, cxr_batch)

    with ExitStack() as stack:
        if arm == "masked" or observations is not None:
            stack.enter_context(patch.object(_batched, "_gather_block_couplings", gather_pairs))
        if arm == "masked":
            stack.enter_context(patch.object(_batched, "_batched_incoherent_block", score_pairs))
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


def scorer_fixture(*, control=False, audit=None):
    from pyrite.montecarlo import mc_cxr_spectrum

    if control:
        count = 120_000
        segments = _segments(count=count)
        segments["v_hat"][:] = [0.0, 0.0, 1.0]
        segments["E_keV"][:] = 25.0
        grid = np.linspace(10.0, 20_000.0, 400)
        kwargs = {"hkl_list": [(0, 0, 2)], "n_hat": TILTED_N_HAT}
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
        "scenario": "high-occupancy HOPG node-grid scorer" if control else "layered edge audit",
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


def workload(name):
    if name == "photon-case":
        return AUDIT["photon_case_workload"](record_selection=True)
    if name == "layered":
        return AUDIT["case_workload"]("layered", record_selection=True)
    score, params = scorer_fixture(control=True)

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
    run, parameters = workload(args.case)
    record = {
        "case": args.case,
        "arm": args.arm,
        "max_packed_occupancy": MAX_OCCUPANCY,
        "parameters": parameters,
        "setup_s": time.perf_counter() - start,
        "samples": [],
    }
    with scoring(args.arm):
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
    with scoring(args.arm, observations):
        result, record["stage_pass"] = PREP["stage_pass"](run)
    record["blocks"] = observations
    PREP["save"](args.out, record)
    if comparison_keys(result) != reference:
        raise RuntimeError("stage wrappers changed complete-case results")
    if args.case == "control" and (
        not observations
        or not all(
            row["keep"] is not None
            and row["keep"] > MAX_OCCUPANCY * row["pairs"]
            and row["path"] == "dense"
            for row in observations
        )
    ):
        raise RuntimeError("high-occupancy control did not stay on the dense path")
    if (
        args.case != "control"
        and args.arm == "masked"
        and not any(row["path"] == "packed" for row in observations)
    ):
        raise RuntimeError("complete case did not exercise packed pairs")


def compare(directory):
    for name in ("photon-case", "layered", "control"):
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
    parser.add_argument("case", choices=("photon-case", "layered", "control", "audit", "compare"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=("dense", "masked"), default="dense")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.case == "compare":
        compare(args.out)
    else:
        measure(args)
