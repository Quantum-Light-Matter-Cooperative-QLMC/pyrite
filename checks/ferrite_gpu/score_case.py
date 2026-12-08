"""Replay a transported HOPG case through the complete FP64 coherent scorer."""

import json
import resource
from functools import cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np

import pyrite as pr
from pyrite import api
from pyrite.config import FixedSampling
from pyrite.energy_grid.convergence import segment_fingerprint
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.case_tables import case_table_markers
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
from pyrite.montecarlo.spectrum.cxr import _batched_finalize
from pyrite.montecarlo.spectrum.cxr._formation import formation_profile

SEED = 1750
HISTORIES = 128
BUNCH_CHARGE_PC = 1e-5
GRID_SIZES = (512, 4096)
WARMUPS = 3
PAIRS = 9
WORKGROUP = 128


@cache
def kernel():
    source = Path(__file__).with_name("formation_control.cu").read_text()
    return cp.RawKernel(source, "formation_columns", options=("-DWINDOWED=0",))


def fused_profile(*columns, sinc_cutoff, xp):
    if xp is not cp or sinc_cutoff is not None:
        raise ValueError("the scorer pilot requires the unwindowed CUDA FP64 route")
    energy, _, resonance, *_ = columns
    bins, rows = energy.size, resonance.size
    if any(col.ndim != 1 or col.dtype != np.float64 for col in columns):
        raise ValueError("expected FP64 columns")
    if any(col.size != bins for col in columns[:2]) or any(col.size != rows for col in columns[2:]):
        raise ValueError("inconsistent formation columns")
    out = cp.empty((rows, bins), dtype=cp.complex128)
    if out.size:
        # Two output doubles per cell, indexed with unsigned int in CUDA.
        if out.size > np.iinfo(np.uint32).max // 2:
            raise ValueError("formation grid exceeds the pilot's index range")
        args = tuple(cp.ascontiguousarray(col) for col in columns)
        blocks = ((out.size + WORKGROUP - 1) // WORKGROUP,)
        kernel()(blocks, (WORKGROUP,), (*args, out, np.uint32(bins), np.uint32(rows)))
    return out


def case_for_transport():
    scene = pr.Scene(
        pr.Beam(100.0, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab("hopg", thickness_ang=1e5, tilt_deg=30.0, width=None, height=None),
        pr.Detector(observation_angle_deg=119.0),
    )
    numerics = pr.Numerics(
        sampling=FixedSampling(HISTORIES, HISTORIES),
        seed=SEED,
        energy_bins=pr.detectors.EnergyBins(
            cxr=np.linspace(1000.0, 2800.0, GRID_SIZES[0]),
            brem=np.geomspace(1000.0, 95000.0, 16),
        ),
    )
    case = dict(api.build_case(scene, numerics, physics=pr.Physics(emission="coherent")))
    # Compare an explicit reflection and an unwindowed grid every time.
    case.pop("reflection_selection", None)
    # Keep the physical bunch below the sampled population so the coherent
    # distinct-pair estimator does not amplify noise into negative power.
    case.update(hkl_list=((0, 0, 2),), sinc_cutoff=None, bunch_charge_pc=BUNCH_CHARGE_PC)
    return case


def timed(call):
    start = perf_counter()
    value = call()
    cp.cuda.get_current_stream().synchronize()
    return value, (perf_counter() - start) * 1000


def diagnostics(call, profile):
    events, shapes = [], []

    def measured(*columns, **kwargs):
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        output = profile(*columns, **kwargs)
        stop.record()
        events.append((start, stop))
        shapes.append(output.shape)
        return output

    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before = pool.total_bytes()
    with patch.object(_batched_finalize, "formation_profile", measured):
        output, wall = timed(call)
    if not shapes:
        raise RuntimeError("the scorer bypassed the formation profile")
    return {
        "profile_calls": len(shapes),
        "profile_cells": sum(rows * bins for rows, bins in shapes),
        "largest_profile_rows": max(rows for rows, _ in shapes),
        "profile_stream_ms": sum(cp.cuda.get_elapsed_time(a, b) for a, b in events),
        "instrumented_score_ms": wall,
        "pool_growth_bytes": pool.total_bytes() - before,
    }, output


def compare(call):
    controls = {"expressions": formation_profile, "fused_cuda": fused_profile}
    times = {name: [] for name in controls}
    outputs = {}
    for index in range(WARMUPS + PAIRS):
        order = controls if index % 2 == 0 else reversed(controls)
        for name in order:
            with patch.object(_batched_finalize, "formation_profile", controls[name]):
                outputs[name], elapsed = timed(call)
            if index >= WARMUPS:
                times[name].append(elapsed)
    for output in outputs.values():
        if not np.all(np.isfinite(output)) or np.any(output < 0.0) or not np.any(output > 0.0):
            raise AssertionError("expected a resolved, nonzero coherent spectrum")
    peak = float(np.max(outputs["expressions"]))
    np.testing.assert_allclose(
        outputs["fused_cuda"], outputs["expressions"], rtol=0.0, atol=1e-9 * peak
    )
    error = np.max(np.abs(outputs["fused_cuda"] - outputs["expressions"])) / peak

    profiles = {}
    for name, profile in controls.items():
        profiles[name], diagnostic_output = diagnostics(call, profile)
        np.testing.assert_array_equal(diagnostic_output, outputs[name])
    return {"score_ms": times, "profiles": profiles, "peak_relative_error": float(error)}


def main():
    from pyrite._backend import REAL, xp

    if xp is not cp or np.dtype(REAL) != np.float64:
        raise RuntimeError("set PYRITE_MC_BACKEND=cuda and PYRITE_FP64=1")
    case = case_for_transport()
    markers = case_table_markers(case)
    transport, transport_ms = timed(
        lambda: runner._transport_case(case, transport_core="per-electron")
    )
    tracks = transport["segs"]
    fingerprint = segment_fingerprint(tracks)
    resident, upload_ms = timed(lambda: runner._segments_on_device(tracks))
    scorer = select_emission(case).cxr
    print(
        json.dumps(
            {
                "seed": SEED,
                "histories": HISTORIES,
                "bunch_charge_pc": BUNCH_CHARGE_PC,
                "cupy": cp.__version__,
                "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
                "transport_ms": transport_ms,
                "initial_upload_ms": upload_ms,
                "tracks": fingerprint,
                "table_markers": markers,
                "warmups": WARMUPS,
                "pairs": PAIRS,
            }
        ),
        flush=True,
    )
    for bins in GRID_SIZES:
        energy = np.linspace(1000.0, 2800.0, bins)

        def score(segments, energy=energy):
            batch = EmissionBatch(
                segments,
                energy,
                case,
                transport["n_hat"],
                case.get("abs_layers"),
                transport["groove"],
                electron_limit=transport["Ne_lines"],
                coherent=True,
                table_cache={},
            )
            return scorer.evaluate(batch, "spec_coherent").values

        for boundary in ("resident", "host"):
            if boundary == "resident":
                result = compare(lambda: score(resident))
            else:
                result = compare(lambda: score(runner._segments_on_device(tracks)))
            print(
                json.dumps(
                    {
                        "bins": bins,
                        "boundary": boundary,
                        **result,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    }
                ),
                flush=True,
            )
    assert segment_fingerprint(tracks) == fingerprint


if __name__ == "__main__":
    main()
