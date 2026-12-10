"""Replay a transported HOPG case through the complete FP64 coherent scorer."""

import argparse
import json
import resource
from contextlib import contextmanager
from functools import cache
from itertools import cycle, permutations
from os import environ
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cupy as cp
import numpy as np

import pyrite as pr
from pyrite import api
from pyrite.config import FixedSampling, RadiationNumerics
from pyrite.energy_grid.convergence import segment_fingerprint
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.case_tables import case_table_markers
from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
from pyrite.montecarlo.spectrum.cxr import _batched_finalize, _coherent_fields_cuda
from pyrite.montecarlo.spectrum.cxr._formation import formation_profile
from pyrite.montecarlo.spectrum.cxr._policy import FUSED_COHERENT_FP64_ENV

SEED = 1750
HISTORIES = 128
BUNCH_CHARGE_PC = 1e-5
GRID_SIZES = (512, 4096)
WARMUPS = 6
PAIRS = 18
WORKGROUP = 128


@cache
def formation_kernel():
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
        formation_kernel()(blocks, (WORKGROUP,), (*args, out, np.uint32(bins), np.uint32(rows)))
    return out


def check_fields():
    # More than one segment batch, ragged energy tile, nonzero medium
    # phase, complex weights, transparent limit and both formation branches.
    rng = np.random.default_rng(SEED)
    rows = 67
    energy = cp.linspace(0.0, 2.0, 11)
    delta_omega = 0.1 * energy
    columns = cp.asarray(rng.normal(size=(14, rows)))
    columns[0, :2] = 0.0
    columns[10, :2] = 0.0
    columns[11, :2] = 2.0
    columns[12:14, :2] = 0.0
    columns[11] = cp.abs(columns[11])
    for row in (columns, columns[:, ::2], columns[:, :0]):
        args = (row, energy, delta_omega, 19, np.complex128)
        reference = _batched_finalize._eager_coherent_fields(*args)
        for actual, expected in zip(
            _coherent_fields_cuda.reduce_fields(*args), reference, strict=True
        ):
            np.testing.assert_allclose(
                cp.asnumpy(actual), cp.asnumpy(expected), atol=5e-13, rtol=5e-13
            )

    # Segments 0 and 32 live in different segment batches and opposite
    # propagation phases cancel both polarizations across the boundary.
    cancel = cp.zeros((14, rows), dtype=cp.float64)
    cancel[3, 32] = np.pi
    cancel[4:8, [0, 32]] = cp.asarray([[1.0], [2.0], [-3.0], [4.0]])
    cancel[11] = 2.0
    for actual in _coherent_fields_cuda.reduce_fields(
        cancel, energy, delta_omega, 19, np.complex128
    ):
        np.testing.assert_allclose(cp.asnumpy(actual), 0.0, atol=1e-15, rtol=0.0)


def case_for_transport(histories, reflections):
    scene = pr.Scene(
        pr.Beam(100.0, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab("hopg", thickness_ang=1e5, tilt_deg=30.0, width=None, height=None),
        pr.Detector(observation_angle_deg=119.0),
    )
    numerics = pr.Numerics(
        sampling=FixedSampling(histories, histories),
        seed=SEED,
        radiation=RadiationNumerics(
            energy_bins=pr.detectors.EnergyBins(
                cxr=np.linspace(1000.0, 2800.0, GRID_SIZES[0]),
                brem=np.geomspace(1000.0, 95000.0, 16),
            )
        ),
    )
    case = dict(api.build_case(scene, numerics, physics=pr.Physics(emission="coherent")))
    # Compare an explicit reflection and an unwindowed grid every time.
    case.pop("reflection_selection", None)
    # Keep the physical bunch below the sampled population so the coherent
    # distinct-pair estimator does not amplify noise into negative power.
    case.update(hkl_list=reflections, sinc_cutoff=None, bunch_charge_pc=BUNCH_CHARGE_PC)
    return case


def timed(call):
    start = perf_counter()
    value = call()
    cp.cuda.get_current_stream().synchronize()
    return value, (perf_counter() - start) * 1000


@contextmanager
def field_mode(use_default):
    with patch.dict(environ, {FUSED_COHERENT_FP64_ENV: "0"}):
        if use_default:
            del environ[FUSED_COHERENT_FP64_ENV]
        yield


def diagnostics(call, enabled, profile):
    module, attribute = (
        (_coherent_fields_cuda, "reduce_fields")
        if enabled
        else (_batched_finalize, "_eager_coherent_fields")
    )
    reducer = getattr(module, attribute)
    events, shapes = [], []

    def measured(row, energy, *args):
        start, stop = cp.cuda.Event(), cp.cuda.Event()
        start.record()
        output = reducer(row, energy, *args)
        stop.record()
        events.append((start, stop))
        shapes.append((row[0].size, energy.size))
        return output

    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before = pool.total_bytes()
    with (
        field_mode(enabled),
        patch.object(module, attribute, measured),
        patch.object(_batched_finalize, "formation_profile", profile),
    ):
        output, wall = timed(call)
    if not shapes:
        raise RuntimeError("the scorer bypassed the batched FP64 flat-field path")
    return {
        "field_calls": len(shapes),
        "field_cells": sum(rows * bins for rows, bins in shapes),
        "largest_field_rows": max(rows for rows, _ in shapes),
        "field_stream_ms": sum(cp.cuda.get_elapsed_time(a, b) for a, b in events),
        "instrumented_score_ms": wall,
        "pool_growth_bytes": pool.total_bytes() - before,
    }, output


def compare(call, expected_reflections):
    controls = {
        "expressions": (False, formation_profile),
        "formation_only": (False, fused_profile),
        "fused_fields": (True, formation_profile),
    }
    times = {name: [] for name in controls}
    outputs = {}
    for index, order in zip(range(WARMUPS + PAIRS), cycle(permutations(controls)), strict=False):
        for name in order:
            enabled, profile = controls[name]
            with (
                field_mode(enabled),
                patch.object(_batched_finalize, "formation_profile", profile),
            ):
                outputs[name], elapsed = timed(call)
            if index >= WARMUPS:
                times[name].append(elapsed)
    for output in outputs.values():
        if not np.all(np.isfinite(output)) or np.any(output < 0.0) or not np.any(output > 0.0):
            raise AssertionError("expected a resolved, nonzero coherent spectrum")
    reference = outputs["expressions"]
    peak = float(np.max(reference))
    errors, profiles = {}, {}
    for name, (enabled, profile) in controls.items():
        np.testing.assert_allclose(outputs[name], reference, rtol=0.0, atol=1e-9 * peak)
        errors[name] = float(np.max(np.abs(outputs[name] - reference)) / peak)
        profiles[name], diagnostic_output = diagnostics(call, enabled, profile)
        if profiles[name]["field_calls"] != expected_reflections:
            raise AssertionError(f"{name}: expected {expected_reflections} reflection rows")
        np.testing.assert_array_equal(diagnostic_output, outputs[name])
    return {"score_ms": times, "fields": profiles, "peak_relative_error": errors}


def replay(histories, reflections, grid_sizes, max_energy):
    case = case_for_transport(histories, reflections)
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
                "histories": histories,
                "reflections": reflections,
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
    for bins in grid_sizes:
        energy = np.linspace(1000.0, max_energy, bins)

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
                result = compare(lambda: score(resident), len(reflections))
            else:
                result = compare(
                    lambda: score(runner._segments_on_device(tracks)), len(reflections)
                )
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


def main():
    from pyrite._backend import REAL, xp

    if xp is not cp or cp.cuda.runtime.is_hip or np.dtype(REAL) != np.float64:
        raise RuntimeError("set PYRITE_MC_BACKEND=cuda and PYRITE_FP64=1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compact", action="store_true", help="Run the two-reflection case at 128 and 256 nodes."
    )
    args = parser.parse_args()
    check_fields()
    if not args.compact:
        replay(HISTORIES, ((0, 0, 2),), GRID_SIZES, 2800.0)
    grids = (128, 256) if args.compact else (512, 2048)
    replay(512, ((0, 0, 2), (0, 0, 4)), grids, 5400.0)


if __name__ == "__main__":
    main()
