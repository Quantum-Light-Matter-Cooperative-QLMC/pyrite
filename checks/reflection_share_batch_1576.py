"""Matched warm selection and continuum correction on frozen FP64 transport.

Run remotely in the NVIDIA or AMD environment with PYRITE_FP64=1. The runs
share one staged trajectory population per workload, use the production FP64
dispatch thresholds, and alternate the scalar/paired order after warming each.
Both arms pin ``PYRITE_BREM_FP64_FUSED=fp64``: the paired kernel is all-FP64,
while CUDA ``auto`` scalar shares use FP32 escape (#1634).
"""

import argparse
import json
import os
import runpy
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

WORKLOADS = {
    # (material, keV, angstrom, histories), from the #1566/#1573 probes
    "thick-w": ("tungsten", 1000.0, 1e7, 128),
    "zero-share-hbn": ("hbn", 5000.0, 1e7, 512),
    "thin-hopg": ("hopg", 30.0, 5000.0, 4096),
}


def timed(backend, evaluate):
    backend.synchronize()
    start = perf_counter()
    value = evaluate()
    backend.synchronize()
    return value, perf_counter() - start


def compare(reference, candidate):
    """Use the #1566 FP64 evidence tolerance and exact discrete equality."""
    if isinstance(reference, dict):
        assert candidate.keys() == reference.keys()
        for key, value in reference.items():
            compare(value, candidate[key])
    elif isinstance(reference, (tuple, list)):
        for left, right in zip(reference, candidate, strict=True):
            compare(left, right)
    elif isinstance(reference, (float, np.floating)):
        np.testing.assert_allclose(candidate, reference, rtol=2e-10, atol=1e-30)
    else:
        assert candidate == reference


def run(workload, repeats, seed, revision, output):
    from pyrite._backend import BACKEND, REAL, _to_cpu
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.emission import _brem_wide_from_segments
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
    from pyrite.montecarlo.runner.lattice_share import continuum_case, lattice_share_outputs
    from pyrite.montecarlo.runner.reflection_cutoff import select_batch_reflections
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe
    from pyrite.montecarlo.spectrum._selection_share_batch import (
        scalar_shell_shares,
        shell_share_observe,
    )

    if BACKEND.xp.__name__ != "cupy" or REAL != np.float64:
        raise RuntimeError("benchmark requires CuPy FP64 scoring")
    os.environ["PYRITE_BREM_FP64_FUSED"] = "fp64"
    build = runpy.run_path(Path(__file__).with_name("detector_cone_variance_reduction.py"))["build"]
    material, energy, thickness, histories = WORKLOADS[workload]
    case = build(energy, thickness, 10.0, 100.0, histories, seed, material)
    transport, transport_s = timed(
        BACKEND, lambda: runner._transport_case(case, transport_core="per-electron")
    )
    segments, stage_s = timed(BACKEND, lambda: runner._segments_on_device(transport["segs"]))
    wide = _to_cpu(transport["E_grid"])
    context = (transport["n_hat"], case.get("abs_layers"), transport.get("groove"))
    line_count, brem_count = int(transport["Ne_lines"]), int(transport["Ne_brem"])
    batch = EmissionBatch(segments, wide, case, *context, electron_limit=line_count, table_cache={})
    emission = select_emission(case)

    def select():
        return select_batch_reflections(emission, batch, brem_count)

    def arm(paired):
        scope = nullcontext() if paired else scalar_shell_shares()
        with scope, shell_share_observe() as pair, fp64_fused_observe() as dispatch:
            result, elapsed = timed(BACKEND, select)
        return result, dict(
            seconds=elapsed, batch=pair, dispatch=dispatch, pool=BACKEND.allocator_stats()
        )

    samples = dict(
        revision=revision, workload=workload, material=material, energy_keV=energy,
        thickness_ang=thickness, seed=seed, rows=int(segments["L_ang"].size),
        line_histories=line_count, brem_histories=brem_count,
        backend=BACKEND.name, device=BACKEND.device.name, transport_s=transport_s, stage_s=stage_s,
        warmup=[], pairs=[],
    )  # fmt: skip

    def save():
        output.write_text(json.dumps(samples, indent=2, allow_nan=False) + "\n")

    baseline, warm_scalar = arm(False)
    candidate, warm_pair = arm(True)
    samples["warmup"] = [warm_scalar, warm_pair]
    compare(baseline[0]["hkl_list"], candidate[0]["hkl_list"])
    compare(baseline[1], candidate[1])
    for index in range(repeats):
        pair_samples = {}
        for enabled in (False, True) if index % 2 == 0 else (True, False):
            result, metrics = arm(enabled)
            compare(baseline[0]["hkl_list"], result[0]["hkl_list"])
            compare(baseline[1], result[1])
            pair_samples["paired" if enabled else "scalar"] = metrics
        samples["pairs"].append(pair_samples)
        save()

    if workload == "thick-w":
        assert all(pair["paired"]["batch"]["batches"] > 0 for pair in samples["pairs"])
    elif workload == "zero-share-hbn":
        assert all(pair["paired"]["batch"]["launches"] == 0 for pair in samples["pairs"])

    # Final continuum correction, using the production-selected shell union.
    # Probe the actual selection band at identical FP64 photon nodes in both arms.
    band = baseline[1]["reference_band_eV"]
    grid = np.geomspace(*band, num=64)
    corrected = []
    records = []
    correction_seconds = []
    for _, record in (baseline, candidate):
        selected = continuum_case(case, record)
        values, elapsed = timed(
            BACKEND,
            lambda selected=selected: _brem_wide_from_segments(
                segments, grid, selected, *context, Ne=brem_count
            ),
        )
        corrected.append(np.asarray(_to_cpu(values)))
        records.append(lattice_share_outputs(selected, int(segments.get("n_layers", 1))))
        correction_seconds.append(elapsed)
    assert records[0]["brem_lattice_share"]["layers"][0]["corrected"]
    compare(records[0], records[1])
    np.testing.assert_allclose(corrected[0], corrected[1], rtol=2e-10, atol=1e-30)
    samples["correction"] = dict(
        nodes=len(grid),
        seconds=correction_seconds,
        max_abs=float(np.max(np.abs(corrected[0] - corrected[1]))),
    )
    samples["selection"] = baseline[1]
    samples["warm_median_speedup"] = median(
        pair["scalar"]["seconds"] / pair["paired"]["seconds"] for pair in samples["pairs"]
    )
    samples["complete"] = True
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run(args.workload, args.repeats, args.seed, args.revision, args.output)
