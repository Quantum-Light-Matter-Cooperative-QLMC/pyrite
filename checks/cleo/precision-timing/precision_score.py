"""Measure warm CUDA time to a fixed RSE target for the escaping >=10 keV yield."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
from precision_transport import BLOCK, POLICY, make_case, request

from pyrite._backend import REAL, _to_cpu, xp
from pyrite.montecarlo.runner.adaptive import band_weights
from pyrite.validation.check_records import current_revision

TARGET_RSE = 0.02
PILOT_BLOCKS = 24
PILOT_SEED = 104
REPEATS = (201, 202, 203)
RETRY_REPEATS = (204, 205, 206)
MIN_BLOCKS = 8
MAX_BLOCKS = 96
PILOT_SE_SAFETY = 1.25


def measure(case, seed, blocks, policy=POLICY):
    print(f"Running seed {seed}, {blocks * BLOCK} primaries", flush=True)
    spectra = []
    _, grid, stats = request(case, seed, blocks, policy, block_spectra=spectra)
    quad = band_weights(grid, 10_000.0, float(grid[-1]))
    yields = np.array([np.asarray(_to_cpu(score)) @ quad for score in spectra])
    mean = yields.mean()
    if not (np.all(np.isfinite(yields)) and mean > 0 and yields.std(ddof=1) > 0):
        raise ValueError("escaping yield must have a positive mean and finite nonzero variance")
    rse = float(yields.std(ddof=1) / np.sqrt(blocks) / mean)
    print(f"Seed {seed}: {stats['wall_s']:.3f} s, RSE {rse:.4%}", flush=True)
    return dict(
        **stats,
        seed=seed,
        histories=blocks * BLOCK,
        photon_nodes=int(grid.size),
        block_yields=yields.tolist(),
        mean=float(mean),
        rse=rse,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if xp.__name__ != "cupy" or xp.cuda.runtime.is_hip or np.dtype(REAL) != np.float64:
        raise ValueError("this benchmark requires CUDA and FP64")
    case = make_case()
    if case["bremsstrahlung_model"] != "bremslib":
        raise ValueError("this benchmark requires BremsLib")
    request(case, 1000104, 1, POLICY)
    pilot = measure(case, PILOT_SEED, PILOT_BLOCKS)
    blocks = max(
        MIN_BLOCKS, ceil(PILOT_BLOCKS * (PILOT_SE_SAFETY * pilot["rse"] / TARGET_RSE) ** 2)
    )
    report = dict(
        revision=current_revision(),
        scene="w-1MeV-100um",
        observable="escaping BremsLib yield >=10 keV at 90 degrees",
        target_rse=TARGET_RSE,
        block_histories=BLOCK,
        minimum_blocks=MIN_BLOCKS,
        maximum_blocks=MAX_BLOCKS,
        warmup_histories=BLOCK,
        pilot_se_safety=PILOT_SE_SAFETY,
        policy=POLICY.to_dict(),
        pilot=pilot,
        first_count=blocks * BLOCK,
        stages=[],
        status="pending",
    )

    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    for seeds in (REPEATS, RETRY_REPEATS):
        if blocks > MAX_BLOCKS:
            report["status"] = "over-budget"
            break
        stage = dict(histories=blocks * BLOCK, repeats=[])
        report["stages"].append(stage)
        for seed in seeds:
            stage["repeats"].append(measure(case, seed, blocks))
            save()
        if all(row["rse"] <= TARGET_RSE for row in stage["repeats"]):
            report["status"] = "met"
            break
        report["status"] = "unmet"
        blocks *= 2
    save()


if __name__ == "__main__":
    main()
