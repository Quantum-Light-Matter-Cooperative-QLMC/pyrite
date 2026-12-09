"""Compare analog, incumbent k=8, and its detector-facing half-slab gate on CUDA."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from detector_cone_fom_379 import build

from pyrite._backend import BACKEND, REAL
from pyrite._precision import Precision
from pyrite.materials.attenuation import _mu_total_inv_ang
from pyrite.montecarlo.geometry import first_prism_exit
from pyrite.montecarlo.runner import case_driver, independent
from pyrite.montecarlo.runner.adaptive import RunningMoments, transport_case_adaptive
from pyrite.montecarlo.runner.artifacts import _case_geometry

_BAND = (5e6, 20e6)
_ARMS = ("analog", "cone", "escape")
_FIXTURE = SimpleNamespace(
    material="hbn",
    energy_keV=29_999.0,
    thickness_ang=1e7,
    tilt=10.0,
    azimuth=100.0,
    cone_factor=8.0,
    min_energy_fraction=0.4,
    angle_scale=1.0,
    target_weight=3.125e-5,
    max_copies_per_electron=4096,
)


def _run(arm, seed, roots, block_size):
    case = build(_FIXTURE, roots, seed, arm != "analog")
    case["theta_obs_rad"] = np.deg2rad(15.0)
    _, grid, beam, detector, _ = _case_geometry(case)
    np.testing.assert_allclose(beam @ detector, np.cos(np.deg2rad(15)), atol=1e-12)
    if not grid[0] <= _BAND[0] < _BAND[1] <= grid[-1]:
        raise RuntimeError("the scoring grid does not cover the monitor band")
    # With uniform composition, a limit on the ray path equals a limit on
    # optical depth at any fixed photon energy. Freeze it at half the slab.
    limit = 0.5 * _FIXTURE.thickness_ang / abs(detector[2])
    settings = Precision(
        target_rse=0.1,
        min_histories=roots,
        max_histories=roots,
        observables=("brem",),
        band_eV=_BAND,
    )
    samples = np.full(roots, np.nan)
    counts = dict(copies=0, killed=0, copy_rows=0, primary_rows=0)
    simulate = case_driver.simulate_trajectories
    case_measure = independent.case_measure

    def simulate_gated(*args, **kwargs):
        kwargs["_cone_split"] = replace(kwargs["_cone_split"], max_escape_path_ang=limit)
        return simulate(*args, **kwargs)

    def capture_measure(*args, **kwargs):
        measure = case_measure(*args, **kwargs)

        def capture(start, stop, block):
            values = measure(start, stop, block)
            samples[start:stop] = values["brem"]
            return values

        return capture

    def count(block):
        counts["primary_rows"] += block["L_ang"].size
        record = block.get("cone_split")
        if record is not None:
            counts["copies"] += record["parent"].size
            counts["killed"] += int(np.count_nonzero(record["killed"]))
            if record["copies"] is not None:
                counts["copy_rows"] += record["copies"]["L_ang"].size
            if arm == "escape":
                distance, _ = first_prism_exit(
                    record["r_ang"],
                    detector,
                    z_min_ang=0.0,
                    z_max_ang=_FIXTURE.thickness_ang,
                    width_ang=block.get("crystal_width_ang"),
                    height_ang=block.get("crystal_height_ang"),
                )
                np.testing.assert_array_less(distance, np.full_like(distance, limit + 1e-6))

    started = perf_counter()
    with (
        patch.object(independent, "case_measure", capture_measure),
        patch.object(
            case_driver, "simulate_trajectories", simulate_gated if arm == "escape" else simulate
        ),
    ):
        result = transport_case_adaptive(
            case,
            settings,
            transport_core="cuda",
            keep_segments_on_device=False,
            block_electrons=min(roots, block_size),
            block_consumer=count,
        )
    elapsed = perf_counter() - started
    if result["adaptive_sampling"]["realized_electrons"] != roots or not np.isfinite(samples).all():
        raise RuntimeError("the fixed-primary measurement is incomplete")
    moments = RunningMoments()
    moments.add_block(samples)
    return samples, dict(
        arm=arm,
        elapsed_s=elapsed,
        mean=float(samples.mean()),
        variance=float(samples.var(ddof=1)),
        rse=moments.relative_se(),
        vov=moments.variance_of_variance(),
        ess=moments.effective_sample_size(),
        max_share=moments.max_share(),
        **counts,
        detector_normal_component=float(detector[2]),
        max_escape_path_ang=float(limit) if arm == "escape" else None,
        gate_optical_depth_at_5mev=(
            float(_mu_total_inv_ang(case["composition"], np.asarray(_BAND))[0] * limit)
            if arm == "escape"
            else None
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--histories", type=int, default=16_384)
    parser.add_argument("--block", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if BACKEND.name != "cuda" or np.dtype(REAL) != np.float64:
        parser.error("set PYRITE_MC_BACKEND=cuda and PYRITE_FP64=1")
    if args.histories < 2 or args.block < 1:
        parser.error("expected histories >= 2 and block >= 1")
    args.out.mkdir(parents=True, exist_ok=True)
    for arm in _ARMS:
        _run(arm, 190230, 64, args.block)
    offset = args.seed % len(_ARMS)
    order = _ARMS[offset:] + _ARMS[:offset]
    for arm in order:
        samples, report = _run(arm, args.seed, args.histories, args.block)
        report.update(revision=os.environ.get("CODE_SHA"), seed=args.seed, roots=args.histories)
        np.save(args.out / f"{arm}.npy", samples)
        (args.out / f"{arm}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
