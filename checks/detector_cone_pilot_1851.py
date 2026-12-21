"""#1851 paired CUDA FP64 monitor study. Run from pinned checks/."""

import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from detector_cone_fom_379 import build

from pyrite._backend import BACKEND, REAL
from pyrite._precision import Precision
from pyrite.montecarlo.runner import independent
from pyrite.montecarlo.runner.adaptive import _cxr_band, case_measure, transport_case_adaptive
from pyrite.montecarlo.runner.artifacts import _case_geometry

# keV, gamma theta (None = 90 degrees), thickness in mm, bracket
GRID = [
    (5000, 12, 0.1, False),
    (15000, 12, 0.1, True),
    (29999, 12, 0.1, True),
    (29999, 16, 0.1, False),
    (29999, None, 0.1, False),
    (29999, 16, 1, False),
]


def setup(i, obs, seed, k, n):
    energy, u, mm, _ = GRID[i]
    deg = 90 if u is None else math.degrees(u / (1 + energy / 510.99895))
    args = SimpleNamespace(
        material="hbn",
        energy_keV=energy,
        thickness_ang=mm * 1e7,
        tilt=10.0,
        azimuth=100.0,
        detector_deg=deg,
        cone_factor=k,
        min_energy_fraction=0.4,
        angle_scale=1.0,
        target_weight=3.125e-5,
        max_copies_per_electron=4096,
    )
    case = build(args, n, seed, bool(k))
    grid, eb, beam, detector, _ = _case_geometry(case)
    assert math.isclose(math.degrees(math.acos(beam @ detector)), deg, abs_tol=1e-8)
    band = (
        _cxr_band(case, grid)
        if obs == "cxr"
        else (round(energy / 6000, 2) * 1e6, round(energy / 1500, 2) * 1e6)
    )
    if obs == "brem":
        assert eb[0] <= band[0] < band[1] <= eb[-1], (eb[0], band, eb[-1])
    settings = Precision(
        target_rse=0.1, min_histories=n, max_histories=n, observables=(obs,), band_eV=band
    )
    return case, settings, deg, band


def arm(i, obs, seed, k, n, out):
    case, settings, deg, band = setup(i, obs, seed, k, n)
    samples = np.full(n, np.nan)
    counts = dict(copies=0, killed=0)

    def capture(*args, **kw):
        measure = case_measure(*args, **kw)

        def record(lo, hi, block):
            values = measure(lo, hi, block)
            samples[lo:hi] = BACKEND.to_cpu(values[obs])
            return values

        return record

    def consume(block):
        meta = block.get("cone_split")
        if meta is not None:
            counts["copies"] += int(meta["parent"].size)
            counts["killed"] += int(np.count_nonzero(meta["killed"]))

    start = time.perf_counter()
    with patch.object(independent, "case_measure", capture):
        result = transport_case_adaptive(
            case,
            settings,
            transport_core="cuda",
            keep_segments_on_device=False,
            block_consumer=consume,
            block_electrons=min(n, 128),
        )
    wall = time.perf_counter() - start
    assert result["adaptive_sampling"]["realized_electrons"] == n and np.isfinite(samples).all()
    if out:
        row = dict(
            cell=i,
            energy_keV=GRID[i][0],
            mm=GRID[i][2],
            deg=deg,
            obs=obs,
            band_eV=band,
            seed=seed,
            k=k,
            histories=n,
            wall_s=wall,
            revision=os.environ["CODE_SHA"],
            job=os.environ["SLURM_ARRAY_JOB_ID"],
            **counts,
        )
        name = f"{seed}-k{k}"
        np.save(out / f"{name}-families.npy", samples)
        (out / f"{name}.json").write_text(json.dumps(row))
        print(row, flush=True)


if __name__ == "__main__":
    assert BACKEND.name == "cuda" and np.dtype(REAL) == np.float64
    i, j = divmod(int(os.environ["SLURM_ARRAY_TASK_ID"]), 2)
    obs = ("brem", "cxr")[j]
    out = Path(os.environ["ROOT"]) / os.environ["SLURM_ARRAY_JOB_ID"] / f"{i}-{obs}"
    out.mkdir(parents=True, exist_ok=False)
    widths = [0, 8, 6, 10] if GRID[i][3] else [0, 8]
    for k in widths:
        arm(i, obs, 1851000, k, 16, None)
    for t in range(4):
        for k in widths if t % 2 == 0 else widths[::-1]:
            arm(i, obs, 1851100 + i * 100 + t, k, 512, out)
