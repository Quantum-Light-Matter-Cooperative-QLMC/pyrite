"""End-to-end adaptive, automatic-grid HOPG fiber benchmark (one arm per process).

Use identical seeds/settings for paired arms. Compare wall time only after
checking convergence, and compare spectral shape on common bins separately.
The synthetic slab is not the saved cleo_fiber profile.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from pyrite.config import RadiationNumerics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("quadrature", "roll", "joint"), required=True)
    parser.add_argument("--energy", type=float, default=300.0)
    parser.add_argument("--thick-nm", type=float, default=500.0)
    parser.add_argument("--tilt", type=float, default=15.0)
    parser.add_argument("--tilt-azim", type=float, default=180.0)
    parser.add_argument("--theta", type=float, default=45.0)
    parser.add_argument("--cutoff", type=float, default=8.0)
    parser.add_argument("--roll-nodes", type=int, default=128)
    parser.add_argument("--mosaic-nodes", type=int, default=5)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--block", type=int, default=1024)
    parser.add_argument("--min-histories", type=int, default=512)
    parser.add_argument("--max-histories", type=int, default=8192)
    parser.add_argument("--brem-min", type=int, default=128)
    parser.add_argument("--brem-max", type=int, default=8192)
    parser.add_argument("--rse", type=float, default=0.1)
    parser.add_argument("--brem-rse", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--spectral-bands", type=json.loads, default=None)
    parser.add_argument("--spectral-resolution", type=float)
    parser.add_argument("--spectral-range", type=json.loads)
    parser.add_argument("--vov-consecutive-checks", type=int)
    parser.add_argument("--tail-primary-count", type=int)
    parser.add_argument("--transport-core", default="per-electron")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    return parser.parse_args()


def build_case(a):
    from pyrite import Scene
    from pyrite.beams import Beam, PointBunch, Spot
    from pyrite.campaign.lowering import lower_simulation
    from pyrite.campaign.resolution import resolve_simulation
    from pyrite.config import AdaptiveSampling, CxrReflections, FiberAverage, Numerics, Physics
    from pyrite.detectors import Detector
    from pyrite.geometry import Footprint, Slab

    scene = Scene(
        Beam(a.energy, transverse=Spot(), longitudinal=PointBunch()),
        Slab(
            "hopg",
            a.thick_nm * 10,
            tilt_deg=a.tilt,
            tilt_azim_deg=a.tilt_azim,
            mosaic=True,
            footprint=Footprint(5.0, 5.0),
        ),
        Detector(observation_angle_deg=a.theta),
    )
    numerics = Numerics(
        sampling=AdaptiveSampling(
            spectral_bands_eV=a.spectral_bands,
            spectral_resolution_eV=a.spectral_resolution,
            spectral_range_eV=a.spectral_range,
            vov_consecutive_checks=a.vov_consecutive_checks,
            tail_primary_count=a.tail_primary_count,
            target_rse=a.rse,
            min_histories=a.min_histories,
            max_histories=a.max_histories,
            observables=("cxr", "brem"),
            brem_target_rse=a.brem_rse,
            brem_min_histories=a.brem_min,
            brem_max_histories=a.brem_max,
        ),
        seed=a.seed,
        radiation=RadiationNumerics(
            cxr_reflections=CxrReflections(
                fiber=FiberAverage(
                    cutoff_invang=a.cutoff,
                    azimuth_count=a.roll_nodes,
                    reflection_batch_size=a.batch,
                    roll_sampling="quadrature" if a.arm == "quadrature" else "history",
                ),
                mosaic_route="mc-sampled" if a.arm == "joint" else "mc",
                mosaic_nodes=a.draws if a.arm == "joint" else a.mosaic_nodes,
            )
        ),
    )
    physics = Physics(bremsstrahlung_model="bremslib", radiative_model="uncoupled")
    return dict(lower_simulation(resolve_simulation(scene, physics=physics, numerics=numerics)))


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def main():
    from fiber_randomized_rolls import _device_pool_mib, _host, _rss_mib, _sync

    from pyrite._backend import BACKEND, REAL
    from pyrite.montecarlo.runner import cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from pyrite.montecarlo.spectrum.cxr._history_geometry_gpu import history_geometry_route
    from pyrite.montecarlo.spectrum.cxr._history_tuning import history_execution_identity

    a = parse_args()
    case = build_case(a)
    if case.get("line_grid_policy") is None or case.get("adaptive_precision") is None:
        raise RuntimeError("benchmark must exercise both automatic axes and adaptive counts")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _sync()
    started = perf_counter()
    # A cache hit would hide the grid construction cost. Never write benchmark
    # coordinates into the user's production cache either.
    with (
        patch.object(cxr_grid, "_cached_policy_grid", return_value=None),
        patch.object(cxr_grid, "store_coordinates"),
    ):
        output = run_case_streamed(
            case,
            a.block,
            transport_core=a.transport_core,
            checkpoint_dir=a.checkpoint_dir,
        )
    _sync()
    elapsed = perf_counter() - started
    arrays = {
        key: _host(output[key])
        for key in ("E_grid", "E_grid_brem", "spec", "spec_characteristic", "brem", "brem_wide")
    }
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("nonfinite benchmark output")
    stats = output["adaptive_sampling"]
    report = {
        "settings": vars(a),
        "backend": BACKEND.name,
        "device": str(BACKEND.device),
        "dtype": np.dtype(REAL).name,
        "history_geometry_route": history_geometry_route(),
        "history_execution_identity": history_execution_identity(),
        "history_pass_cache": os.environ.get("PYRITE_HISTORY_PASS_CACHE", "0"),
        "wall_s": elapsed,
        "peak_rss_mib": _rss_mib(),
        "device_pool_mib_at_end": _device_pool_mib(),
        "adaptive_sampling": stats,
        "adaptive_route": output.get("_adaptive_route"),
        "grid_pass": output.get("_streamed_line_grid_pass"),
        "line_grid_resolved": output.get("line_grid_resolved"),
        "n_segments": output["n_segments"],
        "fiber": case["cxr_fiber"],
        "line_points": int(arrays["E_grid"].size),
        "mosaic_sampling": case.get("mosaic_mc_sampling"),
        "mosaic_nodes": case.get("mosaic_mc_nodes"),
        "brem_lattice_share": output.get("brem_lattice_share"),
    }
    np.savez_compressed(str(a.output) + ".npz", **arrays)
    Path(str(a.output) + ".json").write_text(
        json.dumps(report, default=json_default, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "arm": a.arm,
                "wall_s": elapsed,
                "stop_reason": stats["stop_reason"],
                "cxr_n": stats["realized_electrons"],
                "brem_n": stats["realized_electrons_brem"],
                "cxr_rse": stats["statistics"]["cxr"]["relative_se"],
                "brem_rse": stats["statistics"]["brem"]["relative_se"],
                "line_points": report["line_points"],
            },
            default=json_default,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
