"""Time CUDA transport through final attenuated BremsLib scoring for CLEO Figure 2."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from pyrite._backend import REAL, _to_cpu, xp
from pyrite.energy_grid.bandwidth_check import build_case
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.adaptive import band_weights
from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe
from pyrite.montecarlo.spectrum._escape_pruning_policy import (
    EscapePruningPolicy,
    qualification_scope,
)
from pyrite.validation.check_records import current_revision

BLOCK = 250
HISTORIES = 2000
SEEDS = (105, 106, 107)
POLICY = EscapePruningPolicy(1e-8, photon_block=512)


def make_case(material="tungsten", energy_keV=1000.0, thickness_um=100.0):
    case = build_case(
        material,
        energy_keV,
        dict(thickness_ang=thickness_um * 1e4, tilt_deg=10.0, tilt_azim_deg=0.0, n_electrons=BLOCK),
        seed=0,
        inelastic_model="continuous",
        straggling=False,
    )
    case.pop("line_grid_policy", None)
    case.update(
        cxr_source="none",
        tilt_deg=0.0,
        crystal_width_mm=10.0,
        crystal_height_mm=10.0,
        theta_obs_rad=np.pi / 2,
        E_cut_brem_keV=10.0,
        E_cut_lines_keV=10.0,
    )
    return case


def request(case, seed, block_count, policy, *, block_spectra=None):
    device = xp.cuda.Device()
    substreams = np.random.SeedSequence(seed).spawn(block_count)
    seeds = [int(substream.generate_state(1)[0]) for substream in substreams]
    device.synchronize()
    start = perf_counter()
    transport_s = 0.0
    total = None
    audits = []
    rows = 0
    last_grid = None
    for block_seed in seeds:
        block_case = {**case, "seed": block_seed}
        phase = perf_counter()
        transport = runner._transport_case(
            block_case, transport_core="cuda", keep_segments_on_device=True
        )
        device.synchronize()
        transport_s += perf_counter() - phase
        segments = runner._segments_on_device(transport["segs"])
        rows += int(segments["L_ang"].size)
        grid = transport["E_brem"]
        with (
            fp64_fused_observe() as dispatch,
            qualification_scope(
                policy, route="bremslib", purpose="final-spectrum", affine_escape=True
            ) as audit,
        ):
            score = runner._brem_wide_from_segments(
                segments,
                grid,
                block_case,
                transport["n_hat"],
                block_case.get("abs_layers"),
                groove=transport["groove"],
                Ne=BLOCK,
            )
        total = score.copy() if total is None else total + score
        if block_spectra is not None:
            block_spectra.append(score)
        last_grid = grid
        audits.append(dict(dispatch=dispatch, pruning=asdict(audit) if audit else None))
        del transport, segments, score
    device.synchronize()
    wall_s = perf_counter() - start
    return (
        np.asarray(_to_cpu(total)) / block_count,
        np.asarray(_to_cpu(last_grid)),
        dict(wall_s=wall_s, transport_s=transport_s, rows=rows, block_seeds=seeds, audits=audits),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if xp.__name__ != "cupy" or xp.cuda.runtime.is_hip or np.dtype(REAL) != np.float64:
        raise ValueError("this benchmark requires CUDA and FP64")
    case = make_case()
    if case["bremsstrahlung_model"] != "bremslib":
        raise ValueError("this benchmark requires the BremsLib continuum")
    print("Warming transport and both scoring routes", flush=True)
    arms = {"unpruned": None, "pruned": POLICY}
    for policy in arms.values():
        request(case, 1000105, 1, policy)
    result = {
        "revision": current_revision(),
        "scene": "w-1MeV-100um",
        "histories": HISTORIES,
        "warmup_histories_per_arm": BLOCK,
        "block_histories": BLOCK,
        "composition": case["composition"],
        "policy": POLICY.to_dict(),
        "pairs": [],
    }
    for repeat, seed in enumerate(SEEDS):
        order = tuple(arms) if repeat % 2 == 0 else tuple(reversed(arms))
        spectra, stats = {}, {}
        for name in order:
            print(f"Running seed {seed}, {name}", flush=True)
            spectra[name], grid, stats[name] = request(case, seed, HISTORIES // BLOCK, arms[name])
        native = spectra["unpruned"]
        pruned = spectra["pruned"]
        weights = band_weights(grid, float(grid[0]), float(grid[-1]))
        reference = np.abs(native) @ weights
        if not (np.isfinite(reference) and reference > 0 and np.all(np.isfinite(pruned))):
            raise ValueError("nonpositive reference or nonfinite spectrum")
        if stats["unpruned"]["rows"] != stats["pruned"]["rows"]:
            raise ValueError("paired trajectory row counts differ")
        result["photon_nodes"] = int(grid.size)
        result["pairs"].append(
            dict(
                seed=seed,
                order=order,
                **stats,
                relative_l1=float(np.abs(native - pruned) @ weights / reference),
            )
        )
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            f"Completed seed {seed}: {stats['unpruned']['wall_s']:.3f}, {stats['pruned']['wall_s']:.3f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
