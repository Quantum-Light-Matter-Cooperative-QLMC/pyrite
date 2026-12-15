"""Compare pruning and native scoring on one frozen production trajectory (#1568)."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from brem_band_profile_1567 import memory_snapshot
from score_qualification_1567_1568 import adaptive_case, realized_transport, run_sweep


def prepare(args, *, defer_selection=False):
    from pyrite._backend import REAL, _to_cpu, xp
    from pyrite._grid_semantics import node_bin_edges_and_widths
    from pyrite.campaign.profiles import case_content_key
    from pyrite.energy_grid.bandwidth_check import build_case
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.adaptive import band_weights
    from pyrite.montecarlo.runner.cxr_grid import cxr_truncation_audit
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
    from pyrite.montecarlo.runner.lattice_share import continuum_case
    from pyrite.montecarlo.runner.reflection_cutoff import (
        _selected_spectrum,
        select_batch_reflections,
    )
    from pyrite.validation.check_records import current_revision

    case = build_case(
        args.material,
        args.energy,
        dict(
            thickness_ang=args.thickness,
            tilt_deg=args.tilt,
            tilt_azim_deg=args.azimuth,
            n_electrons=args.primaries,
        ),
        seed=args.seed,
        resolution="local",
        inelastic_model=args.inelastic_model,
        straggling=False if args.inelastic_model == "continuous" else None,
    )
    case = adaptive_case(case, args.adaptive, args.primaries)
    if args.route == "bremslib" and case.get("bremsstrahlung_model") != "bremslib":
        raise ValueError("the selected case must use BremsLib")
    device = xp.cuda.Device() if xp.__name__ == "cupy" else None
    start = perf_counter()
    transport = runner._transport_case(case, transport_core="per-electron")
    if device is not None:
        device.synchronize()
    transport_seconds = perf_counter() - start
    adaptive = realized_transport(transport)
    line_grid = np.asarray(_to_cpu(transport["E_grid"]))
    n_lines, n_brem = (int(transport[name]) for name in ("Ne_lines", "Ne_brem"))
    segments = runner._segments_on_device(transport["segs"])
    batch = EmissionBatch(
        segments, line_grid, case, transport["n_hat"], case.get("abs_layers"),
        transport.get("groove"), electron_limit=n_lines, table_cache={},
    )  # fmt: skip
    emission = select_emission(case)
    selected, record = case, None

    def select():
        return select_batch_reflections(emission, replace(batch, table_cache={}), n_brem)

    if (
        not defer_selection
        and case.get("reflection_selection") is not None
        and args.route != "characteristic"
    ):
        selected, record = select_batch_reflections(emission, batch, n_brem)

    grid = line_grid
    if args.route == "bremslib":
        grid = np.asarray(_to_cpu(transport["E_brem"]))
        batch = replace(batch, case=continuum_case(case, record), energy_eV=grid)
        weights = band_weights(grid, grid[0], grid[-1])
    else:
        edges, weights = node_bin_edges_and_widths(grid)
        edges, weights = np.asarray(_to_cpu(edges)), np.asarray(_to_cpu(weights))

    def score(*, audit_lines=True):
        loc = replace(batch, table_cache={}, electron_limit=n_brem)
        if args.route == "bremslib":
            return emission.continuum.evaluate(loc, "brem_wide").values
        if args.route == "characteristic":
            return emission.characteristic.evaluate(loc, "spec_characteristic").values
        audit = cxr_truncation_audit(case, grid, n_electrons=n_lines) if audit_lines else None
        loc = replace(loc, electron_limit=n_lines, truncation_audit=audit)

        def evaluate(part):
            return emission.cxr.evaluate(replace(loc, case=part), "spec").values

        return (
            evaluate(selected) if record is None else _selected_spectrum(selected, evaluate, grid)
        )

    def band_score(q):
        """Per-electron in-band continuum integrals ``(Ne,)`` (unpruned unless scoped)."""
        loc = replace(batch, table_cache={}, electron_limit=n_brem, electron_band_weights=q)
        return emission.continuum.evaluate(loc, "brem_wide").values

    bands = {}
    intervals = (0, 1e3, 5e3, 1e4, 2e4, 4e4, 1e5, 1e6, 1e7)
    for lo, hi in zip(intervals[:-1], intervals[1:], strict=True):
        bands[f"{lo:g}-{hi:g} eV"] = (
            band_weights(grid, lo, hi)
            if args.route == "bremslib"
            else np.maximum(0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))
        )

    fixture = {
        "case": case,
        "route": args.route,
        "affine_escape": True,
        "score": score,
        "select": select,
        "band_score": band_score if args.route == "bremslib" else None,
        "energy_eV": grid,
        "weights": weights,
        "band_weights": bands,
        "metadata": {
            "revision": current_revision(),
            "case_key": case_content_key(case),
            "settings": {name: value for name, value in vars(args).items() if name != "output"},
            "rows": int(segments["L_ang"].size),
            "photon_nodes": int(grid.size),
            "transport_and_grid_seconds": transport_seconds,
            "backend": ("rocm" if xp.cuda.runtime.is_hip else "cuda") if device else xp.__name__,
            "precision": np.dtype(REAL).name,
            "radiative_model": case.get("radiative_model"),
            "adaptive_sampling": adaptive,
            "realized_primaries": {"lines": n_lines, "brem": n_brem},
        },
    }
    if device is not None:
        fixture["synchronize"] = device.synchronize
        fixture["memory"] = lambda: memory_snapshot(xp)
    return fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("bremslib", "characteristic", "cxr-incoherent"))
    parser.add_argument("material")
    parser.add_argument("energy", type=float, help="incident energy in keV")
    parser.add_argument("thickness", type=float, help="target thickness in angstrom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument("--primaries", type=int, default=32)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--inelastic-model",
        choices=("shell-soft-hard", "continuous"),
        default="shell-soft-hard",
        help="continuous uses deterministic stopping for layers without shell data",
    )
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=1e-8)
    parser.add_argument("--photon-block", type=int)
    parser.add_argument("--characteristic-group", type=int)
    parser.add_argument(
        "--adaptive",
        metavar="POLICY",
        help="adaptive stopping Precision as JSON text or a JSON file; "
        "max_histories defaults to --primaries",
    )
    parser.add_argument(
        "--admission",
        action="store_true",
        help="also time the workload-admitted policy against the raw pruned arm",
    )
    args = parser.parse_args()
    if min(args.reps, args.primaries) < 1:
        parser.error("reps and primaries must be positive")
    from pyrite.montecarlo.spectrum._escape_pruning_policy import EscapePruningPolicy

    policy = EscapePruningPolicy(
        args.threshold, args.photon_block, args.characteristic_group, admission=args.admission
    )
    run_sweep("escape", prepare(args), args.output, reps=args.reps, policy=policy)


if __name__ == "__main__":
    main()
