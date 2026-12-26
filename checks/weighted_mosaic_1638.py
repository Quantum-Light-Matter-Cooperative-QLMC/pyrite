"""Compare adaptive retained and streamed HOPG with production and native copy weights.

Run once per seed and backend. The four arms must agree on the realized
population and stopping record, even if the monitor reaches its history cap.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from checks.detector_cone_variance_reduction import _host, build, split_case
from pyrite._backend import BACKEND
from pyrite._precision import DEFAULT_PRECISION
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.adaptive import without_wall_clock
from pyrite.montecarlo.runner.cone_split_strata import SplitTally
from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
from pyrite.montecarlo.spectrum.cxr import _mosaic_sampled as mosaic
from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL
from pyrite.validation._spectral_error import relative_max_bin
from pyrite.validation.check_records import current_revision

BLOCK = 4096
CORE = "per-electron"
ARMS = (("retained", False), ("retained", True), ("streamed", True), ("streamed", False))
AXES = ("E_grid", "E_grid_brem")
SPECTRA = ("spec", "spec_characteristic", "brem", "brem_wide")


def build_case(energy_keV, seed):
    case = build(energy_keV, 1e4, 30, 0, BLOCK, seed, "hopg")
    case.update(mosaic_mc_sampling="history", mosaic_mc_fwhm_rad=np.deg2rad(3.5), mosaic_mc_nodes=2)
    case = split_case(case, 1.0, 0.05)
    if not case["reflection_selection"]["automatic"]:
        raise ValueError("automatic reflection selection required")
    return dict(
        case,
        Ne=DEFAULT_PRECISION.max_histories,
        Ne_brem=DEFAULT_PRECISION.brem_max_histories,
        adaptive_precision=DEFAULT_PRECISION.to_dict(),
    )


def _score(case, route):
    if route == "streamed":
        return run_case_streamed(case, BLOCK, transport_core=CORE)
    transport = runner._transport_case(case, transport_core=CORE)
    return runner._spectrum_with_recovery(case, transport)


def _monitor(out):
    stats = without_wall_clock(out["adaptive_sampling"])
    n, brem = stats["realized_electrons"], stats["realized_electrons_brem"]
    if (
        stats["precision"] != DEFAULT_PRECISION.to_dict()
        or not DEFAULT_PRECISION.min_histories <= n <= DEFAULT_PRECISION.max_histories
        or not DEFAULT_PRECISION.brem_min_histories <= brem <= n
    ):
        raise ValueError("invalid adaptive precision or realized counts")
    for name, count in (("cxr", n), ("brem", brem)):
        record = stats["statistics"][name]
        if (
            record["n_electrons"] != count
            or record["independent_unit"] != "original_primary_history"
        ):
            raise ValueError(f"invalid {name} monitor population")
    if stats["stop_reason"] != ("max_electrons" if stats["statistics_limited"] else "converged"):
        raise ValueError("inconsistent adaptive stop")
    return stats


def _measure(base, route, native):
    case = dict(base, _shared_strata_lines=native, _weighted_copy_lines=native)
    lineage, realized, calls = [], {}, []
    add, draw, score = SplitTally.add, mosaic.history_tilts, runner._cxr_for_segments

    def collect(tally, segments):
        record = segments["cone_split"]
        parent = np.asarray(record["parent"]) + int(record["electron_start"])
        lineage.extend(zip(parent.tolist(), np.asarray(record["weight"]).tolist(), strict=True))
        return add(tally, segments)

    def record_draws(seed, ids, width, count):
        tilts = draw(seed, ids, width, count)
        if tilts.shape != (len(ids), 2, 2) or not np.isfinite(tilts).all():
            raise ValueError("invalid mosaic tilt pairs")
        for i, pair in zip(ids, tilts, strict=True):
            data = pair.tobytes()
            if realized.setdefault(int(i), data) != data:
                raise ValueError(f"changed tilt pair for primary {i}")
        return tilts

    def track(rows, *args, **kwargs):
        if "_cxr_copy_weights" in rows:
            calls.append(len(rows["elec_id"]))
        return score(rows, *args, **kwargs)

    with (
        patch.object(SplitTally, "add", collect),
        patch.object(mosaic, "history_tilts", record_draws),
        patch.object(runner, "_cxr_for_segments", track),
    ):
        out = _score(case, route)
    stats, split = _monitor(out), out["cone_split"]
    n = stats["realized_electrons"]
    if split["primaries"] != n or not lineage or len(lineage) != split["copies"]:
        raise ValueError("missing copies or inconsistent split counts")
    if not all(0 <= i < n and np.isfinite(w) and w > 0 for i, w in lineage):
        raise ValueError("invalid copy lineage")
    if bool(calls) != native or any(count <= 0 for count in calls):
        raise ValueError(f"unexpected weighted CXR activation for {route} native={native}")
    selection = [r["selected_set_sha256"] for r in out["reflection_selection"]["radiators"]]
    if not selection or not all(selection):
        raise ValueError("missing reflection selection")
    # Speculative transport may visit histories beyond the final stop.
    if not all(i in realized for i in range(n)):
        raise ValueError("incomplete realized tilt prefix")
    arrays = {key: _host(out[key]) for key in (*AXES, *SPECTRA)}
    for key, values in arrays.items():
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(f"expected a finite nonempty vector for {key}")
    common = dict(
        stats=stats,
        split=split,
        selection=selection,
        axes=[hashlib.sha256(arrays[key].tobytes()).hexdigest() for key in AXES],
        draw_sha=hashlib.sha256(b"".join(realized[i] for i in range(n))).hexdigest(),
        # Keep the ordered pair encoding used by the original #1638 route audit.
        lineage=hashlib.sha256(json.dumps(lineage).encode()).hexdigest(),
    )
    arm = dict(route=route, native=native, calls=calls, visited=len(realized))
    return common, arm, arrays


def _residuals(arrays, reference):
    residual = {}
    for key in SPECTRA:
        values, ref = arrays[key], reference[key]
        axis = "E_grid_brem" if key == "brem_wide" else "E_grid"
        if values.shape != reference[axis].shape:
            raise ValueError(f"{key} shape differs from {axis}")
        if ref.any():
            error = relative_max_bin(values, ref)
        elif values.any():
            raise ValueError(f"{key} differs from zero reference")
        else:
            error = 0.0
        if not 0 <= error <= FOURIER_RESIDUAL_TOL:
            raise ValueError(f"{key} peak-relative residual {error} exceeds {FOURIER_RESIDUAL_TOL}")
        residual[key] = error
    return residual


def compare(energy_keV, seed):
    base = build_case(energy_keV, seed)
    report = dict(
        revision=current_revision(),
        backend=BACKEND.name,
        device=BACKEND.device.name,
        core=CORE,
        block_electrons=BLOCK,
        energy_keV=energy_keV,
        seed=seed,
        tolerance=FOURIER_RESIDUAL_TOL,
        arms=[],
    )
    reference = None
    for route, native in ARMS:
        common, arm, arrays = _measure(base, route, native)
        if reference is None:
            report.update(common)
            reference = arrays
        for key, value in common.items():
            if value != report[key]:
                raise ValueError(
                    f"{route} native={native} differs from retained production in {key}"
                )
        arm["residual"] = _residuals(arrays, reference)
        report["arms"].append(arm)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy-keV", type=int, choices=(30, 300), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    report = compare(args.energy_keV, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
